"""End-to-end orchestration: ingest -> validate -> features -> regimes -> risk -> backtest -> store."""

from __future__ import annotations

import json
import logging
import time
import traceback
import uuid
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from riskpipe import backtest, features, regimes, risk, storage
from riskpipe.config import Config
from riskpipe.ingest import load_prices
from riskpipe.validate import issues_frame, validate_prices

log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")


def json_safe(obj):
    """Replace NaN/inf (e.g. basel_zone on 95% rows) with None so the output is strict JSON."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def run_pipeline(cfg: Config, refresh: bool = False) -> dict:
    run_id, started, t0 = uuid.uuid4().hex[:12], _now(), time.perf_counter()
    db = cfg.path(cfg.storage.db_path)
    record = {"run_id": run_id, "started_at": started, "data_source": cfg.data.source,
              "config_hash": cfg.content_hash}
    try:
        results, tables, issues = _compute(cfg, refresh)
        with storage.connect(db) as con:
            counts = storage.write_analytical_tables(con, tables)
            storage.log_dq(con, run_id, issues)
            storage.log_run(con, {**record, "finished_at": _now(), "status": "success",
                                  "rows_ingested": results["data"]["rows_ingested"],
                                  "first_date": results["data"]["first_date"],
                                  "last_date": results["data"]["last_date"],
                                  "dq_warnings": len(issues),
                                  "duration_seconds": round(time.perf_counter() - t0, 1),
                                  "results_json": json_safe(results)})
        results["run"] = {"run_id": run_id, "table_rows": counts, "config_hash": cfg.content_hash}
        out = cfg.path(cfg.reporting.reports_dir) / "latest_results.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(json_safe(results), indent=2, default=str, allow_nan=False))
        if cfg.storage.bigquery_dataset:
            storage.export_to_bigquery(db, cfg.storage.bigquery_dataset)
        log.info("run %s complete in %.1fs", run_id, time.perf_counter() - t0)
        return results
    except Exception as err:
        with storage.connect(db) as con:
            storage.log_run(con, {**record, "finished_at": _now(), "status": "failed",
                                  "duration_seconds": round(time.perf_counter() - t0, 1),
                                  "error": "".join(traceback.format_exception_only(err)).strip()})
        raise


def _compute(cfg: Config, refresh: bool) -> tuple[dict, dict[str, pd.DataFrame], pd.DataFrame]:
    u, rc = cfg.universe, cfg.regimes

    # 1. Ingest + validate ------------------------------------------------------------------
    prices = load_prices(cfg, refresh=refresh)
    prices, issues = validate_prices(prices, u.tickers)
    issues_df = issues_frame(issues)

    # 2. Features -------------------------------------------------------------------------
    feats = features.asset_features(prices, cfg.features)
    rets = features.wide_returns(feats, "simple_return")
    x = features.regime_features(feats, u.benchmark)

    # 3. Regimes (walk-forward, out-of-sample) ------------------------------------------
    k_scores = regimes.select_k(x, rc.candidate_k, rc.random_state)
    wf = regimes.walk_forward_regimes(x, rc.n_regimes, rc.min_train_days, rc.refit_every, rc.random_state)
    label_map = dict(enumerate(rc.labels))
    wf["regime_label"] = wf["regime_id"].map(label_map)
    labels = wf["regime_label"]
    diag = regimes.regime_diagnostics(wf["regime_id"], rc.n_regimes)
    leak = regimes.look_ahead_impact(x, wf, rc.n_regimes, rc.random_state)

    # 4. Portfolio risk -------------------------------------------------------------------
    port = features.portfolio_returns(rets, u.weights)
    path = features.portfolio_path(port)
    risk_tbl = risk.risk_summary(port, rets, u.weights, labels, cfg.risk.confidence_levels,
                                 cfg.risk.monte_carlo_sims, cfg.risk.random_state)
    profile = risk.regime_profile(port, labels, cfg.features.annualization)
    contrib = risk.es_contributions(rets, u.weights, 0.95)

    # 5. Backtest (evaluated only where regime labels exist, so methods are comparable) ---
    fc = backtest.rolling_var_forecasts(port, labels, window=cfg.backtest.window,
                                        confidence_levels=cfg.risk.confidence_levels,
                                        methods=cfg.backtest.methods,
                                        ewma_lambda=cfg.backtest.ewma_lambda)
    fc = fc[fc["date"] > labels.index.min()].reset_index(drop=True)
    bt = backtest.summarize_backtest(fc)

    # 6. Tables ---------------------------------------------------------------------------
    dim_asset = pd.DataFrame([{"ticker": t, **a.model_dump()} for t, a in u.assets.items()])
    port_daily = path.join(labels.rename("regime_label")).reset_index()
    asset_history = feats.merge(labels.rename("market_regime"), left_on="date", right_index=True, how="left")
    asset_history = asset_history.rename(columns={"adj_close": "close_price", "vol_21d": "rolling_vol_21d"})
    bi_risk = (risk_tbl[(risk_tbl["method"] == "historical") & (risk_tbl["confidence"] == 0.95)
                        & (risk_tbl["scope"] != "All days")]
               .assign(regime_var_95=lambda d: -d["var"], regime_es_95=lambda d: -d["es"])
               .rename(columns={"scope": "market_regime"}))
    tables = {
        "dim_asset": dim_asset,
        "fact_daily_prices": feats,
        "fact_regimes": wf.reset_index(),
        "fact_portfolio_daily": port_daily,
        "risk_summary": risk_tbl,
        "regime_profile": profile,
        "risk_contributions": contrib,
        "var_forecasts": fc.assign(exception=fc["exception"].astype(int)),
        "var_backtest": bt,
        "asset_history": asset_history.dropna(subset=["log_return"]),
        "portfolio_risk_summary": bi_risk,
    }

    # 7. Results summary (feeds README, dashboard cards and the GenAI briefing) ---------
    current = wf.iloc[-1]
    spell_start = wf.index[(wf["regime_id"] != wf["regime_id"].shift()).cumsum()
                           == (wf["regime_id"] != wf["regime_id"].shift()).cumsum().iloc[-1]][0]

    def rv(scope, method, c):
        row = risk_tbl[(risk_tbl.scope == scope) & (risk_tbl.method == method) & (risk_tbl.confidence == c)]
        return {"var": float(row["var"].iloc[0]), "es": float(row["es"].iloc[0])} if len(row) else None

    best = {}
    for c, g in bt.groupby("confidence"):
        passing = g[g.verdict == "pass"].sort_values("quantile_loss")
        best[str(c)] = {
            "best_passing": passing.iloc[0]["method"] if len(passing) else None,
            "lowest_quantile_loss": g.sort_values("quantile_loss").iloc[0]["method"],
        }
    ann = cfg.features.annualization
    results = {
        "generated_at": _now(),
        "data": {
            "source": cfg.data.source, "tickers": u.tickers, "weights": u.weights,
            "rows_ingested": int(len(prices)),
            "first_date": f"{rets.index.min():%Y-%m-%d}", "last_date": f"{rets.index.max():%Y-%m-%d}",
            "trading_days": int(len(rets)),
            "dq_warnings": issues_df.to_dict("records"),
        },
        "portfolio": {
            "ann_return": float((1 + port).prod() ** (ann / len(port)) - 1),
            "ann_vol": float(port.std() * np.sqrt(ann)),
            "max_drawdown": float(path["drawdown"].min()),
            "current_drawdown": float(path["drawdown"].iloc[-1]),
            "return_last_21d": float((1 + port.tail(21)).prod() - 1),
        },
        "regimes": {
            "k": rc.n_regimes,
            "silhouette_by_k": k_scores.round(4).to_dict("records"),
            "current_regime": current["regime_label"],
            "current_regime_since": f"{spell_start:%Y-%m-%d}",
            "first_labelled_date": f"{wf.index.min():%Y-%m-%d}",
            "share_of_days": {label_map[k]: v for k, v in diag["share_of_days"].items()},
            "mean_spell_days": {label_map[k]: v for k, v in diag["mean_spell_days"].items()},
            "transition_matrix": diag["transition_matrix"],
            "look_ahead_check": leak,
            "profile": profile.round(6).to_dict("records"),
        },
        "risk": {
            "all_days": {str(c): {m: rv("All days", m, c) for m in
                                  ["historical", "parametric_normal", "monte_carlo_t"]}
                         for c in cfg.risk.confidence_levels},
            "by_regime": {lbl: {str(c): rv(lbl, "historical", c) for c in cfg.risk.confidence_levels}
                          for lbl in rc.labels if rv(lbl, "historical", 0.95)},
            "es_contributions_95": contrib.round(6).to_dict("records"),
        },
        "backtest": {
            "window": cfg.backtest.window,
            "first_date": f"{fc['date'].min():%Y-%m-%d}", "last_date": f"{fc['date'].max():%Y-%m-%d}",
            "summary": bt.round(6).to_dict("records"),
            "best_methods": best,
        },
    }
    return results, tables, issues_df
