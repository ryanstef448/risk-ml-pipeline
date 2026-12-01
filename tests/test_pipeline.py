import sqlite3

import pandas as pd

from riskpipe.reporting import render_all


def test_pipeline_end_to_end_writes_schema(cfg, pipeline_results):
    con = sqlite3.connect(cfg.path(cfg.storage.db_path))
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    expected = {"dim_asset", "fact_daily_prices", "fact_regimes", "fact_portfolio_daily", "risk_summary",
                "var_forecasts", "var_backtest", "risk_contributions", "asset_history",
                "portfolio_risk_summary", "pipeline_runs", "dq_checks"}
    assert expected <= tables
    assert con.execute("pragma foreign_key_check").fetchall() == []
    runs = pd.read_sql("select status, data_source, config_hash from pipeline_runs", con)
    assert runs.iloc[-1].tolist() == ["success", "synthetic", cfg.content_hash]


def test_results_are_internally_consistent(pipeline_results):
    r = pipeline_results
    for c in ("0.95", "0.99"):
        h = r["risk"]["all_days"][c]["historical"]
        assert h["es"] >= h["var"] > 0
    by = r["risk"]["by_regime"]
    assert by["High Volatility / Tail Risk"]["0.95"]["var"] > by["Low Volatility"]["0.95"]["var"]
    assert r["regimes"]["current_regime"] in r["regimes"]["share_of_days"]
    methods = {row["method"] for row in r["backtest"]["summary"]}
    assert {"historical", "ewma_normal", "filtered_historical", "regime_conditional"} <= methods


def test_bi_compat_table_uses_negative_convention(cfg, pipeline_results):
    con = sqlite3.connect(cfg.path(cfg.storage.db_path))
    bi = pd.read_sql("select * from portfolio_risk_summary", con)
    assert (bi["regime_var_95"] < 0).all() and (bi["regime_es_95"] <= bi["regime_var_95"]).all()


def test_failed_run_is_logged(fresh_cfg, monkeypatch):
    import pytest

    from riskpipe import pipeline

    monkeypatch.setattr(pipeline, "load_prices", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        pipeline.run_pipeline(fresh_cfg)
    con = sqlite3.connect(fresh_cfg.path(fresh_cfg.storage.db_path))
    status, error = con.execute("select status, error from pipeline_runs").fetchone()
    assert status == "failed" and "boom" in error


def test_cli_end_to_end_offline(fresh_cfg, tmp_path, capsys):
    import yaml

    from riskpipe.cli import main

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(fresh_cfg.model_dump()))
    assert main(["--config", str(cfg_file), "run", "--no-charts"]) == 0
    assert main(["--config", str(cfg_file), "brief"]) == 0
    assert main(["--config", str(cfg_file), "ask", "What is expected shortfall?"]) == 0
    assert main(["--config", str(cfg_file), "eval"]) == 0
    out = capsys.readouterr().out
    assert "current regime" in out and "Risk briefing" in out and "PASS" in out


def test_charts_render(cfg, pipeline_results):
    paths = render_all(cfg, "historical")
    assert all(p.exists() and p.stat().st_size > 10_000 for p in paths)
