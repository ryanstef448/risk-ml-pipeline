"""SQLite storage layer with an explicit, documented schema.

Analytical tables are rebuilt on every run (they are deterministic functions of the input
data and config). Operational tables (``pipeline_runs``, ``dq_checks``, ``llm_calls``,
``llm_eval_runs``) are append-only audit logs.

``asset_history`` and ``portfolio_risk_summary`` are BI-facing tables kept in the column
layout the Power BI dashboard already uses.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

ANALYTICAL_DDL = {
    "dim_asset": """
        create table dim_asset (
            ticker       text primary key,
            name         text not null,
            asset_class  text not null,
            weight       real not null check (weight > 0 and weight <= 1)
        )""",
    "fact_daily_prices": """
        create table fact_daily_prices (
            date               text not null,
            ticker             text not null references dim_asset (ticker),
            adj_close          real not null check (adj_close > 0),
            volume             real,
            simple_return      real,
            log_return         real,
            vol_21d            real,
            vol_63d            real,
            return_21d         real,
            cumulative_return  real,
            drawdown           real check (drawdown <= 0),
            primary key (date, ticker)
        )""",
    "fact_regimes": """
        create table fact_regimes (
            date            text primary key,
            regime_id       integer not null,
            regime_label    text not null,
            model_fit_date  text not null,
            train_size      integer not null,
            method          text not null default 'kmeans_walk_forward'
        )""",
    "fact_portfolio_daily": """
        create table fact_portfolio_daily (
            date               text primary key,
            portfolio_return   real not null,
            cumulative_return  real not null,
            drawdown           real not null,
            regime_label       text
        )""",
    "risk_summary": """
        create table risk_summary (
            scope       text not null,
            method      text not null,
            confidence  real not null,
            var         real not null,
            es          real not null,
            n_obs       integer not null,
            primary key (scope, method, confidence)
        )""",
    "regime_profile": """
        create table regime_profile (
            regime         text primary key,
            days           integer, ann_return real, ann_vol real, worst_day real,
            share_of_days  real, sharpe_0rf real
        )""",
    "risk_contributions": """
        create table risk_contributions (
            ticker text primary key references dim_asset (ticker),
            weight real, es_contribution real, pct_of_es real
        )""",
    "var_forecasts": """
        create table var_forecasts (
            date text not null, method text not null, confidence real not null,
            var_forecast real not null, realized_return real not null, exception integer not null,
            primary key (date, method, confidence)
        )""",
    "var_backtest": """
        create table var_backtest (
            method text not null, confidence real not null, n_obs integer, exceptions integer,
            expected_exceptions real, exception_rate real, kupiec_lr real, kupiec_p real,
            christoffersen_lr real, christoffersen_p real, cond_coverage_p real, avg_var real,
            quantile_loss real, exceptions_last_250 integer, basel_zone text, verdict text,
            primary key (method, confidence)
        )""",
    # ---- BI-facing tables (Power BI dashboard contract) --------------------------------
    "asset_history": """
        create table asset_history (
            date text, close_price real, ticker text, log_return real, rolling_vol_21d real,
            cumulative_return real, drawdown real, market_regime text
        )""",
    "portfolio_risk_summary": """
        create table portfolio_risk_summary (
            market_regime text primary key,
            regime_var_95 real,   -- negative return convention, as the dashboard expects
            regime_es_95  real
        )""",
}

AUDIT_DDL = {
    "pipeline_runs": """
        create table if not exists pipeline_runs (
            run_id text primary key, started_at text, finished_at text, status text,
            data_source text, config_hash text, rows_ingested integer, first_date text,
            last_date text, dq_warnings integer, duration_seconds real, error text,
            results_json text
        )""",
    "dq_checks": """
        create table if not exists dq_checks (
            run_id text, "check" text, severity text, ticker text, detail text
        )""",
    "llm_calls": """
        create table if not exists llm_calls (
            call_id text primary key, ts text, task text, provider text, model text,
            prompt_name text, prompt_version text, latency_ms real, input_tokens integer,
            output_tokens integer, guardrail_status text, guardrail_violations text,
            attempt integer
        )""",
    "llm_eval_runs": """
        create table if not exists llm_eval_runs (
            eval_id text, ts text, provider text, model text, metric text, value real,
            threshold real, passed integer
        )""",
}


@contextmanager
def connect(db_path: str | Path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("pragma foreign_keys = on")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def ensure_audit_tables(con: sqlite3.Connection) -> None:
    for ddl in AUDIT_DDL.values():
        con.execute(ddl)


def _fmt_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime("%Y-%m-%d")
    return df


def write_analytical_tables(con: sqlite3.Connection, tables: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Drop and recreate every analytical table from its DDL, then load it."""
    counts = {}
    con.execute("pragma foreign_keys = off")
    for name in ANALYTICAL_DDL:
        con.execute(f"drop table if exists {name}")
    for ddl in ANALYTICAL_DDL.values():
        con.execute(ddl)
    con.execute("pragma foreign_keys = on")
    for name in ANALYTICAL_DDL:  # DDL order respects foreign keys (dim_asset first)
        if name not in tables:
            continue
        df = _fmt_dates(tables[name])
        cols = [r[1] for r in con.execute(f"pragma table_info({name})")]
        df = df[[c for c in cols if c in df.columns]]
        df.to_sql(name, con, if_exists="append", index=False)
        counts[name] = len(df)
    fk_errors = con.execute("pragma foreign_key_check").fetchall()
    if fk_errors:
        raise RuntimeError(f"foreign key violations after load: {fk_errors[:5]}")
    return counts


def log_run(con: sqlite3.Connection, record: dict) -> None:
    ensure_audit_tables(con)
    record = {**record, "results_json": json.dumps(record.get("results_json", {}), default=str)}
    cols = ", ".join(record)
    con.execute(f"insert into pipeline_runs ({cols}) values ({', '.join('?' * len(record))})",
                list(record.values()))


def log_dq(con: sqlite3.Connection, run_id: str, issues: pd.DataFrame) -> None:
    ensure_audit_tables(con)
    if len(issues):
        issues.assign(run_id=run_id)[["run_id", "check", "severity", "ticker", "detail"]].to_sql(
            "dq_checks", con, if_exists="append", index=False)


def read_table(db_path: str | Path, name: str) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql_query(f"select * from {name}", con)


def export_to_bigquery(db_path: str | Path, dataset: str,
                       tables: list[str] | None = None) -> None:  # pragma: no cover - needs GCP
    """Optional: mirror analytical tables into BigQuery (``project.dataset``).

    Requires ``pip install riskpipe[bigquery]`` and Application Default Credentials.
    """
    from google.cloud import bigquery

    client = bigquery.Client()
    for name in tables or list(ANALYTICAL_DDL):
        df = read_table(db_path, name)
        job = client.load_table_from_dataframe(
            df, f"{dataset}.{name}",
            job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE"))
        job.result()
        log.info("exported %s (%d rows) to BigQuery %s", name, len(df), dataset)
