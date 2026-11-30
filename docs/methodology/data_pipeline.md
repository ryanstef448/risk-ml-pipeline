# Data pipeline and quality checks

## Source
Daily prices for SPY, QQQ, TLT and GLD come from Yahoo Finance through the yfinance library,
adjusted for dividends and splits. Downloads are retried with exponential backoff and cached to
a parquet file so re-runs do not call the API again. An offline synthetic source (a
regime-switching simulation with known true regimes) is used for tests and continuous
integration.

## Validation checks
Before any calculation the prices pass automated checks. Blocking errors stop the run:
missing tickers, duplicate date and ticker rows, and non-positive prices. Warnings are logged
to the dq_checks table: null prices, daily moves larger than 25% (possible bad corporate-action
adjustment), prices unchanged for 5 or more days (stale feed), calendar gaps over 5 business
days, and misaligned histories across tickers.

## Storage
Results are written to a SQLite database with an explicit schema, primary keys and foreign keys:
dim_asset, fact_daily_prices, fact_regimes, fact_portfolio_daily, risk_summary, regime_profile,
risk_contributions, var_forecasts and var_backtest. Every run is recorded in pipeline_runs with
its status, row counts, configuration hash and duration. Every language-model call is recorded
in llm_calls with latency, token usage and guardrail outcome. The tables can optionally be
mirrored to BigQuery.

## Reproducibility
The configuration file defines the universe, weights, dates and model parameters. Its content
hash is stored with every run, so each result can be traced to the exact parameters that
produced it.
