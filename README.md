# Regime-Aware Portfolio Risk Pipeline + Guarded GenAI Risk Analyst

**Python · scikit-learn · pandas · SQLite/BigQuery · Power BI · Gemini / Vertex AI · RAG · LLM evals · CI**

This project is an end-to-end, tested pipeline that:
1. ingests 15 years of daily market data,
2. classifies market regimes with an unsupervised model fitted **walk-forward**, so there is no look-ahead bias,
3. measures portfolio Value at Risk and Expected Shortfall five ways and **backtests every method out of sample** with formal statistical tests,
4. stores everything in a documented relational schema that feeds a Power BI dashboard,
5. publishes a daily risk briefing and a Q&A assistant through an LLM layer where **every number is checked against the database before anyone sees it.**

```bash
pip install -e ".[dev]"
riskpipe run                              # data -> regimes -> VaR/ES -> backtests -> SQLite -> charts (~15 s)
riskpipe brief                            # guarded daily risk briefing   (offline mock LLM by default)
riskpipe ask "What is expected shortfall and what is ours today?"
riskpipe eval                             # golden-set LLM evaluation with pass/fail thresholds
```

No API key or cloud account is needed: the default LLM provider is an offline mock. Set a free
Gemini key (or Vertex AI credentials) to run the same code against a real model.

---

## Results (real data: SPY / QQQ / TLT / GLD, equal weight, Jan 2012 to Nov 2026, 3,747 trading days)

| | |
|---|---|
| Portfolio | 10.4% annualised return · 10.8% volatility · −25.2% max drawdown |
| Current regime (as of 2026-11-27) | **High Volatility / Tail Risk** since 2026-11-17 · −6.33% over the last 21 days |
| 95% 1-day VaR / ES, all days | 1.04% / 1.60% |
| 95% VaR / ES, Low Volatility regime | 0.75% / 1.12% |
| 95% VaR / ES, High Volatility regime | **1.62% / 2.43%**: tail risk is about 2.2x the calm-regime level |
| Look-ahead bias quantified | A naive full-history model labels **12.9%** of days differently from the honest walk-forward model |
| Tail-risk concentration | QQQ is 25% of capital but **40%** of 95% ES; TLT is 25% of capital but 8% of ES |
| Out-of-sample VaR backtest | 3,180 days, 5 methods × 2 confidence levels, Kupiec + Christoffersen + Basel traffic light |
| Tests | 96 unit/integration tests, 93% coverage. LLM eval: 20 golden cases, all thresholds met |

![Regimes](docs/img/regime_timeline.png)

### What the regimes show
| Regime | Share of days | Mean spell | Portfolio ann. return | Ann. volatility | 95% VaR | 95% ES |
|---|---|---|---|---|---|---|
| Low Volatility | 46.6% | 20.9 days | +17.2% | 8.0% | 0.75% | 1.12% |
| Moderate Volatility | 33.9% | 9.8 days | +17.2% | 11.2% | 1.15% | 1.61% |
| High Volatility / Tail Risk | 19.6% | 10.7 days | **−11.9%** | 16.5% | 1.62% | 2.43% |

The stressed regime covers a fifth of all days, but it is where all of the portfolio's losses
concentrate and where tail risk more than doubles. A single full-history VaR number hides this.

![Risk by regime](docs/img/regime_risk.png)

### Backtest: which VaR model can you trust?
| Method | 95%: exceptions (exp. 159) | 95% verdict | 99%: exceptions (exp. 31.8) | 99% Kupiec p | 99% Christoffersen p | Basel zone |
|---|---|---|---|---|---|---|
| EWMA normal (RiskMetrics) | 153 | **pass** | 63 | <0.001 | 0.009 | yellow |
| Filtered historical simulation | 160 | **pass** | **40** | **0.16** | 0.001 | **green** |
| Historical (500-day) | 179 | reject (clustering) | 43 | 0.058 | <0.001 | yellow |
| Parametric normal | 175 | reject (clustering) | 66 | <0.001 | 0.002 | yellow |
| Regime-conditional historical | 234 | reject | 78 | <0.001 | 0.055 | red |

Findings, reported as they came out:
- **At 95%, the volatility-adaptive models pass** (EWMA and FHS). Equal-weighted windows have the right
  overall exception rate, but their exceptions cluster in stress periods, so the Christoffersen test rejects them.
- **At 99%, no model passes every test.** FHS gets the exception rate right (Kupiec p = 0.16, Basel
  green) but its exceptions still cluster, which is typical of fast volatility spikes like March 2020 and April 2025. The
  normal-based models fail at 99% because of fat tails.
- **Regime-conditioning made VaR worse, not better.** Conditioning on yesterday's regime label
  under-reacts at regime *transitions*: the first stressed days are forecast from calm-regime history.
  The regimes are good for *describing* risk (the table above), but EWMA/FHS are better *forecasters*.
  The backtest is there to catch exactly this kind of result.

![VaR backtest](docs/img/var_backtest.png)

---

## Architecture

```mermaid
flowchart LR
    A["yfinance<br/>(retry + parquet cache)"] --> V["Validation<br/>blocking errors vs warnings"]
    S["Synthetic regime-switching<br/>market (tests / CI)"] --> V
    V --> F["Features<br/>trailing-only"]
    F --> R["K-Means regimes<br/>walk-forward, monthly refit"]
    F --> P["Portfolio returns"]
    R --> K["VaR / ES<br/>historical · normal · Student-t MC<br/>by regime · ES contributions"]
    P --> K
    P --> B["Out-of-sample backtest<br/>5 methods · Kupiec · Christoffersen · Basel"]
    R --> B
    K --> DB[("SQLite schema<br/>(optional BigQuery mirror)")]
    B --> DB
    DB --> PBI["Power BI dashboard"]
    DB --> FACTS["Verified facts"]
    FACTS --> G["GenAI layer<br/>briefing · RAG Q&A · router"]
    DOCS["docs/methodology<br/>(RAG corpus)"] --> G
    G --> GR{"Guardrails"}
    GR -->|pass| OUT["Briefing / answer"]
    GR -->|fail| RETRY["Self-correct<br/>then template fallback"]
    G --> LOG[("llm_calls<br/>llm_eval_runs")]
```

## The GenAI layer

LLMs make up numbers. In risk reporting a single invented figure destroys trust, so the
design goal here was simple: **the model writes the prose; the database supplies every number; code
verifies the result.**

| Component | What it does |
|---|---|
| **Verified facts** (`genai/facts.py`) | About 50 named values (VaR by regime, drawdown, backtest verdicts…) derived from the stored results. These are the only numbers the model is allowed to use. |
| **Structured output** | Gemini is called with a JSON response schema (pydantic models `RiskBriefing`, `Answer`, `Route`) and the output is validated before use. |
| **Output guardrails** (`genai/guardrails.py`) | Every number in the generated text must match a verified fact or the retrieved source text (rounding-tolerant; dates ignored). Fact keys and citations must exist. Buy/sell/allocate language is blocked. |
| **Input guardrails** | Prompt-injection patterns and personalised-advice requests are refused before any retrieval or model call. |
| **Self-correction loop** (`genai/guarded.py`) | If validation fails, the violations are fed back to the model for another attempt. If it still fails, the deterministic template briefing is published and the fallback is recorded. |
| **RAG** (`genai/rag.py`) | Methodology docs are chunked by heading and embedded (Gemini/Vertex `gemini-embedding-001`, or TF-IDF offline) into a persisted NumPy cosine index. The index rebuilds automatically when the docs or the embedding model change. Answers cite chunk ids. |
| **Tool routing** (`genai/assistant.py`) | An LLM router sends each question to `search_docs` (methodology), `get_metrics` (verified facts), both, or a refusal. |
| **LLMOps** | Prompts are versioned files (`prompts/briefing_v1.md`) logged with a content hash. Every call is logged to `llm_calls` with provider, model, prompt version, latency, token counts, guardrail status and attempt number. |
| **Evaluation** (`evals/`) | A 20-case golden set scores route accuracy, retrieval hit rate, refusal accuracy, fact accuracy and groundedness against thresholds. `riskpipe eval` exits non-zero below threshold, so CI blocks regressions from prompt or retrieval changes. |
| **Providers** (`genai/llm.py`) | `mock` (offline, deterministic) · `gemini` (Developer API, free tier) · `vertex` (Vertex AI with ADC). One interface, selected by config, CLI flag or env var. |

A test (`test_hallucinated_briefing_is_retried_then_replaced_by_template`) runs a deliberately
hallucinating model. It checks that the invented number is caught, that the correction prompt is
sent, that both failed attempts are logged, and that the reader only ever sees the verified
template.

Example output: [`reports/briefing_2026-11-27.md`](reports/briefing_2026-11-27.md) ·
[`reports/eval_report_mock.md`](reports/eval_report_mock.md)

> **Scope of the offline evaluation:** with the `mock` provider the answers are extractive and
> template-based, so the eval measures routing, retrieval, refusal and guardrail behaviour, not
> LLM writing quality. Run `riskpipe --provider gemini eval` to score a real model on the same golden set.

---

## Methodology highlights
Full write-ups (also the RAG corpus): [VaR](docs/methodology/value_at_risk.md) ·
[Expected Shortfall](docs/methodology/expected_shortfall.md) · [Regimes](docs/methodology/market_regimes.md) ·
[Backtesting](docs/methodology/var_backtesting.md) · [Data pipeline](docs/methodology/data_pipeline.md)

- **No look-ahead anywhere.** Rolling features are trailing-only, and tests assert that appending future
  prices changes no past feature. The regime model is refit monthly on an expanding window; a test asserts that
  past labels are identical whether or not later data exists. Each VaR forecast uses data up to t−1 only; a test
  plants a −50% shock on the last day and asserts that the same day's forecast doesn't move, and a stricter
  test rewrites every return and regime label from day t onward and asserts that no forecast dated ≤ t
  changes, for all five methods.
- **Independently verified.** `tests/test_verification.py` checks Kupiec, Christoffersen, pinball loss,
  EWMA, FHS and normal ES against textbook formulas. It recomputes the portfolio statistics, VaR/ES, ES
  contributions and backtest exception counts from the cached prices, and asserts that every number in this
  README matches `reports/latest_results.json`.
- **Stable regime labels.** K-Means cluster ids are arbitrary, so after every refit clusters are ranked by
  centre volatility (0 = calm, 2 = stressed).
- **Correct portfolio math.** Portfolio returns use *simple* returns (log returns don't aggregate across
  assets, a bug in the original version). VaR/ES are positive loss fractions.
- **Validated against ground truth.** A regime-switching simulator with *known* regimes checks that the
  model recovers them, and the same simulator runs the whole pipeline offline in CI.
- **Model selection reported, not hidden.** Silhouette scores are k = 2: 0.40, k = 3: 0.30, k = 4: 0.33. k = 3
  is kept for interpretability (a distinct "moderate" state), and that trade-off is documented.

## Data engineering
- **Validation gate:** missing tickers, duplicate rows or non-positive prices stop the run. Stale prices,
  >25% daily moves, calendar gaps and misaligned histories are logged to `dq_checks`.
- **Explicit schema:** `dim_asset`, `fact_daily_prices`, `fact_regimes`, `fact_portfolio_daily`, `risk_summary`,
  `regime_profile`, `risk_contributions`, `var_forecasts`, `var_backtest`, with primary keys, foreign keys and
  CHECK constraints, plus a foreign-key integrity check after every load.
- **Run lineage:** each run appends to `pipeline_runs` (status, row counts, date range, DQ warnings, duration,
  config hash, error). Failed runs are logged too.
- **Typed config:** YAML is validated with pydantic (e.g. weights must sum to 1), and the content hash is stored per run.
- **Cloud path:** optional BigQuery mirror (`WRITE_TRUNCATE`, idempotent), a container, and a Cloud Run Job +
  Cloud Scheduler template in [`deploy/`](deploy/README.md) with a least-privilege service account.

## Power BI
`asset_history` and `portfolio_risk_summary` are written in the column layout the existing dashboard
(`Quantitative analysis dashboard.pbip`) expects. The regime is already labelled
*High Volatility / Tail Risk*, so the old find-and-replace step does nothing now. To refresh the
dashboard, point the ODBC source at `data/riskpipe.db` (Transform data → Data source settings). The
richer tables (`var_backtest`, `var_forecasts`, `regime_profile`, `risk_contributions`) are available
for an additional backtest page.

## Repository layout
```
config/config.yaml          universe, weights, model + backtest parameters, LLM provider
src/riskpipe/
  ingest.py validate.py      data sources (yfinance / synthetic) and quality gate
  features.py regimes.py     trailing features, walk-forward K-Means
  risk.py backtest.py        VaR/ES (5 methods), ES contributions, Kupiec/Christoffersen/Basel
  storage.py pipeline.py     SQLite schema + audit tables, orchestration, run logging
  reporting.py cli.py        charts, `riskpipe` command
  genai/                     facts, guardrails, llm providers, prompts/, rag, briefing, assistant
  evals/                     golden_set.yaml + runner
tests/                       96 tests (pytest), offline
docs/methodology/            methodology write-ups = RAG corpus
notebooks/                   exploration notebook (reads the DB; built by build_notebook.py)
deploy/                      Dockerfile, Cloud Run Job, GCP setup guide
reports/                     example briefing + eval report
```

## Running with a real LLM
```bash
pip install -e ".[genai]"
cp .env.example .env                     # add GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
riskpipe --provider gemini brief
riskpipe --provider gemini eval

# Vertex AI
gcloud auth application-default login && export GOOGLE_CLOUD_PROJECT=my-project
riskpipe --provider vertex brief
```

## Limitations
- The portfolio is a 4-ETF, equal-weight, daily-rebalanced illustration with no transaction costs.
- VaR horizon is 1 day. Multi-day risk and liquidity are out of scope.
- Regimes are recognised with a lag (they use rolling windows), and K-Means boundaries can flicker between
  neighbouring regimes. Regime labels describe conditions; the backtest shows they are not a good conditioner
  for forecasts on their own.
- yfinance is an unofficial data source, suitable for research but not for production market data.
- The GCP deployment files are a documented template; they are not exercised in CI.
