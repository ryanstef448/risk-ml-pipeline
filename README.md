# Quantitative Risk & Machine Learning Pipeline

This repository contains an end-to-end quantitative finance and machine learning pipeline that ingests historical market data, classifies market regimes using unsupervised machine learning, calculates portfolio-level risk analytics (Value at Risk and Expected Shortfall), and stores the results in a relational database for visualization in an interactive Power BI dashboard.

---

## 📊 Pipeline Architecture

```mermaid
graph TD
    A["Raw Data Ingestion (yfinance)"] -->|SPY, QQQ, TLT, GLD| B["Financial Engineering"]
    B -->|Calculate Log Returns & Rolling Volatility| C["Market Regime Classification (ML)"]
    C -->|K-Means Clustering on SPY| D["Enriched Dataset"]
    D -->|Asset History & Regimes| E[("SQLite DB (asset_history table)")]
    D -->|Calculate Portfolio Returns| F["Quantitative Risk Analytics"]
    F -->|Global & Regime VaR / ES| G[("SQLite DB (portfolio_risk_summary table)")]
    E -->|Direct Connection| H["Power BI Dashboard"]
    G -->|Direct Connection| H
```

---

## 🚀 Key Features

*   **Automated Data Ingestion:** Downloads historical daily data for a diversified multi-asset portfolio (`SPY`, `QQQ`, `TLT`, `GLD`) spanning from January 2021 to June 2026 using Yahoo Finance.
*   **Quantitative Feature Engineering:** Calculates daily log returns, annualized 21-day rolling volatility, cumulative returns, and peak-to-trough drawdowns for each asset.
*   **Machine Learning Market Regime Classification:** Fits an unsupervised `KMeans` clustering model (3 clusters) on the benchmark index (`SPY`) to identify distinct market environments:
    *   **Low Volatility / Stable**
    *   **Moderate Volatility**
    *   **High Volatility / Tail Risk** (labeled `High Volatility / Panic` in the raw data)
*   **Portfolio Risk Analytics:** Simulates an equally-weighted portfolio (25% allocation to each asset) and computes the **95% Daily Value at Risk (VaR)** and **95% Expected Shortfall (ES)** globally and segmented by market regimes.
*   **Relational Storage Layer:** Exports all structured data and summary metrics to a local SQLite database ([financial_portfolio.db](file:///D:/Git/risk-ml-pipeline/financial_portfolio.db)).
*   **Business Intelligence Dashboard:** Connects the SQLite database to an interactive Power BI dashboard ([Quantitative analysis dashboard.pbix](file:///D:/Git/risk-ml-pipeline/Quantitative%20analysis%20dashboard.pbix)) to track asset performance, drawdowns, and portfolio risk dynamically.

---

## 📁 Repository Structure

*   [QuantProject.ipynb](file:///D:/Git/risk-ml-pipeline/QuantProject.ipynb) — The core Jupyter Notebook containing the Python pipeline code, calculations, machine learning model, database exports, and exploratory plots.
*   [financial_portfolio.db](file:///D:/Git/risk-ml-pipeline/financial_portfolio.db) — The SQLite database containing tables populated by the Python script.
*   [Quantitative analysis dashboard.pbix](file:///D:/Git/risk-ml-pipeline/Quantitative%20analysis%20dashboard.pbix) — The Power BI dashboard connected to the SQLite database.
*   [README.md](file:///D:/Git/risk-ml-pipeline/README.md) — Project documentation and setup guide.

---

## 🛠️ Getting Started

### 1. Prerequisites & Environment Setup
To run the Python script/notebook, you will need a Python environment with the required scientific libraries installed. It is recommended to use a virtual environment:

```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install numpy pandas yfinance scikit-learn matplotlib ipykernel
```

### 2. Running the Data Pipeline
Open [QuantProject.ipynb](file:///D:/Git/risk-ml-pipeline/QuantProject.ipynb) in your preferred Jupyter Notebook editor (VS Code, JupyterLab, etc.) and run all cells. 

This will:
1. Ingest asset price data from `yfinance`.
2. Compute returns, volatility, drawdowns, and cumulative returns.
3. Fit the `KMeans` model and label market regimes.
4. Export the data to [financial_portfolio.db](file:///D:/Git/risk-ml-pipeline/financial_portfolio.db).
5. Calculate portfolio Value at Risk (VaR) and Expected Shortfall (ES), exporting the summary to `portfolio_risk_summary`.

---

## 📊 Database Schema

The pipeline exports two primary tables to the [financial_portfolio.db](file:///D:/Git/risk-ml-pipeline/financial_portfolio.db) SQLite database:

### 1. `asset_history`
Stores the historical daily indicators for each asset in the portfolio, including the classified market regime.

| Column | Type | Description |
| :--- | :--- | :--- |
| `date` | TEXT | Transaction date formatted as `YYYY-MM-DD` |
| `ticker` | TEXT | Asset identifier (`SPY`, `QQQ`, `TLT`, `GLD`) |
| `close_price` | REAL | Adjusted daily close price |
| `log_return` | REAL | Daily logarithmic return |
| `rolling_vol_21d` | REAL | Annualized 21-trading-day rolling volatility |
| `cumulative_return` | REAL | Growth of $1 since start date |
| `drawdown` | REAL | Peak-to-trough loss percentage |
| `market_regime` | TEXT | Classified market regime (`Low Volatility / Stable`, `Moderate Volatility`, `High Volatility / Panic`) |

### 2. `portfolio_risk_summary`
Stores the calculated historical risk metrics for the simulated equally-weighted portfolio segmented by market regimes.

| Column | Type | Description |
| :--- | :--- | :--- |
| `market_regime` | TEXT | Classified market environment |
| `regime_var_95` | REAL | 95% Daily Value at Risk (VaR) for the regime |
| `regime_es_95` | REAL | 95% Expected Shortfall (ES) for the regime |

---

## 🧠 Methodology & Calculations

### 1. Unsupervised Machine Learning for Regimes
A `KMeans` clustering model ($k=3$) is trained using daily log returns and annualized 21-day rolling volatility of the benchmark index `SPY`. 
*   **Feature Scaling:** Rolling volatility is calculated as:
    $$\sigma_{\text{rolling}} = \text{std}(\text{log returns}) \times \sqrt{252}$$
*   **Regime Sorting:** To ensure cluster assignments are consistent across runs, clusters are sorted by their mean annualized volatility and mapped dynamically:
    1.  **Lowest Volatility cluster** $\rightarrow$ `"Low Volatility / Stable"`
    2.  **Middle Volatility cluster** $\rightarrow$ `"Moderate Volatility"`
    3.  **Highest Volatility cluster** $\rightarrow$ `"High Volatility / Tail Risk"` (mapped from `"High Volatility / Panic"`)

### 2. Value at Risk (VaR)
Value at Risk measures the maximum potential loss at a given confidence level (95%) over a 1-day time horizon. It is computed historically using the 5th percentile of the daily portfolio returns:
$$\text{VaR}_{95} = \text{Percentile}(R_p, 5)$$

> [!NOTE]
> A daily VaR of $-1.21\%$ means there is a 5% probability that the portfolio will lose more than $1.21\%$ of its value on any given trading day under that specific market condition.

### 3. Expected Shortfall (ES)
Expected Shortfall (also known as Conditional VaR) measures the average loss in the worst-case scenarios (the tail region beyond the VaR threshold). It is calculated as the mean return of the worst 5% of daily returns:
$$\text{ES}_{95} = E[R_p \mid R_p \le \text{VaR}_{95}]$$

> [!IMPORTANT]
> While VaR tells you the threshold of a bad day, Expected Shortfall tells you the average expectation of *how bad* it gets when that threshold is breached. Segmenting these by regime shows that risk increases dramatically during `High Volatility / Tail Risk` states.

---

## 📈 Power BI Integration

The dashboard [Quantitative analysis dashboard.pbix](file:///D:/Git/risk-ml-pipeline/Quantitative%20analysis%20dashboard.pbix) connects directly to the SQLite database. 

*   **Regime Selection Options:** Users can slice risk metrics dynamically between the three classified regimes:
    1.  **High Volatility / Tail Risk**: (Calculated VaR of **-1.21%** and Expected Shortfall of **-1.79%** as shown in the dashboard visualizer).
    2.  **Low Volatility / Stable**
    3.  **Moderate Volatility**
*   **Visualizations:**
    *   **Interactive Slicer:** Select between the three volatility regimes to dynamically filter the charts and card metrics.
    *   **Performance Cards:** Displaying current cumulative returns and peak drawdowns.
    *   **Portfolio Risk Cards:** Showing dynamic VaR and Expected Shortfall stats, changing according to the selected regime filter.
    *   **Historical Trends:** Line charts plotting cumulative asset returns, rolling volatility, and drawdowns.
    *   **Regime Breakdown:** Scatter and bar chart visualizer for return distribution in each market regime.
