"""Builds and executes notebooks/exploration.ipynb from the pipeline's database.

    python notebooks/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent

cells = [
    nbf.v4.new_markdown_cell(
        "# Exploration: regimes, risk and backtest results\n\n"
        "This notebook reads the tables written by `riskpipe run`. All logic lives in the `riskpipe` "
        "package and is unit-tested, so the notebook only queries results and explores them."),
    nbf.v4.new_code_cell(
        "import json, sqlite3\nimport pandas as pd\nimport matplotlib.pyplot as plt\n"
        "from riskpipe.config import load_config\n\n"
        "cfg = load_config()\ncon = sqlite3.connect(cfg.path(cfg.storage.db_path))\n"
        "results = json.loads((cfg.path(cfg.reporting.reports_dir) / 'latest_results.json').read_text())\n"
        "pd.set_option('display.float_format', '{:.4f}'.format)\n"
        "print(results['data']['first_date'], '->', results['data']['last_date'],"
        " '|', results['data']['trading_days'], 'trading days')"),
    nbf.v4.new_markdown_cell("## Portfolio behaviour inside each regime"),
    nbf.v4.new_code_cell("pd.read_sql('select * from regime_profile order by ann_vol', con)"),
    nbf.v4.new_markdown_cell("## How often is the market in each regime, by year?"),
    nbf.v4.new_code_cell(
        "reg = pd.read_sql('select date, regime_label from fact_regimes', con, parse_dates=['date'])\n"
        "share = pd.crosstab(reg.date.dt.year, reg.regime_label, normalize='index')[cfg.regimes.labels]\n"
        "ax = share.plot(kind='bar', stacked=True, figsize=(10, 3.5), width=0.85,\n"
        "                color=['#cce3fd', '#6aabf1', '#1757ac'], edgecolor='white', linewidth=1)\n"
        "ax.set_ylabel('share of trading days'); ax.set_xlabel(''); ax.legend(loc='upper left', ncol=3, frameon=False)\n"
        "ax.set_title('Regime mix by year (walk-forward labels)', loc='left', fontweight='bold'); plt.show()"),
    nbf.v4.new_markdown_cell(
        "## Look-ahead bias check\nHow differently would a model fitted on the full history have labelled "
        "the same days?"),
    nbf.v4.new_code_cell("results['regimes']['look_ahead_check']"),
    nbf.v4.new_markdown_cell("## VaR backtest summary (out-of-sample)"),
    nbf.v4.new_code_cell(
        "pd.read_sql('''select method, confidence, exceptions, expected_exceptions, kupiec_p,\n"
        "       christoffersen_p, cond_coverage_p, avg_var, quantile_loss, basel_zone, verdict\n"
        "from var_backtest order by confidence, quantile_loss''', con)"),
    nbf.v4.new_markdown_cell(
        "## When do exceptions happen?\nExceptions per year for the 99% methods: clustering in stress "
        "years is what the Christoffersen test detects."),
    nbf.v4.new_code_cell(
        "fc = pd.read_sql('select date, method, exception from var_forecasts where confidence = 0.99',\n"
        "                 con, parse_dates=['date'])\n"
        "fc.assign(year=fc.date.dt.year).pivot_table(index='year', columns='method', values='exception',\n"
        "                                            aggfunc='sum')"),
    nbf.v4.new_markdown_cell("## Tail-risk contributions (95% ES)"),
    nbf.v4.new_code_cell("pd.read_sql('select * from risk_contributions order by pct_of_es desc', con)"),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE.parent)}})
nbf.write(nb, HERE / "exploration.ipynb")
print("wrote notebooks/exploration.ipynb")
