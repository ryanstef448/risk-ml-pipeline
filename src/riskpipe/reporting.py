"""Static charts for the README / reports, rendered from the database."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, PercentFormatter  # noqa: E402

from riskpipe.config import Config  # noqa: E402
from riskpipe.storage import read_table  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Ordinal ramp for regimes (calm -> stressed), from the sequential blue scale.
REGIME_SHADES = ["#cce3fd", "#6aabf1", "#1757ac"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    return path


def regime_timeline(cfg: Config, out_dir: Path) -> Path:
    db = cfg.path(cfg.storage.db_path)
    px = read_table(db, "fact_daily_prices")
    px = px[px.ticker == cfg.universe.benchmark].assign(date=lambda d: pd.to_datetime(d.date))
    reg = read_table(db, "fact_regimes").assign(date=lambda d: pd.to_datetime(d.date))
    fig, ax = plt.subplots(figsize=(10, 4))
    spans = reg.assign(block=(reg.regime_id != reg.regime_id.shift()).cumsum())
    for _, g in spans.groupby("block"):
        ax.axvspan(g.date.iloc[0], g.date.iloc[-1] + pd.Timedelta(days=1),
                   color=REGIME_SHADES[int(g.regime_id.iloc[0])], alpha=0.55, lw=0)
    ax.plot(px.date, px.adj_close, color=TEXT, lw=1.2)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([100, 150, 200, 300, 400, 600, 800]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", visible=False)
    handles = [Patch(color=c, alpha=0.55, label=lbl) for c, lbl in zip(REGIME_SHADES, cfg.regimes.labels,
                                                                         strict=True)]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title(f"{cfg.universe.benchmark} price (log scale) with out-of-sample market regimes", pad=26)
    return _save(fig, out_dir, "regime_timeline.png")


def var_backtest_chart(cfg: Config, out_dir: Path, method: str, confidence: float = 0.99) -> Path:
    fc = read_table(cfg.path(cfg.storage.db_path), "var_forecasts")
    g = fc[(fc.method == method) & (fc.confidence == confidence)].assign(date=lambda d: pd.to_datetime(d.date))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(g.date, g.realized_return, color=GRAY, lw=0.6, label="Daily portfolio return")
    ax.plot(g.date, -g.var_forecast, color=BLUE, lw=1.6, label=f"{confidence:.0%} VaR forecast ({method})")
    exc = g[g.exception == 1]
    ax.scatter(exc.date, exc.realized_return, color=ORANGE, s=18, zorder=3,
               label=f"Exceptions ({len(exc)} vs {len(g) * (1 - confidence):.0f} expected)")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9)
    ax.set_title("Out-of-sample VaR backtest", pad=26)
    return _save(fig, out_dir, "var_backtest.png")


def regime_risk_chart(cfg: Config, out_dir: Path) -> Path:
    rs = read_table(cfg.path(cfg.storage.db_path), "risk_summary")
    g = rs[(rs.method == "historical") & (rs.confidence == 0.95)]
    order = ["All days", *[lbl for lbl in cfg.regimes.labels if lbl in set(g.scope)]]
    g = g.set_index("scope").loc[order]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(order))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, g["var"], w, color=BLUE, label="95% VaR")
    ax.bar(x + w / 2 + 0.01, g["es"], w, color=ORANGE, label="95% Expected Shortfall")
    for i, (v, e) in enumerate(zip(g["var"], g["es"], strict=True)):
        ax.text(i - w / 2 - 0.01, v, f"{v:.2%}", ha="center", va="bottom", fontsize=9)
        ax.text(i + w / 2 + 0.01, e, f"{e:.2%}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [o.replace(" / ", "/\n") for o in order])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("1-day portfolio loss risk by market regime (historical)", pad=26)
    return _save(fig, out_dir, "regime_risk.png")


def contribution_chart(cfg: Config, out_dir: Path) -> Path:
    c = read_table(cfg.path(cfg.storage.db_path), "risk_contributions").sort_values("pct_of_es")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(c))
    h = 0.36
    ax.barh(y + h / 2 + 0.01, c["weight"], h, color=GRAY, label="Capital weight")
    ax.barh(y - h / 2 - 0.01, c["pct_of_es"], h, color=BLUE, label="Share of 95% ES")
    for i, (wt, s) in enumerate(zip(c["weight"], c["pct_of_es"], strict=True)):
        ax.text(max(s, 0) + 0.01, i - h / 2 - 0.01, f"{s:.0%}", va="center", fontsize=9)
        ax.text(wt + 0.01, i + h / 2 + 0.01, f"{wt:.0%}", va="center", fontsize=9, color=TEXT_2)
    ax.set_yticks(y, c["ticker"])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("Where tail risk comes from: capital weight vs ES contribution", pad=26)
    return _save(fig, out_dir, "es_contribution.png")


def render_all(cfg: Config, best_method: str | None) -> list[Path]:
    out = cfg.path(cfg.reporting.img_dir)
    paths = [regime_timeline(cfg, out), regime_risk_chart(cfg, out), contribution_chart(cfg, out)]
    paths.append(var_backtest_chart(cfg, out, best_method or "historical", 0.99))
    return paths
