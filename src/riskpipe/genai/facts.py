"""Verified facts: the only numbers the LLM is allowed to state.

Facts are derived from the pipeline's results file (itself computed from the database), so
every number in a generated briefing can be traced back to a stored, tested calculation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Fact:
    value: float | int | str
    unit: str  # fraction | count | days | text | date
    description: str

    @property
    def display(self) -> str:
        if self.unit == "fraction":
            return f"{self.value:.2%}"
        if self.unit in ("count", "days"):
            return f"{int(self.value):,}"
        if self.unit == "ratio":
            return f"{self.value:.2f}"
        return str(self.value)


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def build_facts(results: dict) -> dict[str, Fact]:
    f: dict[str, Fact] = {}
    d, p, rg, rk, bt = (results[k] for k in ("data", "portfolio", "regimes", "risk", "backtest"))

    f["as_of_date"] = Fact(d["last_date"], "date", "last trading day in the data")
    f["history_start"] = Fact(d["first_date"], "date", "first trading day in the data")
    f["portfolio"] = Fact(", ".join(f"{t} {w:.0%}" for t, w in d["weights"].items()), "text",
                          "portfolio holdings and weights")
    f["ann_return"] = Fact(p["ann_return"], "fraction", "annualised portfolio return over the full history")
    f["ann_vol"] = Fact(p["ann_vol"], "fraction", "annualised portfolio volatility")
    f["max_drawdown"] = Fact(p["max_drawdown"], "fraction", "worst peak-to-trough decline")
    f["current_drawdown"] = Fact(p["current_drawdown"], "fraction", "current decline from the peak")
    f["return_last_21d"] = Fact(p["return_last_21d"], "fraction", "portfolio return over the last 21 trading days")

    f["current_regime"] = Fact(rg["current_regime"], "text", "market regime as of the latest date")
    f["current_regime_since"] = Fact(rg["current_regime_since"], "date", "date the current regime began")
    for label, share in rg["share_of_days"].items():
        f[f"share_of_days_{_slug(label)}"] = Fact(share, "fraction", f"share of days in the {label} regime")
    f["lookahead_disagreement_rate"] = Fact(
        rg["look_ahead_check"]["label_disagreement_rate"], "fraction",
        "share of days a naive full-history model labels differently from the walk-forward model")
    for row in rg["profile"]:
        s = _slug(row["regime"])
        f[f"ann_return_{s}"] = Fact(row["ann_return"], "fraction", f"annualised return in the {row['regime']} regime")
        f[f"ann_vol_{s}"] = Fact(row["ann_vol"], "fraction", f"annualised volatility in the {row['regime']} regime")

    for c in ("0.95", "0.99"):
        pct = int(round(float(c) * 100))
        h = rk["all_days"][c]["historical"]
        f[f"var_{pct}"] = Fact(h["var"], "fraction", f"{pct}% 1-day historical VaR, all days")
        f[f"es_{pct}"] = Fact(h["es"], "fraction", f"{pct}% 1-day historical Expected Shortfall, all days")
        for label, vals in rk["by_regime"].items():
            s = _slug(label)
            f[f"var_{pct}_{s}"] = Fact(vals[c]["var"], "fraction", f"{pct}% 1-day VaR in the {label} regime")
            f[f"es_{pct}_{s}"] = Fact(vals[c]["es"], "fraction", f"{pct}% 1-day ES in the {label} regime")
        cur = rk["by_regime"].get(rg["current_regime"])
        if cur:
            f[f"var_{pct}_current_regime"] = Fact(cur[c]["var"], "fraction", f"{pct}% VaR in the current regime")
            f[f"es_{pct}_current_regime"] = Fact(cur[c]["es"], "fraction", f"{pct}% ES in the current regime")

    top = max(rk["es_contributions_95"], key=lambda r: r["pct_of_es"])
    f["top_es_contributor"] = Fact(top["ticker"], "text", "asset contributing most to 95% ES")
    f["top_es_contributor_share"] = Fact(top["pct_of_es"], "fraction", "its share of portfolio 95% ES")

    summary = {(r["method"], str(r["confidence"])): r for r in bt["summary"]}
    for c in ("0.95", "0.99"):
        pct = int(round(float(c) * 100))
        best = bt["best_methods"][c]
        chosen = best["best_passing"] or best["lowest_quantile_loss"]
        row = summary[(chosen, c)]
        f[f"backtest_method_{pct}"] = Fact(chosen, "text", f"best-performing VaR method at {pct}% in backtest")
        f[f"backtest_verdict_{pct}"] = Fact(row["verdict"], "text", f"backtest verdict for that method at {pct}%")
        f[f"backtest_exceptions_{pct}"] = Fact(row["exceptions"], "count", f"VaR exceptions at {pct}%")
        f[f"backtest_expected_{pct}"] = Fact(row["expected_exceptions"], "ratio",
                                             f"expected exceptions at {pct}%")
        f["backtest_days"] = Fact(row["n_obs"], "count", "out-of-sample backtest days")
        if isinstance(row.get("basel_zone"), str):
            f["basel_zone_99"] = Fact(row["basel_zone"], "text", "Basel traffic-light zone (99%, last 250 days)")
    return f


def load_facts(results_path: str | Path) -> dict[str, Fact]:
    return build_facts(json.loads(Path(results_path).read_text()))


def facts_for_prompt(facts: dict[str, Fact]) -> str:
    """Compact JSON block given to the model: key -> display value + meaning."""
    return json.dumps({k: {"value": v.display, "meaning": v.description} for k, v in facts.items()}, indent=1)
