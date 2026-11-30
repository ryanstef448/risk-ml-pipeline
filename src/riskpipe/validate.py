"""Data-quality checks on ingested prices.

Each check returns zero or more ``Issue`` records. ``error`` issues stop the pipeline
(they would silently corrupt risk numbers); ``warning`` issues are logged and stored in
the ``dq_checks`` table for review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Issue:
    check: str
    severity: str  # "error" | "warning"
    ticker: str | None
    detail: str


class DataQualityError(RuntimeError):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        msgs = "; ".join(f"{i.check}[{i.ticker}]: {i.detail}" for i in issues)
        super().__init__(f"{len(issues)} blocking data-quality issue(s): {msgs}")


def check_prices(df: pd.DataFrame, expected_tickers: list[str], *, max_abs_return: float = 0.25,
                 stale_days: int = 5, max_gap_bdays: int = 5) -> list[Issue]:
    issues: list[Issue] = []

    missing = sorted(set(expected_tickers) - set(df["ticker"]))
    for t in missing:
        issues.append(Issue("missing_ticker", "error", t, "no rows returned"))

    dups = df[df.duplicated(["date", "ticker"], keep=False)]
    for t, g in dups.groupby("ticker"):
        issues.append(Issue("duplicate_rows", "error", t, f"{len(g)} duplicated (date, ticker) rows"))

    nulls = df[df["adj_close"].isna()]
    for t, g in nulls.groupby("ticker"):
        issues.append(Issue("null_price", "warning", t, f"{len(g)} null prices (dropped)"))

    bad = df[df["adj_close"] <= 0]
    for t, g in bad.groupby("ticker"):
        issues.append(Issue("non_positive_price", "error", t, f"{len(g)} rows <= 0"))

    for t, g in df.dropna(subset=["adj_close"]).groupby("ticker"):
        g = g.sort_values("date")
        r = g["adj_close"].pct_change()
        extreme = g.loc[r.abs() > max_abs_return, "date"]
        if len(extreme):
            issues.append(Issue("extreme_return", "warning", t,
                                f"{len(extreme)} daily moves > {max_abs_return:.0%} "
                                f"(first {extreme.iloc[0]:%Y-%m-%d}); verify corporate actions"))
        run = (g["adj_close"].diff() == 0).astype(int)
        longest = run.groupby((run == 0).cumsum()).sum().max()
        if longest >= stale_days:
            issues.append(Issue("stale_price", "warning", t,
                                f"price unchanged for {longest} consecutive days"))
        gaps = np.busday_count(g["date"].values[:-1].astype("datetime64[D]"),
                               g["date"].values[1:].astype("datetime64[D]"))
        if len(gaps) and gaps.max() > max_gap_bdays:
            issues.append(Issue("calendar_gap", "warning", t,
                                f"largest gap {gaps.max()} business days"))

    counts = df.groupby("ticker")["date"].nunique()
    if len(counts) > 1 and counts.max() - counts.min() > 5:
        issues.append(Issue("misaligned_history", "warning", None,
                            f"row counts differ across tickers: {counts.to_dict()}"))
    return issues


def validate_prices(df: pd.DataFrame, expected_tickers: list[str]) -> tuple[pd.DataFrame, list[Issue]]:
    """Run checks; raise on blocking issues; return cleaned data plus the issue log."""
    issues = check_prices(df, expected_tickers)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        raise DataQualityError(errors)
    clean = df.dropna(subset=["adj_close"])
    return clean, issues


def issues_frame(issues: list[Issue]) -> pd.DataFrame:
    return pd.DataFrame([asdict(i) for i in issues], columns=["check", "severity", "ticker", "detail"])
