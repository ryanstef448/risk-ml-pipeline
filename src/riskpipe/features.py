"""Return and risk features. Every rolling feature is trailing-only (uses data up to and
including day t), so nothing computed here can leak future information."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riskpipe.config import FeatureConfig


def asset_features(prices: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Per-asset daily features in long format."""
    out = []
    for _, g in prices.sort_values("date").groupby("ticker"):
        g = g.copy()
        px = g["adj_close"]
        g["simple_return"] = px.pct_change()
        g["log_return"] = np.log(px / px.shift(1))
        g["vol_21d"] = g["log_return"].rolling(cfg.vol_window).std() * np.sqrt(cfg.annualization)
        g["vol_63d"] = g["log_return"].rolling(cfg.long_vol_window).std() * np.sqrt(cfg.annualization)
        g["return_21d"] = px / px.shift(cfg.vol_window) - 1
        g["cumulative_return"] = px / px.iloc[0] - 1
        g["drawdown"] = px / px.cummax() - 1
        out.append(g)
    return pd.concat(out, ignore_index=True)


def wide_returns(features: pd.DataFrame, kind: str = "simple_return") -> pd.DataFrame:
    """Date x ticker matrix of returns, restricted to dates where every asset traded."""
    return features.pivot(index="date", columns="ticker", values=kind).dropna()


def regime_features(features: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """Features describing the market state, computed on the benchmark.

    * log_vol_21d  - short-term realised volatility (log, to tame its right skew)
    * vol_ratio    - 21d / 63d vol: >1 means volatility is rising (stress building)
    * return_21d   - one-month trend
    * drawdown     - distance from the running peak
    Daily returns are deliberately *not* used: day-to-day noise dominates the clusters.
    """
    b = features[features["ticker"] == benchmark].set_index("date")
    x = pd.DataFrame({
        "log_vol_21d": np.log(b["vol_21d"]),
        "vol_ratio": b["vol_21d"] / b["vol_63d"],
        "return_21d": b["return_21d"],
        "drawdown": b["drawdown"],
    })
    return x.replace([np.inf, -np.inf], np.nan).dropna()


def portfolio_returns(simple_returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Daily portfolio return with daily rebalancing to target weights.

    Uses *simple* returns: portfolio simple return is the weighted sum of asset simple
    returns, whereas log returns do not aggregate across assets.
    """
    w = pd.Series(weights).reindex(simple_returns.columns)
    if w.isna().any():
        raise ValueError(f"missing weights for {list(w[w.isna()].index)}")
    return (simple_returns * w).sum(axis=1).rename("portfolio_return")


def portfolio_path(port_ret: pd.Series) -> pd.DataFrame:
    growth = (1 + port_ret).cumprod()
    return pd.DataFrame({
        "portfolio_return": port_ret,
        "cumulative_return": growth - 1,
        "drawdown": growth / growth.cummax() - 1,
    })
