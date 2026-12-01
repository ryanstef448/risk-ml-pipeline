"""Value at Risk and Expected Shortfall.

Convention: VaR and ES are reported as **positive loss fractions** of portfolio value over a
1-day horizon. ``var_95 = 0.0121`` means "on 95% of days the loss should not exceed 1.21%".
ES (a.k.a. CVaR) is the average loss on the days that do exceed VaR, so ES >= VaR always.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def historical_var_es(returns: np.ndarray | pd.Series, confidence: float) -> tuple[float, float]:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    q = np.quantile(r, 1 - confidence)
    tail = r[r <= q]
    return float(-q), float(-tail.mean())


def normal_var_es(mu: float, sigma: float, confidence: float) -> tuple[float, float]:
    alpha = 1 - confidence
    z = stats.norm.ppf(alpha)
    var = -(mu + z * sigma)
    es = -(mu - sigma * stats.norm.pdf(z) / alpha)
    return float(var), float(es)


def monte_carlo_var_es(returns_wide: pd.DataFrame, weights: dict[str, float], confidence: float,
                       n_sims: int = 50_000, dof: float = 5.0, seed: int = 7) -> tuple[float, float]:
    """Multivariate Student-t simulation (fat tails) matched to the sample mean/covariance."""
    rng = np.random.default_rng(seed)
    w = np.array([weights[c] for c in returns_wide.columns])
    mu = returns_wide.mean().to_numpy()
    cov = returns_wide.cov().to_numpy() * (dof - 2) / dof  # so simulated cov == sample cov
    z = rng.multivariate_normal(np.zeros(len(w)), cov, size=n_sims)
    chi = rng.chisquare(dof, size=(n_sims, 1))
    sims = mu + z / np.sqrt(chi / dof)
    return historical_var_es(sims @ w, confidence)


def risk_summary(port_ret: pd.Series, returns_wide: pd.DataFrame, weights: dict[str, float],
                 regime_labels: pd.Series, confidence_levels: list[float],
                 n_sims: int = 50_000, seed: int = 7) -> pd.DataFrame:
    """VaR/ES by method and confidence, for the full sample and for each regime."""
    rows = []
    aligned = pd.concat([port_ret, regime_labels.rename("regime")], axis=1).dropna(subset=["portfolio_return"])
    scopes = [("All days", aligned)]
    scopes += [(label, g) for label, g in aligned.dropna(subset=["regime"]).groupby("regime")]
    for scope, g in scopes:
        r = g["portfolio_return"]
        for c in confidence_levels:
            estimates = {
                "historical": historical_var_es(r, c),
                "parametric_normal": normal_var_es(r.mean(), r.std(), c),
            }
            if scope == "All days":
                estimates["monte_carlo_t"] = monte_carlo_var_es(returns_wide, weights, c, n_sims, seed=seed)
            for method, (var, es) in estimates.items():
                rows.append({"scope": scope, "method": method, "confidence": c,
                             "var": var, "es": es, "n_obs": len(r)})
    return pd.DataFrame(rows)


def regime_profile(port_ret: pd.Series, regime_labels: pd.Series, annualization: int = 252) -> pd.DataFrame:
    """Return / risk characteristics of the portfolio inside each regime."""
    df = pd.concat([port_ret, regime_labels.rename("regime")], axis=1).dropna()
    out = df.groupby("regime")["portfolio_return"].agg(
        days="size",
        ann_return=lambda r: (1 + r).prod() ** (annualization / len(r)) - 1,
        ann_vol=lambda r: r.std() * np.sqrt(annualization),
        worst_day=lambda r: r.min(),
    )
    out["share_of_days"] = out["days"] / out["days"].sum()
    out["sharpe_0rf"] = out["ann_return"] / out["ann_vol"]
    return out.reset_index()


def es_contributions(returns_wide: pd.DataFrame, weights: dict[str, float],
                     confidence: float) -> pd.DataFrame:
    """Euler decomposition of historical ES: each asset's average loss on portfolio tail days.

    Contributions sum exactly to portfolio ES, showing *where* tail risk comes from (which can
    differ sharply from capital weights).
    """
    w = pd.Series(weights).reindex(returns_wide.columns)
    port = returns_wide @ w
    q = np.quantile(port, 1 - confidence)
    tail = returns_wide[port <= q]
    contrib = -(tail.mean() * w)
    return pd.DataFrame({
        "ticker": contrib.index,
        "weight": w.values,
        "es_contribution": contrib.values,
        "pct_of_es": (contrib / contrib.sum()).values,
    })
