"""Out-of-sample VaR backtesting.

For every day t, each method forecasts VaR using only returns up to t-1:

    historical           empirical quantile of the trailing window
    parametric_normal    normal quantile from the trailing window's mean / std
    ewma_normal          RiskMetrics: normal quantile with EWMA volatility (lambda = 0.94)
    filtered_historical  FHS: empirical quantile of EWMA-standardised returns x current EWMA vol
    regime_conditional   empirical quantile of trailing returns observed in the current regime
 The forecast is
compared with the realised return on day t; a loss larger than VaR is an *exception*.

Statistical tests
    Kupiec POF       - is the exception *rate* consistent with 1 - confidence?
    Christoffersen   - are exceptions *independent*, or do they cluster (a sign the model
                       reacts too slowly to changing volatility)?
    Conditional cov. - joint test of both (chi-squared, 2 d.o.f.).
A method passes when neither the coverage nor the conditional-coverage test rejects at 5%.
Among passing methods, lower average VaR (less capital held) and lower quantile loss are better.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from riskpipe.risk import historical_var_es, normal_var_es

MIN_REGIME_OBS = 60


def ewma_sigma(returns: pd.Series, lam: float, seed_obs: int = 20) -> pd.Series:
    """RiskMetrics EWMA volatility; value at t uses returns up to t-1 only.

    The recursion is seeded with the variance of the first ``seed_obs`` returns, so values
    before ``seed_obs`` are warm-up only and must never be used to forecast (callers pass
    ``seed_obs <= window``)."""
    r = returns.to_numpy()
    var = np.empty(len(r))
    var[0] = np.nanvar(r[:seed_obs])
    for t in range(1, len(r)):
        var[t] = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
    return pd.Series(np.sqrt(var), index=returns.index)


def rolling_var_forecasts(port_ret: pd.Series, regimes: pd.Series, *, window: int,
                          confidence_levels: list[float], methods: list[str],
                          ewma_lambda: float = 0.94) -> pd.DataFrame:
    """One-day-ahead VaR forecasts per method/confidence, plus realised returns."""
    r = port_ret.dropna()
    reg = regimes.reindex(r.index)
    # Seed only from data that precedes the first forecast (day `window`).
    sig = ewma_sigma(r, ewma_lambda, seed_obs=min(20, window))
    vals, reg_vals = r.to_numpy(), reg.to_numpy()
    # Returns standardised by the EWMA vol forecast made the day before (no look-ahead).
    z = vals / sig.to_numpy()
    # The regime known when forecasting day t is yesterday's label.
    reg_prev = reg.shift(1).to_numpy()
    rows = []
    for t in range(window, len(r)):
        hist = vals[t - window:t]
        hist_reg = reg_vals[t - window:t]
        for c in confidence_levels:
            f = {}
            if "historical" in methods:
                f["historical"] = historical_var_es(hist, c)[0]
            if "parametric_normal" in methods:
                f["parametric_normal"] = normal_var_es(hist.mean(), hist.std(ddof=1), c)[0]
            if "ewma_normal" in methods:
                f["ewma_normal"] = normal_var_es(0.0, sig.iloc[t], c)[0]
            if "filtered_historical" in methods:
                # Filtered historical simulation: empirical (fat-tailed) quantile of
                # standardised returns, rescaled by today's EWMA volatility forecast.
                f["filtered_historical"] = -np.quantile(z[t - window:t], 1 - c) * sig.iloc[t]
            if "regime_conditional" in methods:
                cur = reg_prev[t]
                same = hist[hist_reg == cur] if not pd.isna(cur) else np.array([])
                # Fall back to the unconditional window when the regime is unknown or rare.
                f["regime_conditional"] = historical_var_es(same if len(same) >= MIN_REGIME_OBS else hist, c)[0]
            for m, v in f.items():
                rows.append((r.index[t], m, c, v, vals[t]))
    out = pd.DataFrame(rows, columns=["date", "method", "confidence", "var_forecast", "realized_return"])
    out["exception"] = -out["realized_return"] > out["var_forecast"]
    return out


def kupiec_pof(n: int, x: int, p: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures LR test. Returns (LR statistic, p-value)."""
    if n == 0:
        return float("nan"), float("nan")
    pi = x / n

    def ll(prob: float) -> float:
        a = (n - x) * np.log(1 - prob) if x < n else 0.0
        b = x * np.log(prob) if x > 0 else 0.0
        return a + b

    lr = -2 * (ll(p) - ll(pi)) if 0 < pi < 1 else -2 * (ll(p) - 0.0)
    return float(lr), float(1 - stats.chi2.cdf(lr, df=1))


def christoffersen_independence(exceptions: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) independence LR test on the exception indicator sequence."""
    e = np.asarray(exceptions, dtype=int)
    prev, cur = e[:-1], e[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum())
    n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum())
    n11 = int(((prev == 1) & (cur == 1)).sum())
    if n01 + n11 == 0 or n00 + n01 == 0 or n10 + n11 == 0:
        return 0.0, 1.0
    pi0, pi1 = n01 / (n00 + n01), n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def safe_log(v: float) -> float:
        return np.log(v) if v > 0 else 0.0

    ll_null = (n00 + n10) * safe_log(1 - pi) + (n01 + n11) * safe_log(pi)
    ll_alt = (n00 * safe_log(1 - pi0) + n01 * safe_log(pi0)
              + n10 * safe_log(1 - pi1) + n11 * safe_log(pi1))
    lr = -2 * (ll_null - ll_alt)
    return float(lr), float(1 - stats.chi2.cdf(lr, df=1))


def quantile_loss(realized: np.ndarray, var_forecast: np.ndarray, confidence: float) -> float:
    """Pinball loss of the VaR quantile (lower = better calibrated + sharper)."""
    alpha = 1 - confidence
    q = -var_forecast
    hit = (realized < q).astype(float)
    return float(np.mean((alpha - hit) * (realized - q)))


def basel_zone(exceptions_last_250: int) -> str:
    """Basel traffic-light zone for a 99% VaR model over 250 days."""
    if exceptions_last_250 <= 4:
        return "green"
    return "yellow" if exceptions_last_250 <= 9 else "red"


def summarize_backtest(forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, c), g in forecasts.groupby(["method", "confidence"]):
        g = g.sort_values("date")
        n, x = len(g), int(g["exception"].sum())
        p = 1 - c
        lr_pof, p_pof = kupiec_pof(n, x, p)
        lr_ind, p_ind = christoffersen_independence(g["exception"].to_numpy())
        lr_cc = lr_pof + lr_ind
        p_cc = float(1 - stats.chi2.cdf(lr_cc, df=2))
        last250 = int(g["exception"].tail(250).sum())
        rows.append({
            "method": method, "confidence": c, "n_obs": n, "exceptions": x,
            "expected_exceptions": round(n * p, 1), "exception_rate": x / n,
            "kupiec_lr": lr_pof, "kupiec_p": p_pof,
            "christoffersen_lr": lr_ind, "christoffersen_p": p_ind,
            "cond_coverage_p": p_cc,
            "avg_var": g["var_forecast"].mean(),
            "quantile_loss": quantile_loss(g["realized_return"].to_numpy(), g["var_forecast"].to_numpy(), c),
            "exceptions_last_250": last250,
            "basel_zone": basel_zone(last250) if c == 0.99 else None,
            "verdict": "pass" if (p_pof > 0.05 and p_cc > 0.05) else "reject",
        })
    return pd.DataFrame(rows).sort_values(["confidence", "quantile_loss"]).reset_index(drop=True)
