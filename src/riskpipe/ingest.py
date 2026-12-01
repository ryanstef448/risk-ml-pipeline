"""Market-data ingestion.

Two interchangeable sources produce the same long-format frame
``[date, ticker, adj_close, volume]``:

* ``yfinance``  - Yahoo Finance daily bars (dividend/split adjusted), with retries and a
                  parquet cache so repeated runs and offline re-runs don't hit the API.
* ``synthetic`` - a deterministic regime-switching multi-asset simulation. Used by tests and
                  CI so the whole pipeline runs offline, and because its true regimes are
                  known, it lets the regime model be validated against ground truth.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from riskpipe.config import Config

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["date", "ticker", "adj_close", "volume"]


class IngestionError(RuntimeError):
    pass


def _cache_path(cfg: Config) -> Path:
    key = f"{sorted(cfg.universe.tickers)}|{cfg.data.start}|{cfg.data.end_date}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return cfg.path(cfg.data.cache_dir) / f"prices_{digest}.parquet"


def fetch_yfinance(tickers: list[str], start: str, end: str, max_retries: int = 3) -> pd.DataFrame:
    import yfinance as yf  # imported lazily: not needed for synthetic / cached runs

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                              progress=False, group_by="column", threads=True)
            if raw is None or raw.empty:
                raise IngestionError("yfinance returned no data")
            close = raw["Close"].stack().rename("adj_close")
            volume = raw["Volume"].stack().rename("volume")
            df = pd.concat([close, volume], axis=1).reset_index()
            df.columns = PRICE_COLUMNS
            missing = set(tickers) - set(df["ticker"])
            if missing:
                raise IngestionError(f"no data returned for {sorted(missing)}")
            return df
        except Exception as err:  # network errors, rate limits, partial responses
            last_err = err
            wait = 2 ** attempt
            log.warning("yfinance attempt %d/%d failed (%s); retrying in %ds",
                        attempt, max_retries, err, wait)
            time.sleep(wait)
    raise IngestionError(f"yfinance download failed after {max_retries} attempts") from last_err


# Regime parameters for the synthetic market: (annualised drift, annualised vol multiplier).
_SYNTH_REGIMES = {0: (0.12, 0.6), 1: (0.04, 1.0), 2: (-0.30, 2.6)}
_SYNTH_TRANSITIONS = np.array([[0.985, 0.013, 0.002],
                               [0.020, 0.965, 0.015],
                               [0.010, 0.050, 0.940]])


def simulate_prices(tickers: list[str], start: str, end: str, seed: int = 42,
                    return_regimes: bool = False):
    """Regime-switching correlated GBM. Asset 0 behaves like an equity index; bonds/gold
    are given lower or negative equity beta so diversification is realistic."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n, k = len(dates), len(tickers)
    regimes = np.zeros(n, dtype=int)
    for t in range(1, n):
        regimes[t] = rng.choice(3, p=_SYNTH_TRANSITIONS[regimes[t - 1]])
    base_vol = np.array([0.16, 0.21, 0.14, 0.15, 0.18, 0.12][:k] + [0.18] * max(0, k - 6))
    beta = np.array([1.0, 1.15, -0.25, 0.05, 0.8, 0.3][:k] + [0.5] * max(0, k - 6))
    rets = np.empty((n, k))
    for t in range(n):
        mu, vm = _SYNTH_REGIMES[regimes[t]]
        market = rng.standard_normal()
        idio = rng.standard_normal(k)
        shock = beta * market + np.sqrt(np.clip(1 - beta ** 2, 0.05, None)) * idio
        drift = np.where(beta > 0.5, mu, 0.03) / 252
        rets[t] = drift + base_vol * vm / np.sqrt(252) * shock
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    frame = pd.DataFrame(prices, index=dates, columns=tickers)
    df = frame.stack().rename("adj_close").reset_index()
    df.columns = ["date", "ticker", "adj_close"]
    df["volume"] = rng.integers(1_000_000, 50_000_000, len(df))
    if return_regimes:
        return df, pd.Series(regimes, index=dates, name="true_regime")
    return df


def load_prices(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    """Return validated-shape long price data for the configured universe."""
    tickers = cfg.universe.tickers
    if cfg.data.source == "synthetic":
        df = simulate_prices(tickers, cfg.data.start, cfg.data.end_date)
    elif cfg.data.source == "yfinance":
        cache = _cache_path(cfg)
        if cache.exists() and not refresh:
            log.info("loading cached prices from %s", cache)
            df = pd.read_parquet(cache)
        else:
            log.info("downloading %s from Yahoo Finance (%s -> %s)", tickers,
                     cfg.data.start, cfg.data.end_date)
            df = fetch_yfinance(tickers, cfg.data.start, cfg.data.end_date, cfg.data.max_retries)
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache, index=False)
    else:
        raise ValueError(f"unknown data.source: {cfg.data.source!r}")

    df = df[PRICE_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)
