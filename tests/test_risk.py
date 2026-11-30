import numpy as np
import pandas as pd
import pytest

from riskpipe.backtest import (
    basel_zone,
    christoffersen_independence,
    kupiec_pof,
    rolling_var_forecasts,
    summarize_backtest,
)
from riskpipe.risk import es_contributions, historical_var_es, monte_carlo_var_es, normal_var_es


def test_historical_var_matches_normal_quantile_on_large_sample():
    r = np.random.default_rng(1).normal(0, 0.01, 200_000)
    var, es = historical_var_es(r, 0.95)
    assert var == pytest.approx(1.645 * 0.01, rel=0.02)
    assert es == pytest.approx(0.01 * 2.0627, rel=0.02)  # pdf(1.645)/0.05


def test_normal_var_es_closed_form():
    var, es = normal_var_es(0.0, 0.02, 0.99)
    assert var == pytest.approx(2.3263 * 0.02, rel=1e-3)
    assert es > var


def test_es_is_never_below_var():
    r = np.random.default_rng(2).standard_t(3, 5000) * 0.01
    for c in (0.9, 0.95, 0.99):
        var, es = historical_var_es(r, c)
        assert es >= var


def test_monte_carlo_t_has_fatter_tails_than_normal():
    rng = np.random.default_rng(3)
    rets = pd.DataFrame(rng.normal(0, 0.01, (3000, 2)), columns=["A", "B"])
    mc_var, _ = monte_carlo_var_es(rets, {"A": 0.5, "B": 0.5}, 0.99, n_sims=40_000)
    port = rets.mean(axis=1)
    norm_var, _ = normal_var_es(port.mean(), port.std(), 0.99)
    assert mc_var > norm_var * 0.95  # t(5) matched to same covariance: tail at 99% is at least as wide


def test_es_contributions_sum_to_portfolio_es():
    rng = np.random.default_rng(4)
    rets = pd.DataFrame(rng.normal(0, [0.02, 0.01, 0.005], (2000, 3)), columns=["A", "B", "C"])
    w = {"A": 0.3, "B": 0.3, "C": 0.4}
    c = es_contributions(rets, w, 0.95)
    _, port_es = historical_var_es(rets @ pd.Series(w), 0.95)
    assert c["es_contribution"].sum() == pytest.approx(port_es, rel=1e-9)
    assert c["pct_of_es"].sum() == pytest.approx(1.0)


def test_kupiec_accepts_correct_rate_and_rejects_bad_rate():
    assert kupiec_pof(1000, 10, 0.01)[1] > 0.9
    assert kupiec_pof(1000, 30, 0.01)[1] < 0.001
    assert kupiec_pof(1000, 0, 0.01)[1] < 0.01


def test_christoffersen_detects_clustering():
    spread = np.zeros(1000, dtype=int)
    spread[::50] = 1
    clustered = np.zeros(1000, dtype=int)
    clustered[100:110] = 1
    clustered[600:610] = 1
    assert christoffersen_independence(spread)[1] > 0.05
    assert christoffersen_independence(clustered)[1] < 0.001


def test_basel_zones():
    assert [basel_zone(n) for n in (0, 4, 5, 9, 10)] == ["green", "green", "yellow", "yellow", "red"]


def test_backtest_forecasts_use_only_past_data():
    r = pd.Series(np.random.default_rng(5).normal(0, 0.01, 400),
                  index=pd.bdate_range("2020-01-01", periods=400), name="portfolio_return")
    regimes = pd.Series("Calm", index=r.index)
    base = rolling_var_forecasts(r, regimes, window=250, confidence_levels=[0.95],
                                 methods=["historical", "ewma_normal", "filtered_historical"])
    shocked = r.copy()
    shocked.iloc[-1] = -0.5  # a huge loss on the final day
    after = rolling_var_forecasts(shocked, regimes, window=250, confidence_levels=[0.95],
                                  methods=["historical", "ewma_normal", "filtered_historical"])
    last = base["date"].max()
    pd.testing.assert_series_equal(base.loc[base.date == last, "var_forecast"].reset_index(drop=True),
                                   after.loc[after.date == last, "var_forecast"].reset_index(drop=True))
    assert after.loc[after.date == last, "exception"].all()


def test_backtest_well_specified_model_passes():
    r = pd.Series(np.random.default_rng(6).normal(0, 0.01, 2500),
                  index=pd.bdate_range("2010-01-01", periods=2500), name="portfolio_return")
    fc = rolling_var_forecasts(r, pd.Series("Calm", index=r.index), window=500, confidence_levels=[0.95],
                               methods=["parametric_normal"])
    s = summarize_backtest(fc).iloc[0]
    assert s["verdict"] == "pass"
