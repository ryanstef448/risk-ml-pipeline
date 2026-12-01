import numpy as np
import pandas as pd
import pytest

from riskpipe.config import FeatureConfig, load_config
from riskpipe.features import asset_features, portfolio_returns, wide_returns
from riskpipe.validate import DataQualityError, check_prices, validate_prices


def _prices(values, ticker="AAA", start="2024-01-01"):
    dates = pd.bdate_range(start, periods=len(values))
    return pd.DataFrame({"date": dates, "ticker": ticker, "adj_close": values, "volume": 1})


def test_config_rejects_weights_not_summing_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        load_config(**{"universe.assets.SPY.weight": 0.9})


def test_features_returns_and_drawdown():
    f = asset_features(_prices([100, 110, 99, 121]), FeatureConfig(vol_window=2, long_vol_window=3))
    assert f["simple_return"].iloc[1] == pytest.approx(0.10)
    assert f["log_return"].iloc[2] == pytest.approx(np.log(99 / 110))
    assert f["drawdown"].iloc[2] == pytest.approx(99 / 110 - 1)
    assert f["drawdown"].iloc[3] == 0
    assert f["cumulative_return"].iloc[-1] == pytest.approx(0.21)


def test_rolling_features_are_trailing_only():
    """Appending future prices must not change any feature value already computed."""
    base = list(100 + np.cumsum(np.random.default_rng(0).normal(0, 1, 120)))
    cfg = FeatureConfig()
    short = asset_features(_prices(base[:100]), cfg)
    long = asset_features(_prices(base), cfg).iloc[:100]
    cols = ["simple_return", "vol_21d", "vol_63d", "return_21d", "drawdown"]
    pd.testing.assert_frame_equal(short[cols].reset_index(drop=True), long[cols].reset_index(drop=True))


def test_portfolio_uses_simple_returns_weighted():
    rets = pd.DataFrame({"A": [0.10, -0.05], "B": [0.00, 0.05]})
    port = portfolio_returns(rets, {"A": 0.5, "B": 0.5})
    assert port.tolist() == pytest.approx([0.05, 0.0])


def test_validation_blocks_duplicates_and_bad_prices():
    df = pd.concat([_prices([10, 11, 12]), _prices([10, 11, 12]).iloc[:1]])
    df.loc[df.index[-1], "adj_close"] = -1
    with pytest.raises(DataQualityError) as e:
        validate_prices(df, ["AAA"])
    checks = {i.check for i in e.value.issues}
    assert {"duplicate_rows", "non_positive_price"} <= checks


def test_validation_warns_on_stale_and_extreme_moves():
    issues = check_prices(_prices([10, 10, 10, 10, 10, 10, 20, 21]), ["AAA"])
    checks = {i.check: i.severity for i in issues}
    assert checks["stale_price"] == "warning"
    assert checks["extreme_return"] == "warning"


def test_validation_flags_missing_ticker():
    issues = check_prices(_prices([1, 2, 3]), ["AAA", "BBB"])
    assert any(i.check == "missing_ticker" and i.ticker == "BBB" for i in issues)


def test_wide_returns_drops_dates_missing_any_asset():
    a = _prices([10, 11, 12, 13], "A")
    b = _prices([20, 21, 22], "B")
    f = asset_features(pd.concat([a, b]), FeatureConfig())
    assert len(wide_returns(f)) == 2
