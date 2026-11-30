import numpy as np
from sklearn.metrics import adjusted_rand_score

from riskpipe.config import FeatureConfig
from riskpipe.features import asset_features, regime_features
from riskpipe.regimes import fit_regime_model, regime_diagnostics, walk_forward_regimes


def _x(prices):
    return regime_features(asset_features(prices, FeatureConfig()), "SPY")


def test_walk_forward_has_no_look_ahead(synthetic):
    """Labels for past dates must be identical whether or not later data exists."""
    x = _x(synthetic[0])
    short = walk_forward_regimes(x.iloc[:900], 3, 504, 21)
    full = walk_forward_regimes(x, 3, 504, 21)
    np.testing.assert_array_equal(short["regime_id"].to_numpy(),
                                  full.loc[short.index, "regime_id"].to_numpy())
    assert (full["model_fit_date"] < full.index).all()


def test_regimes_are_ordered_by_volatility(synthetic):
    x = _x(synthetic[0])
    labels = fit_regime_model(x, 3).predict(x)
    vol_by_regime = [x["log_vol_21d"][labels == r].mean() for r in range(3)]
    assert vol_by_regime == sorted(vol_by_regime)


def test_model_recovers_known_synthetic_regimes(synthetic):
    """On simulated data with known regimes, out-of-sample labels should track the truth."""
    prices, truth = synthetic
    x = _x(prices)
    wf = walk_forward_regimes(x, 3, 504, 21)
    # Features lag the true state (rolling windows), so compare with a smoothed truth.
    smoothed = truth.rolling(21).apply(lambda s: np.bincount(s.astype(int)).argmax()).reindex(wf.index)
    ari = adjusted_rand_score(smoothed, wf["regime_id"])
    assert ari > 0.3
    calm, stress = wf["regime_id"] == 0, wf["regime_id"] == 2
    assert (truth.reindex(wf.index)[stress] == 2).mean() > (truth.reindex(wf.index)[calm] == 2).mean()


def test_diagnostics_transition_matrix_rows_sum_to_one(synthetic):
    x = _x(synthetic[0])
    diag = regime_diagnostics(walk_forward_regimes(x, 3, 504, 21)["regime_id"], 3)
    assert np.allclose(np.array(diag["transition_matrix"]).sum(axis=1), 1.0)
    assert abs(sum(diag["share_of_days"].values()) - 1) < 1e-9
