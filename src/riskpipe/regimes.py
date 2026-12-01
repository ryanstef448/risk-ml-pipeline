"""Market-regime classification with K-Means, fitted walk-forward to avoid look-ahead bias.

Why walk-forward: fitting a clustering model on the full history and then labelling past
days means each historical label depends on data that did not exist yet (e.g. 2020 crash
volatility shaping what counted as "high volatility" in 2015). Here the model is refit on
an expanding window every ``refit_every`` days, and each day is labelled only by a model
trained on data strictly before it.

Label stability: K-Means cluster ids are arbitrary and change between fits. After each fit
the clusters are ranked by their centre's volatility, so regime 0 is always the calmest
and regime k-1 always the most volatile.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

VOL_FEATURE = "log_vol_21d"


@dataclass
class RegimeModel:
    scaler: StandardScaler
    kmeans: KMeans
    rank_of_cluster: np.ndarray  # cluster id -> volatility rank

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        clusters = self.kmeans.predict(self.scaler.transform(x.values))
        return self.rank_of_cluster[clusters]


def fit_regime_model(x: pd.DataFrame, k: int, random_state: int = 42) -> RegimeModel:
    scaler = StandardScaler().fit(x.values)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(scaler.transform(x.values))
    centres = scaler.inverse_transform(km.cluster_centers_)
    vol_col = list(x.columns).index(VOL_FEATURE)
    rank_of_cluster = np.argsort(np.argsort(centres[:, vol_col]))
    return RegimeModel(scaler, km, rank_of_cluster)


def walk_forward_regimes(x: pd.DataFrame, k: int, min_train_days: int, refit_every: int,
                         random_state: int = 42) -> pd.DataFrame:
    """Out-of-sample regime label for every date after the initial training window."""
    if len(x) <= min_train_days:
        raise ValueError(f"need more than {min_train_days} observations, got {len(x)}")
    rows = []
    for start in range(min_train_days, len(x), refit_every):
        train = x.iloc[:start]
        model = fit_regime_model(train, k, random_state)
        block = x.iloc[start:start + refit_every]
        rows.append(pd.DataFrame({
            "regime_id": model.predict(block),
            "model_fit_date": train.index[-1],
            "train_size": len(train),
        }, index=block.index))
    out = pd.concat(rows)
    out.index.name = "date"
    return out


def in_sample_regimes(x: pd.DataFrame, k: int, random_state: int = 42) -> pd.Series:
    """The naive approach (fit on everything, label everything) -- kept only for comparison."""
    model = fit_regime_model(x, k, random_state)
    return pd.Series(model.predict(x), index=x.index, name="regime_id")


def select_k(x: pd.DataFrame, candidates: list[int], random_state: int = 42) -> pd.DataFrame:
    """Silhouette score per candidate k (higher = better separated clusters)."""
    z = StandardScaler().fit_transform(x.values)
    rows = []
    for k in candidates:
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(z)
        rows.append({"k": k, "silhouette": silhouette_score(z, labels, sample_size=min(5000, len(z)),
                                                             random_state=random_state)})
    return pd.DataFrame(rows)


def regime_diagnostics(labels: pd.Series, k: int) -> dict:
    """Persistence statistics: share of days, mean spell length, transition matrix."""
    vals = labels.to_numpy()
    trans = np.zeros((k, k))
    for a, b in zip(vals[:-1], vals[1:], strict=True):
        trans[a, b] += 1
    trans = trans / trans.sum(axis=1, keepdims=True).clip(min=1)
    spells = pd.Series(vals).ne(pd.Series(vals).shift()).cumsum()
    spell_lengths = pd.Series(vals).groupby(spells).agg(["first", "size"])
    return {
        "share_of_days": {int(r): float((vals == r).mean()) for r in range(k)},
        "mean_spell_days": {int(r): float(spell_lengths.loc[spell_lengths["first"] == r, "size"].mean())
                            for r in range(k)},
        "transition_matrix": trans.round(4).tolist(),
    }


def look_ahead_impact(x: pd.DataFrame, walk_forward: pd.DataFrame, k: int,
                      random_state: int = 42) -> dict:
    """How differently would the naive in-sample model have labelled the same days?"""
    naive = in_sample_regimes(x, k, random_state).reindex(walk_forward.index)
    wf = walk_forward["regime_id"]
    return {
        "days_compared": int(len(wf)),
        "label_disagreement_rate": float((naive != wf).mean()),
        "adjusted_rand_index": float(adjusted_rand_score(naive, wf)),
    }
