"""K-means clusters of customers on log-scaled, standardised RFM."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

CLUSTER_COUNTS = range(2, 9)
SEEDS = range(10)
# Rules fixed in advance. Two clusters only separate active from inactive customers, which is
# less than the rule-based segments already say.
MIN_CLUSTERS = 3
MIN_CLUSTER_SHARE = 0.05
MIN_STABILITY = 0.9
WEAK_SILHOUETTE = 0.5
OUTLIER_DEVIATIONS = 3


def scale(customers: pd.DataFrame) -> np.ndarray:
    """Return standardised logarithms. A net value below zero counts as zero."""
    values = customers[["recency", "frequency", "monetary"]].astype("float64").clip(lower=0)
    logs = np.log1p(values.to_numpy())
    spread = logs.std(axis=0)
    return (logs - logs.mean(axis=0)) / np.where(spread > 0, spread, 1)


def fit(features: np.ndarray, clusters: int, seed: int = 0) -> np.ndarray:
    return KMeans(clusters, n_init=10, random_state=seed).fit_predict(features)


def compare_counts(features: np.ndarray, counts=CLUSTER_COUNTS, seeds=SEEDS) -> pd.DataFrame:
    """Measure the separation, stability across seeds and smallest cluster of each count."""
    rows = []
    for clusters in counts:
        runs = [fit(features, clusters, seed) for seed in seeds]
        agreement = [adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]
        rows.append({
            "clusters": clusters,
            "silhouette": float(silhouette_score(features, runs[0])),
            "mean_agreement": float(np.mean(agreement)),
            "lowest_agreement": float(np.min(agreement)),
            "smallest_share": float(np.bincount(runs[0]).min() / len(features)),
        })
    table = pd.DataFrame(rows)
    table["is_eligible"] = (
        (table["clusters"] >= MIN_CLUSTERS) & (table["mean_agreement"] >= MIN_STABILITY)
        & (table["smallest_share"] >= MIN_CLUSTER_SHARE))
    return table


def choose_count(comparison: pd.DataFrame) -> int:
    """Return the eligible count with the best silhouette, or the best of all if none is."""
    eligible = comparison[comparison["is_eligible"]]
    candidates = eligible if len(eligible) else comparison
    return int(candidates.loc[candidates["silhouette"].idxmax(), "clusters"])


def assign_clusters(customers: pd.DataFrame, features: np.ndarray, clusters: int) -> pd.Series:
    """Number the clusters from 1, the highest median net value first."""
    labels = pd.Series(fit(features, clusters), index=customers.index)
    order = customers["monetary"].groupby(labels).median().sort_values(ascending=False).index
    return labels.map({label: number for number, label in enumerate(order, 1)})


def find_outliers(features: np.ndarray) -> np.ndarray:
    """Mark customers with unusually many orders or a high net value, even on a log scale."""
    return (features[:, 1:] > OUTLIER_DEVIATIONS).any(axis=1)


def agreement_without(features: np.ndarray, labels: pd.Series, outliers: np.ndarray) -> float:
    """Compare the clusters of the other customers with those found when outliers are left out."""
    rest = fit(features[~outliers], labels.nunique())
    return float(adjusted_rand_score(labels[~outliers], rest))
