"""Poisson regression with many group effects, for sales that are often zero.

The coefficients describe proportional differences in expected sales, as a log-linear model does,
but days or weeks without sales need no special treatment. Group effects, such as one level per
product, are removed by weighted averaging instead of being estimated as thousands of columns.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from demandiq.errors import DatasetError

Z_95 = 1.959964
MAX_STEPS = 100
MAX_SWEEPS = 2_000


@dataclass(frozen=True)
class Effects:
    """Estimates in the order of the columns of X. Rows of groups without sales are not used."""

    coefficients: np.ndarray
    errors: np.ndarray
    rows: int


def fit_effects(
    y: np.ndarray, x: np.ndarray, groups: Sequence[np.ndarray], clusters: Sequence[np.ndarray],
    trend: np.ndarray | None = None,
) -> Effects:
    """Regress sales on x with one level for every value of each array in `groups`.

    With `trend`, every value of the first group also has its own linear trend over it. Standard
    errors allow for any dependence within each array in `clusters`, one or two of them.
    """
    y, x = np.asarray(y, dtype="float64"), np.asarray(x, dtype="float64")
    x = x.reshape(len(y), -1)
    used = _with_sales(y, groups)
    if not used.any():
        raise DatasetError("There are no sales to analyse")
    y, x = y[used], x[used]
    groups = [np.unique(group[used], return_inverse=True)[1] for group in groups]
    trend = None if trend is None else np.asarray(trend, dtype="float64")[used]

    mean = (y + y.mean()) / 2
    linear = np.log(mean)
    deviance = np.inf
    for _ in range(MAX_STEPS):
        working = linear + (y - mean) / mean
        residuals = _remove_groups(np.column_stack([working, x]), mean, groups, trend)
        target, regressors = residuals[:, 0], residuals[:, 1:]
        weighted = regressors * mean[:, None]
        information = weighted.T @ regressors
        if np.linalg.matrix_rank(information, hermitian=True) < x.shape[1] or (
                np.diag(information) <= 1e-9 * (mean[:, None] * x**2).sum(axis=0)).any():
            raise DatasetError("There is too little variation within the groups to estimate effects")
        coefficients = np.linalg.solve(information, weighted.T @ target)
        linear = np.clip(working - (target - regressors @ coefficients), -30, 30)
        mean = np.exp(linear)
        previous, deviance = deviance, 2 * float(
            (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mean), 0) - (y - mean)).sum())
        if abs(previous - deviance) <= 1e-9 * (abs(deviance) + 1):
            break
    else:
        raise DatasetError("The regression did not converge")

    bread = np.linalg.inv(information)
    scores = regressors * (y - mean)[:, None]
    labels = [np.unique(cluster[used], return_inverse=True)[1] for cluster in clusters]
    variance = _clustered(scores, labels[0])
    if len(labels) == 2:
        both = labels[0].astype("int64") * (labels[1].max() + 1) + labels[1]
        variance = variance + _clustered(scores, labels[1]) - _clustered(
            scores, np.unique(both, return_inverse=True)[1])
    variance = np.diag(bread @ variance @ bread)
    return Effects(coefficients, np.sqrt(np.maximum(variance, 0)), len(y))


def _with_sales(y: np.ndarray, groups: Sequence[np.ndarray]) -> np.ndarray:
    """Mark rows whose groups all have sales. A group with none says nothing about effects."""
    used = np.ones(len(y), dtype=bool)
    codes = [np.unique(group, return_inverse=True)[1] for group in groups]
    while True:
        kept = used.copy()
        for code in codes:
            kept &= np.bincount(code, np.where(used, y, 0))[code] > 0
        if (kept == used).all():
            return used
        used = kept


def _remove_groups(values, weights, groups, trend) -> np.ndarray:
    """Subtract the weighted level of every group, repeating until nothing is left to remove."""
    values = values.copy()
    scale = np.sqrt(np.average(values**2, axis=0, weights=weights)) + 1e-12
    totals = [np.bincount(group, weights) for group in groups]
    if trend is not None:
        group = groups[0]
        time = trend - (np.bincount(group, weights * trend) / totals[0])[group]
        spread = np.bincount(group, weights * time**2)
        spread = np.where(spread > 1e-9, spread, np.inf)
    for _ in range(MAX_SWEEPS):
        largest = 0.0
        for number, (group, total) in enumerate(zip(groups, totals)):
            for column in range(values.shape[1]):
                weighted = weights * values[:, column]
                removed = (np.bincount(group, weighted) / total)[group]
                if trend is not None and number == 0:
                    removed = removed + (np.bincount(group, weighted * time) / spread)[group] * time
                values[:, column] -= removed
                largest = max(largest, float(np.abs(removed).max()) / scale[column])
        if largest < 1e-7 or (len(groups) == 1):
            return values
    raise DatasetError("The group effects did not converge")


def _clustered(scores: np.ndarray, cluster: np.ndarray) -> np.ndarray:
    count = cluster.max() + 1
    if count < 2:
        raise DatasetError("Standard errors need at least two clusters")
    sums = np.column_stack([np.bincount(cluster, column) for column in scores.T])
    return sums.T @ sums * count / (count - 1)
