"""Quantile forecasts for daily sales and for total demand over several days.

Both methods below only receive data from before the forecast origin; the caller selects it.

`from_errors` adds past out-of-sample forecast errors to a new forecast. Errors grow with the
sales level, so they are divided by the square root of the forecast before they are pooled over
similar products, and multiplied by it again for the new forecast. `from_history` is the simple
baseline: the quantiles of each product's own recent sales.
"""

import numpy as np
import pandas as pd

from demandiq.errors import DataValidationError
from demandiq.forecasting.run import KEY, Series

LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
NAMES = [f"q{round(level * 100):02d}" for level in LEVELS]
INTERVALS = {50: ("q25", "q75"), 80: ("q10", "q90"), 90: ("q05", "q95")}

# Forecasts below one unit in ten days use the error size of that level, so that dividing by a
# forecast near zero cannot produce huge scaled errors.
MIN_DAILY_LEVEL = 0.1
# The 0.99 quantile of 200 errors still has two errors above it.
MIN_ERRORS = 200
RECENT_DAYS = 56

# The groups to pool errors over, from most to least specific. Errors of totals over different
# numbers of days are never mixed.
DAILY_POOLS = (["category", "volume", "week"], ["volume", "week"], ["volume"], [])
TOTAL_POOLS = (["category", "volume", "days"], ["volume", "days"], ["days"])


def error_size(forecast: pd.Series, days: pd.Series | int = 1) -> pd.Series:
    """The typical error grows with the square root of sales, as it does for random counts."""
    return np.sqrt(np.maximum(forecast, MIN_DAILY_LEVEL * days))


def from_errors(
    target: pd.DataFrame, past: pd.DataFrame, pools: tuple[list[str], ...],
    min_errors: int = MIN_ERRORS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Return quantiles for the rows of `target`, the error groups used and the corrections.

    `target` and `past` have a forecast, the number of `days` it covers and the grouping columns;
    `past` also has the actual units_sold. A group with fewer than `min_errors` past errors uses
    the next, wider one. The last one is used whatever its size.
    """
    scaled = (past["units_sold"] - past["forecast"]) / error_size(past["forecast"], past["days"])
    values = np.empty((len(target), len(LEVELS)))
    groups = []
    for key, positions in target.reset_index(drop=True).groupby(pools[0]).indices.items():
        wanted = dict(zip(pools[0], key))
        for pool in pools:
            chosen = np.ones(len(past), dtype=bool)
            for column in pool:
                chosen &= (past[column] == wanted[column]).to_numpy()
            if chosen.sum() >= min_errors:
                break
        if not chosen.any():
            raise DataValidationError(f"No past forecast errors for {wanted}")
        quantiles = np.quantile(scaled[chosen], LEVELS)
        rows = target.iloc[positions]
        size = error_size(rows["forecast"], rows["days"]).to_numpy()
        values[positions] = rows["forecast"].to_numpy()[:, None] + size[:, None] * quantiles
        groups.append({**wanted, "pooled_by": " and ".join(pool) or "all errors",
                       "errors": int(chosen.sum()), **dict(zip(NAMES, quantiles))})
    fixed, corrections = correct(values)
    return pd.DataFrame(fixed, columns=NAMES, index=target.index), pd.DataFrame(groups), corrections


def correct(values: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Raise negative quantiles to zero and any quantile below a lower one up to it."""
    fixed = np.maximum(values, 0)
    ordered = np.maximum.accumulate(fixed, axis=1)
    return ordered, {
        "rows": len(values), "rows_raised_to_zero": int((values < 0).any(axis=1).sum()),
        "rows_with_crossing": int((ordered != fixed).any(axis=1).sum()),
    }


def from_history(series: list[Series], days: int = 1, recent: int = RECENT_DAYS) -> pd.DataFrame:
    """Quantiles of each product's sales totals over `days` days that end in the recent days.

    A history too short for one complete total is scaled up to `days` days.
    """
    rows = []
    for item in series:
        if len(item.history) >= days:
            running = np.concatenate([[0], np.cumsum(item.history)])
            totals = (running[days:] - running[:-days])[-recent:]
        else:
            totals = np.array([item.history.mean() * days])
        rows.append((item.store_id, item.product_id, *np.quantile(totals, LEVELS)))
    return pd.DataFrame(rows, columns=[*KEY, *NAMES])
