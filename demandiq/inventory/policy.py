"""Inventory formulas: reorder point, safety stock, order quantity, stockout and overstock.

Demand is uncertain over a whole period, not day by day, so everything here uses the distribution
of total demand over that period. Adding up daily quantiles would assume that every day is
unusually busy at the same time and would give far too much stock.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

from demandiq.errors import DataValidationError
from demandiq.forecasting.quantiles import MIN_ERRORS, TOTAL_POOLS, error_size

DAYS_PER_YEAR = 365


class Demand:
    """The distribution of each product's total demand over the first 1, 2, 3 ... days.

    It is the forecast total plus the errors of past forecast totals over the same number of days,
    scaled and pooled over similar products exactly as in `quantiles.from_errors`. Keeping the errors
    themselves gives any service level, and the chance of selling more than a given stock.
    """

    def __init__(self, totals: pd.DataFrame, past: pd.DataFrame):
        """Both have product_id, category, volume, days and forecast; `past` also units_sold."""
        self.horizon = int(totals["days"].max())
        self.products = pd.Index(sorted(totals["product_id"].unique()), name="product_id")
        self._totals = {days: rows.set_index("product_id").loc[self.products]
                        for days, rows in totals.groupby("days")}
        self._past = {days: rows for days, rows in past.groupby("days")}
        self._errors = {}

    def expected(self, days: int) -> np.ndarray:
        """The forecast total: the mean, not the median."""
        self.check(days)
        if days == 0:
            return np.zeros(len(self.products))
        return self._totals[days]["forecast"].to_numpy("float64")

    def quantile(self, days: int, level: float) -> np.ndarray:
        """Units that total demand stays within, with probability `level`.

        Total demand cannot shrink when days are added, but its estimate can, by accident. It is
        therefore never below the value for fewer days.
        """
        self.check(days)
        values = np.zeros(len(self.products))
        for count in range(1, days + 1):
            values = np.maximum(values, self.single_quantile(count, level))
        return values

    def single_quantile(self, days: int, level: float) -> np.ndarray:
        """The quantile of one number of days, before comparing it with fewer days."""
        values = np.zeros(len(self.products))
        for rows, forecast, size, errors in self._groups(days):
            values[rows] = forecast + size * np.quantile(errors, level)
        return np.maximum(values, 0)

    def risk(self, days: int, stock: np.ndarray) -> np.ndarray:
        """The chance that total demand is more than `stock` at any time within `days` days."""
        self.check(days)
        stock = np.asarray(stock, dtype="float64")
        risk = np.zeros(len(self.products))
        for count in range(1, days + 1):
            for rows, forecast, size, errors in self._groups(count):
                needed = (stock[rows] - forecast) / size  # The scaled error that uses up the stock.
                above = len(errors) - np.searchsorted(errors, needed, side="right")
                risk[rows] = np.maximum(risk[rows], above / len(errors))
        # Without a stock level there is no risk to state.
        return np.where(np.isnan(stock), np.nan, risk)

    def shortage(self, days: int, stock: np.ndarray) -> np.ndarray:
        """Expected units of demand over `days` days that `stock` cannot meet.

        The last axis of `stock` is the product; it may have more axes before it.
        """
        self.check(days)
        stock = np.asarray(stock, dtype="float64")
        missing = np.zeros(stock.shape)
        if days == 0:
            return missing
        for rows, forecast, size, errors in self._groups(days):
            needed = (stock[..., rows] - forecast) / size
            first = np.searchsorted(errors, needed, side="right")
            above = np.append(np.cumsum(errors[::-1])[::-1], 0.0)[first]
            missing[..., rows] = size * (above - needed * (len(errors) - first)) / len(errors)
        return np.where(np.isnan(stock), np.nan, np.maximum(missing, 0))

    def check(self, days: int) -> None:
        if not 0 <= days <= self.horizon:
            raise DataValidationError(
                f"Lead time and review period cover {days} days, but demand is forecast for "
                f"{self.horizon}. Together they must be from 1 to {self.horizon} days")

    def _groups(self, days: int) -> list[tuple]:
        """Rows, forecasts, error sizes and sorted scaled errors of each group of products."""
        if days in self._errors:
            return self._errors[days]
        rows, past = self._totals[days].reset_index(), self._past[days]
        scaled = ((past["units_sold"] - past["forecast"])
                  / error_size(past["forecast"], past["days"])).to_numpy()
        size = error_size(rows["forecast"], days).to_numpy()
        groups = []
        for key, positions in rows.groupby(TOTAL_POOLS[0]).indices.items():
            wanted = dict(zip(TOTAL_POOLS[0], key))
            for pool in TOTAL_POOLS:
                chosen = np.ones(len(past), dtype=bool)
                for column in pool:
                    chosen &= (past[column] == wanted[column]).to_numpy()
                if chosen.sum() >= MIN_ERRORS:
                    break
            groups.append((
                positions, rows["forecast"].to_numpy("float64")[positions], size[positions],
                np.sort(scaled[chosen])))
        self._errors[days] = groups
        return groups


def safety_stock(reorder_point: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Stock held against demand above the expected one, never below zero."""
    return np.maximum(np.asarray(reorder_point) - np.asarray(expected), 0)


def normal_safety_stock(daily_std: np.ndarray, days: int, level: float) -> np.ndarray:
    """The standard formula z * s * sqrt(days).

    It assumes that daily demand is normal, independent between days and as variable as before,
    and that lead time never varies.
    """
    return NormalDist().inv_cdf(level) * np.asarray(daily_std, dtype="float64") * np.sqrt(days)


def whole_units(values: np.ndarray) -> np.ndarray:
    """Round up to whole units, ignoring floating-point noise."""
    return np.ceil(np.round(np.asarray(values, dtype="float64"), 6))


def order_quantity(
    daily_demand: np.ndarray, unit_cost: np.ndarray, ordering_cost: float, holding_rate: float
) -> np.ndarray:
    """Economic order quantity in units, sqrt(2 D S / H).

    D is demand in units per year, S the cost of one order and H the cost of holding one unit for a
    year: the holding rate times the unit cost. No demand gives 0. Without a positive cost, the
    quantity is unknown.
    """
    daily, cost = np.asarray(daily_demand, dtype="float64"), np.asarray(unit_cost, dtype="float64")
    known = np.where(cost > 0, cost, np.nan)
    quantity = np.sqrt(2 * daily * DAYS_PER_YEAR * ordering_cost / (holding_rate * known))
    return np.where(daily <= 0, 0.0, quantity)


def days_of_cover(stock: np.ndarray, daily_demand: np.ndarray) -> np.ndarray:
    """Days until the stock is used up at the mean forecast. Unknown without demand."""
    daily = np.asarray(daily_demand, dtype="float64")
    return np.asarray(stock, dtype="float64") / np.where(daily > 0, daily, np.nan)
