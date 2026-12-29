"""Day-by-day simulation of stock, and the demand to run it on.

Order of events: deliveries arrive in the morning, customers buy, and in the evening of a review
day orders are placed. An order placed in the evening of day t can be sold from day t + lead time
+ 1. Day 0 is the evening before the first simulated day. Unmet demand is lost, not backordered.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from demandiq.config import Assumptions
from demandiq.errors import DataValidationError, ReconciliationError
from demandiq.forecasting.quantiles import error_size

DAYS_PER_YEAR = 365
# Called as decide(day, position); returns whole units to order, per run and product.
Policy = Callable[[int, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Outcome:
    """Totals per run and product over the scored days."""

    days: int
    demand: np.ndarray
    lost: np.ndarray
    empty_days: np.ndarray  # Days that ended without stock.
    stock_days: np.ndarray  # The sum of the stock at the end of each day.
    orders: np.ndarray
    units_ordered: np.ndarray
    log: list[dict[str, np.ndarray]]  # Every day, if it was asked for.


def simulate(
    demand: np.ndarray, on_hand: np.ndarray, on_order: np.ndarray, decide: Policy,
    lead_time: int, review_period: int, skip: int = 0, keep_log: bool = False,
) -> Outcome:
    """Run one policy on demand of shape (runs, products, days).

    Stock on order at the start is assumed to arrive after one full lead time. The first `skip`
    days are simulated but not scored. A review period of 0 means a review every day.
    """
    runs, products, days = demand.shape
    shape = (runs, products)
    on_hand, on_order = np.asarray(on_hand, dtype="float64"), np.asarray(on_order, dtype="float64")
    if (demand < 0).any() or np.any(on_hand < 0) or np.any(on_order < 0):
        raise DataValidationError("Demand and stock must not be negative")
    if not 0 <= skip < days:
        raise DataValidationError(f"Cannot skip {skip} of {days} days")
    stock = np.broadcast_to(on_hand, shape).copy()
    start = stock.copy()
    arriving = np.zeros((lead_time + 1, *shape))  # By evening of ordering, reused in turn.
    arriving[0] = on_order
    outstanding = arriving[0].copy()
    ordered, received, sold = outstanding.copy(), np.zeros(shape), np.zeros(shape)
    totals = {name: np.zeros(shape) for name in (
        "demand", "lost", "empty_days", "stock_days", "orders", "units_ordered")}
    log = []
    for day in range(days + 1):
        arrived, wanted, bought = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        slot = day % (lead_time + 1)
        if day:
            arrived = arriving[slot].copy()
            arriving[slot] = 0
            stock += arrived
            outstanding -= arrived
            wanted = demand[:, :, day - 1].astype("float64")
            bought = np.minimum(stock, wanted)
            stock -= bought
            received += arrived
            sold += bought
        units = np.zeros(shape)
        # An order in the last evening could no longer be sold.
        if day < days and day % max(review_period, 1) == 0:
            units = np.broadcast_to(decide(day, stock + outstanding), shape)
            if (units < 0).any() or (units != np.floor(units)).any():
                raise ReconciliationError("A policy ordered negative or fractional units")
            arriving[slot] += units
            outstanding += units
            ordered += units
        if day > skip:
            totals["demand"] += wanted
            totals["lost"] += wanted - bought
            totals["empty_days"] += stock == 0
            totals["stock_days"] += stock
        if day >= skip:
            totals["orders"] += units > 0
            totals["units_ordered"] += units
        if keep_log:
            log.append({"arrived": arrived, "demand": wanted, "sold": bought, "stock": stock.copy(),
                        "ordered": np.array(units), "outstanding": outstanding.copy()})
    if (stock < 0).any() or not (
            np.array_equal(start + received - sold, stock)
            and np.array_equal(ordered - received, arriving.sum(axis=0))):
        raise ReconciliationError("Units do not balance in the simulation")
    return Outcome(days - skip, log=log, **totals)


def measure(
    outcome: Outcome, price: np.ndarray, assumptions: Assumptions, products: np.ndarray | None = None
) -> pd.DataFrame:
    """One row per run with service, stock and the assumed costs of all or some products."""
    rows = slice(None) if products is None else products
    price = np.nan_to_num(np.asarray(price, dtype="float64"))[rows]
    cost = price * assumptions.unit_cost_share

    def total(values, weight=1.0):
        return (values[:, rows] * weight).sum(axis=1)

    demand, count = total(outcome.demand), len(price)
    table = pd.DataFrame({
        "demand_units": demand, "lost_units": total(outcome.lost),
        "fill_rate": 1 - total(outcome.lost) / np.where(demand > 0, demand, np.nan),
        "stockout_days": total(outcome.empty_days) / (count * outcome.days),
        "average_stock": total(outcome.stock_days) / outcome.days,
        "average_stock_value": total(outcome.stock_days, cost) / outcome.days,
        "orders": total(outcome.orders),
        "holding_cost": total(
            outcome.stock_days, cost * assumptions.holding_rate / DAYS_PER_YEAR),
        "ordering_cost": total(outcome.orders) * assumptions.ordering_cost,
        "lost_margin": total(outcome.lost, price - cost)})
    table["total_cost"] = table[["holding_cost", "ordering_cost", "lost_margin"]].sum(axis=1)
    return table


def sample_demand(
    totals: pd.DataFrame, past: pd.DataFrame, runs: int, days: int, seed: int, factor: float = 1.0
) -> np.ndarray:
    """Make whole daily demand from the forecast and past forecast errors: (runs, products, days).

    Each run takes, for each forecast period, one past period for the whole store, so that busy
    and quiet weeks hit all products together. Every product gets the complete course of errors of
    a product of the same category and volume in that period, so a forecast that is wrong stays
    wrong for as long as it did in reality. Errors are those of running totals, scaled as for the
    quantiles. Beyond the forecast horizon, the forecast is repeated with newly drawn errors.
    """
    random = np.random.default_rng(seed)
    forecast = totals.pivot(index="product_id", columns="days", values="forecast")
    horizon = forecast.shape[1]
    kinds = totals.drop_duplicates("product_id").set_index("product_id").loc[forecast.index]
    kinds = (kinds["category"] + "/" + kinds["volume"]).to_numpy(str)
    groups = {kind: np.flatnonzero(kinds == kind) for kind in np.unique(kinds)}
    forecast = forecast.to_numpy("float64")
    size = np.column_stack([error_size(forecast[:, day], day + 1) for day in range(horizon)])

    # Kinds are joined per product, not per row, which would take much more memory.
    past = past[["window", "product_id", "category", "volume", "days"]].assign(
        error=(past["units_sold"] - past["forecast"]) / error_size(past["forecast"], past["days"]))
    periods = []
    for _, rows in past.groupby("window"):
        errors = rows.pivot(index="product_id", columns="days", values="error")
        named = rows.drop_duplicates("product_id").set_index("product_id").loc[errors.index]
        kind = (named["category"] + "/" + named["volume"]).to_numpy(str)
        order = np.argsort(kind, kind="stable")
        errors, kind = errors.iloc[order], kind[order]
        donors = {name: np.flatnonzero(kind == name) for name in groups}
        everyone = np.arange(len(errors))
        periods.append((errors.to_numpy("float64"), {
            name: found if len(found) else everyone for name, found in donors.items()}))

    demand = np.zeros((runs, len(forecast), days), dtype="int32")
    for run in range(runs):
        for first in range(0, days, horizon):
            errors, donors = periods[random.integers(len(periods))]
            taken = np.empty(len(forecast), dtype=int)
            for name, positions in groups.items():
                taken[positions] = random.choice(donors[name], len(positions))
            running = np.maximum.accumulate(
                np.maximum(forecast + size * errors[taken], 0), axis=1) * factor
            # A random start within the first unit keeps the mean when rounding to whole units.
            whole = np.floor(running + random.random((len(forecast), 1)))
            last = min(first + horizon, days)
            demand[run, :, first:last] = np.diff(whole, axis=1, prepend=0)[:, :last - first]
    return demand


def match_level(average_stock: Callable[[float], float], target: float, high: float) -> float:
    """Find the setting whose average stock equals `target`, by halving the range from 0."""
    low = 0.0
    while average_stock(high) < target and high < 1e4:
        low, high = high, high * 2
    for _ in range(30):
        middle = (low + high) / 2
        stock = average_stock(middle)
        if abs(stock - target) <= 0.002 * target:
            return middle
        low, high = (middle, high) if stock < target else (low, middle)
    return (low + high) / 2
