"""Order quantities within pack, minimum and cover rules, order budgets and the newsvendor."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from demandiq.config import Assumptions
from demandiq.inventory.policy import Demand, whole_units

FOOD = "FOODS"
RULES = ("none", "EOQ", "reorder point gap", "cover limit", "minimum order", "pack size")
NONE, EOQ, GAP, COVER, MINIMUM, PACK = range(len(RULES))


@dataclass(frozen=True)
class Limits:
    """What the order rules need to know about every product, in one order of products."""

    reorder_point: np.ndarray  # Whole units.
    order_quantity: np.ndarray  # The EOQ; NaN when it is unknown.
    most_units: np.ndarray  # The highest position that an order may reach.
    pack: int
    smallest: int  # The smallest order: the minimum order in whole packs.


def make_limits(products: pd.DataFrame, assumptions: Assumptions) -> Limits:
    """Take the limits from a table made by `pipeline.calculate`."""
    days = np.where(products["category"] == FOOD, assumptions.cover_limit_days_food,
                    assumptions.cover_limit_days)
    pack = assumptions.pack_size
    return Limits(
        products["reorder_point_units"].to_numpy("float64"),
        products["order_quantity"].to_numpy("float64"),
        np.floor(np.round(products["daily_demand"].to_numpy("float64") * days, 6)),
        pack, -(-assumptions.minimum_order // pack) * pack)


def order_units(position: np.ndarray, limits: Limits) -> dict[str, np.ndarray]:
    """Return the units to order for a stock position, and how they were decided.

    An order is due when the position is at or below the reorder point. It has the EOQ, or the gap
    to the reorder point if that is larger, but may not raise the position above the cover limit.
    It is then made a whole number of packs: rounded up, or down where rounding up would exceed the
    limit. An order below the smallest one allowed becomes the smallest one, even above the limit.
    Two conflicts are marked: `above_limit`, and `below_point` when the reorder point stays out of
    reach. Nothing is ordered when the position is at the limit already.
    """
    position = np.asarray(position, dtype="float64")
    gap = np.maximum(limits.reorder_point - position, 0)
    room = limits.most_units - position
    due = (position <= limits.reorder_point) & (limits.most_units > 0)
    quantity = np.nan_to_num(limits.order_quantity)
    wanted = np.maximum(np.maximum(quantity, gap), 1)
    rule = np.where(quantity >= np.maximum(gap, 1), EOQ, GAP)
    capped = wanted > room
    rule = np.where(capped, COVER, rule)
    wanted = np.minimum(wanted, room)

    units = np.ceil(np.round(wanted / limits.pack, 9)) * limits.pack
    units = np.where(units > room, np.floor(room / limits.pack) * limits.pack, units)
    small = units < limits.smallest
    rule = np.where(small, MINIMUM if limits.smallest > limits.pack else PACK, rule)
    units = np.where(small, limits.smallest, units)
    blocked = room <= 0
    units = np.where(due & ~blocked, units, 0)
    return {
        "units": units, "rule": np.where(due, np.where(blocked, COVER, rule), NONE),
        "above_limit": due & ~blocked & (units > room),
        "below_point": due & (position + units < limits.reorder_point)}


def fixed_cover_units(position: np.ndarray, target: np.ndarray, limits: Limits) -> np.ndarray:
    """The simple policy: at every review, fill up to a fixed number of weeks of recent sales."""
    gap = target - np.asarray(position, dtype="float64")
    units = np.ceil(np.round(gap / limits.pack, 9)) * limits.pack
    return np.where(gap > 0, np.maximum(units, limits.smallest), 0)


def order_benefit(
    demand: Demand, assumptions: Assumptions, position: np.ndarray, units: np.ndarray
) -> np.ndarray:
    """Units of expected lost sales that an order avoids until the next order can arrive.

    Sales lost before this order arrives cannot be avoided by it.
    """
    days = assumptions.protection_days
    without = demand.shortage(days, position)
    remaining = np.maximum(demand.shortage(days, position + units),
                           demand.shortage(assumptions.lead_time_days, position))
    return np.maximum(without - remaining, 0)


def take_in_order(rate: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """Take orders by falling rate while they fit in each row's budget. Negative rates are out."""
    ranking = np.argsort(-rate, axis=1, kind="stable")
    chosen = np.zeros(cost.shape, dtype=bool)
    left = np.full(len(cost), float(budget))
    rows = np.arange(len(cost))
    for column in ranking.T:
        possible = rate[rows, column] >= 0
        if not possible.any():
            break
        fits = possible & (cost[rows, column] <= left + 1e-9)
        chosen[rows, column] = fits
        left -= np.where(fits, cost[rows, column], 0)
    return chosen


def choose_orders(benefit: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """Pick whole orders with the most benefit per unit of cost that fit in the budget.

    Works on one set of orders, or on one per row. An order that no longer fits is skipped, and
    cheaper ones after it may still fit. If a single order beats the whole selection, it is taken
    instead, so the result is never worth less than half of the best possible one.
    """
    benefit, cost = np.atleast_2d(benefit), np.atleast_2d(cost)
    possible = (cost > 0) & (cost <= budget) & (benefit > 0)
    rate = np.where(possible, benefit / np.where(cost > 0, cost, 1), -1.0)
    chosen = take_in_order(rate, cost, budget)
    rows = np.arange(len(cost))
    single = np.where(possible, benefit, 0)
    best = single.argmax(axis=1)
    better = single[rows, best] > np.where(chosen, benefit, 0).sum(axis=1)
    chosen[better] = False
    chosen[rows[better], best[better]] = True
    return chosen


def highest_benefit(benefit: np.ndarray, cost: np.ndarray, budget: float) -> float:
    """An upper limit for any selection: the last order that fits may be taken in part."""
    possible = (cost > 0) & (cost <= budget) & (benefit > 0)
    benefit, cost = benefit[possible], cost[possible]
    ranking = np.argsort(-benefit / cost, kind="stable")
    spent = np.cumsum(cost[ranking])
    share = np.clip((budget - (spent - cost[ranking])) / cost[ranking], 0, 1)
    return float((benefit[ranking] * share).sum())


def exact_orders(benefit: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    """The best selection, by trying every one. Only for small examples."""
    if len(cost) > 16:
        raise ValueError("Trying every selection is limited to 16 orders")
    choices = np.array(list(product([False, True], repeat=len(cost))))
    values = np.where(choices @ cost <= budget + 1e-9, choices @ benefit, -1.0)
    return choices[values.argmax()]


def newsvendor(products: pd.DataFrame, demand: Demand, assumptions: Assumptions) -> pd.DataFrame:
    """The best stock for one selling period without a second order, starting from nothing.

    One unit too few loses the margin, price minus cost. One too many loses cost minus salvage value.
    The best quantity covers demand with probability margin / (margin + loss).
    """
    days = assumptions.selling_period_days
    price = products["price"].where(products["price"] > 0).to_numpy("float64")
    cost = price * assumptions.unit_cost_share
    under, over = price - cost, cost * (1 - assumptions.salvage_share)
    # The same for every product, because all costs are assumed to be shares of price.
    ratio = (1 - assumptions.unit_cost_share) / (
        1 - assumptions.unit_cost_share * assumptions.salvage_share)
    units = whole_units(demand.quantile(days, ratio)) if ratio > 0 else np.zeros(len(products))
    units = np.where(np.isnan(price), np.nan, units)
    unmet = demand.shortage(days, units)
    sold = demand.shortage(days, np.zeros(len(products))) - unmet
    return pd.DataFrame({
        "product_id": products["product_id"].to_numpy(), "selling_period_days": days,
        "forecast": demand.expected(days), "assumed_cost_of_one_too_few": under,
        "assumed_cost_of_one_too_many": over, "critical_ratio": ratio, "units": units,
        "expected_unsold_units": np.maximum(units - sold, 0), "expected_unmet_units": unmet})
