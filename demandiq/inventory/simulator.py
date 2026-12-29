"""The policy simulation for a small selection of products and changed assumptions.

It runs the same functions as `python -m demandiq scenarios`. With every product and the saved
assumptions it gives the same figures.
"""

import numpy as np
import pandas as pd

from demandiq.config import Assumptions
from demandiq.inventory.planning import (
    FIXED, METRICS, MODEL_CASE, PROPOSED, SEED, Case, Stage, run_fixed, run_proposed,
)
from demandiq.inventory.policy import Demand
from demandiq.inventory.simulation import measure, sample_demand


def simulate_selection(
    products: pd.DataFrame, totals: pd.DataFrame, past: pd.DataFrame, assumptions: Assumptions,
    runs: int, days: int, demand_factor: float = 1.0,
) -> pd.DataFrame:
    """Return one row per policy with means over the runs, and ranges that hold 90% of them.

    `products` is indexed by product_id, with category, volume, price, daily_std, on_hand, on_order,
    source and recent_daily (mean daily sales of the last 28 days). `totals` has the forecast totals of
    the same products and `past` those of earlier periods. Neither policy foresees the changed demand.
    """
    demand = Demand(totals, past)
    products = products.loc[demand.products]
    stage = Stage(
        demand, products[["category", "volume", "price", "daily_std"]],
        products[["on_hand", "on_order", "source"]], products["recent_daily"].to_numpy("float64"))
    case = Case(
        MODEL_CASE, sample_demand(totals, past, runs, days, SEED, demand_factor),
        products["on_hand"].to_numpy("float64"), products["on_order"].to_numpy("float64"),
        demand.products, products["price"].to_numpy("float64"), (stage,), demand.horizon)
    rows = []
    for policy, outcome in (
        (PROPOSED, run_proposed(case, assumptions)),
        (FIXED, run_fixed(case, assumptions, assumptions.fixed_cover_weeks)),
    ):
        results = measure(outcome, case.price, assumptions)
        rows.append({"policy": policy, **results[list(METRICS)].mean(), **{
            f"{metric}_{end}": results[metric].quantile(level)
            for metric in ("fill_rate", "total_cost") for end, level in (("low", 0.05), ("high", 0.95))}})
    return pd.DataFrame(rows).replace({np.nan: None})
