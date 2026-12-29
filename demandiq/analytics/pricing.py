"""Price changes, price elasticity and price what-if calculations from M5 weekly sales.

M5 prices are set per week, from Saturday to Friday, so sales are added up over the same weeks. An
elasticity of -2 means that a price 1% higher goes with sales about 2% lower. These are
associations: prices were not changed at random.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from demandiq.analytics.effects import Z_95, fit_effects
from demandiq.errors import DatasetError

TEST_DAYS = 28  # The final test period, which is never used here.
SATURDAY = pd.Timestamp("2000-01-01")
EVENT_TYPES = ("Cultural", "National", "Religious", "Sporting")
MIN_CHANGE = 0.005  # Smaller relative changes are rounding.
# A price this many times above or below the product's median is treated as an error in the data.
UNUSUAL_PRICE = 3

# Needed before a product gets an estimate. Fixed before looking at any estimate.
MIN_PRICE_CHANGES = 4
MIN_PRICE_RANGE = 1.10
MIN_WEEKS = 104
MIN_SALES_WEEKS = 52
# Needed to call an estimate reliable.
EXTREME = 5.0
MAX_MARGIN = 1.5
MIN_TREND_WEEKS = 10
NEAR_SHIFT = 26
BASE_WEEKS = 13

STATUSES = {
    "not enough data": f"fewer than {MIN_PRICE_CHANGES} price changes, a price range under "
                       f"{MIN_PRICE_RANGE - 1:.0%}, fewer than {MIN_WEEKS} weeks on sale or fewer "
                       f"than {MIN_SALES_WEEKS} weeks with sales",
    "extreme": f"the estimate is beyond {EXTREME:.0f} in either direction",
    "wrong sign": "higher prices go with higher sales",
    "not precise": f"the 95% interval includes zero or is wider than {MAX_MARGIN} either side",
    "not stable": "the two halves of the period differ by more than chance explains",
    "not checked": "prices varied too little in one half of the period to compare the halves",
    "reliable": "none of the above",
}


def weekly_sales(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return complete weeks on sale per product, and the events and SNAP days of each week.

    The final test period is removed first. Weeks before a product's first price or without a
    price are left out, because the product was not on sale.
    """
    end = sales["date"].max() - pd.Timedelta(days=TEST_DAYS)
    sales = sales[sales["date"] <= end]
    week = (sales["date"] - SATURDAY).dt.days // 7
    sales = sales.assign(week=week)
    days = sales.drop_duplicates("date")
    calendar = pd.DataFrame({
        "days": days.groupby("week").size(),
        "snap_days": days["snap"].astype(int).groupby(days["week"]).sum(),
        **{f"{name.lower()}_events": (
            (days["event_type_1"] == name).astype(int) + (days["event_type_2"] == name).astype(int)
        ).groupby(days["week"]).sum() for name in EVENT_TYPES},
    })
    calendar = calendar[calendar.pop("days") == 7]
    listed = sales[sales["is_listed"].astype(bool) & sales["price"].notna()]
    weekly = listed.groupby(["product_id", "week"], observed=True).agg(
        department=("department", "first"), units=("units_sold", "sum"), price=("price", "mean"),
        days=("units_sold", "size")).reset_index()
    weekly = weekly[(weekly.pop("days") == 7) & weekly["week"].isin(calendar.index)]
    if weekly.empty:
        raise DatasetError("There are no complete weeks on sale before the final test period")
    weekly = weekly.astype({"product_id": str, "department": str}).reset_index(drop=True)
    ratio = weekly["price"] / weekly.groupby("product_id")["price"].transform("median")
    weekly["is_unusual_price"] = (ratio > UNUSUAL_PRICE) | (ratio < 1 / UNUSUAL_PRICE)
    return weekly, calendar


def price_history(weekly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a summary of each product's prices, and every price change with its size.

    Unusual prices are left out, so an error in the data does not count as two changes.
    """
    usual = weekly[~weekly["is_unusual_price"]]
    products = usual.groupby("product_id")
    change = usual["price"] / products["price"].shift(1) - 1
    changed = change.abs() > MIN_CHANGE
    changes = usual.loc[changed, ["product_id", "department", "week", "price"]].assign(
        change=change[changed])
    changes["week"] = SATURDAY + pd.to_timedelta(changes["week"] * 7, unit="D")
    recent = usual[usual["week"] > usual["week"].max() - BASE_WEEKS]
    table = products.agg(
        department=("department", "first"), weeks=("week", "size"),
        weeks_with_sales=("units", lambda units: int((units > 0).sum())),
        lowest_price=("price", "min"), highest_price=("price", "max"),
        current_price=("price", "last"))
    sizes = changes.groupby("product_id")["change"]
    table["price_changes"] = sizes.size().reindex(table.index, fill_value=0)
    table["median_change"] = sizes.agg(lambda values: values.abs().median()).reindex(table.index)
    table["largest_cut"] = sizes.min().clip(upper=0).reindex(table.index).fillna(0.0)
    table["largest_rise"] = sizes.max().clip(lower=0).reindex(table.index).fillna(0.0)
    table["recent_weekly_units"] = recent.groupby("product_id")["units"].mean().reindex(table.index)
    return table.reset_index(), changes.reset_index(drop=True)


def department_elasticities(weekly: pd.DataFrame) -> pd.DataFrame:
    """Estimate one elasticity per department for the whole period and for each half.

    Every product has its own level and trend, and every week its own level for the department.
    The weeks absorb season, events and SNAP, which are the same for all products of a store.
    """
    usual = weekly[~weekly["is_unusual_price"]]
    middle = _middle(weekly)
    jobs = []
    for department, rows in usual.groupby("department"):
        for suffix, part, trend in (
            ("", rows, True), ("_first_half", rows[rows["week"] < middle], True),
            ("_second_half", rows[rows["week"] >= middle], True), ("_without_trends", rows, False),
        ):
            jobs.append((department, suffix, part, trend))
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda job: _department(job[2], job[3]), jobs))
    table = {}
    for (department, suffix, _, _), (estimate, error, products) in zip(jobs, results):
        row = table.setdefault(department, {"department": department})
        row[f"elasticity{suffix}"] = estimate
        row[f"low{suffix}"] = estimate - Z_95 * error
        row[f"high{suffix}"] = estimate + Z_95 * error
        if not suffix:
            row["products"] = products
    table = pd.DataFrame(table.values())
    table["is_stable"] = _agree(table, "_first_half", "_second_half")
    return table


def _department(rows: pd.DataFrame, trend: bool) -> tuple[float, float, int]:
    # A trend cannot be estimated for a product that sold in only a few weeks.
    enough = (rows["units"] > 0).groupby(rows["product_id"]).transform("sum") >= MIN_TREND_WEEKS
    rows = rows[enough]
    if rows.empty:
        return np.nan, np.nan, 0
    product, week = rows["product_id"].to_numpy(str), rows["week"].to_numpy()
    try:
        effects = fit_effects(
            rows["units"].to_numpy(), np.log(rows["price"].to_numpy()), [product, week], [product],
            (week - week.min()) / 52 if trend else None)
    except DatasetError:
        return np.nan, np.nan, rows["product_id"].nunique()
    return float(effects.coefficients[0]), float(effects.errors[0]), rows["product_id"].nunique()


def product_elasticities(
    weekly: pd.DataFrame, calendar: pd.DataFrame, history: pd.DataFrame
) -> pd.DataFrame:
    """Estimate an elasticity for every product with enough price variation, and grade it."""
    table = history.copy()
    enough = (
        (table["price_changes"] >= MIN_PRICE_CHANGES)
        & (table["highest_price"] / table["lowest_price"] >= MIN_PRICE_RANGE)
        & (table["weeks"] >= MIN_WEEKS) & (table["weeks_with_sales"] >= MIN_SALES_WEEKS))
    rows = dict(iter(weekly[
        ~weekly["is_unusual_price"] & weekly["product_id"].isin(table.loc[enough, "product_id"])
    ].groupby("product_id")))
    middle = _middle(weekly)

    def estimate(product):
        part = rows[product]
        whole = fit_product(part, calendar)
        halves = []
        for half in (part[part["week"] < middle], part[part["week"] >= middle]):
            varied = half["price"].nunique() > 1 and (
                half["price"].max() / half["price"].min() >= MIN_PRICE_RANGE)
            sold = (half["units"] > 0).sum() >= MIN_SALES_WEEKS / 2
            halves.append(fit_product(half, calendar) if varied and sold else (np.nan, np.nan))
        # The same prices moved by half the history have no real link to these sales.
        moved = part.assign(price=np.roll(part["price"].to_numpy(), len(part) // 2))
        return product, whole, *halves, fit_product(moved, calendar)

    names = {}
    with ThreadPoolExecutor(4) as pool:
        for product, *fits in pool.map(estimate, rows):
            names[product] = [value for fit in fits for value in fit]
    columns = [f"{kind}{suffix}" for suffix in ("", "_first_half", "_second_half", "_moved")
               for kind in ("elasticity", "error")]
    found = pd.DataFrame.from_dict(names, orient="index", columns=columns, dtype="float64")
    table = table.join(found, on="product_id")
    for suffix in ("", "_first_half", "_second_half", "_moved"):
        error = table.pop(f"error{suffix}")
        table[f"low{suffix}"] = table[f"elasticity{suffix}"] - Z_95 * error
        table[f"high{suffix}"] = table[f"elasticity{suffix}"] + Z_95 * error
    placebo, low, high = (table.pop(f"{name}_moved") for name in ("elasticity", "low", "high"))
    table["placebo_excludes_zero"] = ((low > 0) | (high < 0)).astype("boolean").where(enough)
    table["placebo_passes"] = (
        (high < 0) & (placebo >= -EXTREME) & ((high - low) / 2 <= MAX_MARGIN)
    ).astype("boolean").where(enough)
    table["is_extreme"] = table["elasticity"].abs() > EXTREME
    table["is_wrong_sign"] = table["elasticity"] > 0
    stable = _agree(table, "_first_half", "_second_half")
    table["is_stable"] = stable
    margin = (table["high"] - table["low"]) / 2
    table["status"] = np.select([
        ~enough, table["is_extreme"], table["is_wrong_sign"],
        ~((table["high"] < 0) & (margin <= MAX_MARGIN)), ~stable.fillna(True).astype(bool),
        stable.isna(),
    ], list(STATUSES)[:-1], "reliable")
    return table


def fit_product(rows: pd.DataFrame, calendar: pd.DataFrame) -> tuple[float, float]:
    """Return one product's elasticity and standard error from its weekly sales.

    A Poisson regression controls for a trend, a yearly pattern, events and SNAP days. Prices stay
    the same for months and sales drift, so usual standard errors are far too small. The error is
    therefore measured: the prices are moved in time against the unexplained sales, and the
    typical coefficient that arises by accident is the error.
    """
    # Imported here because the API uses the what-if below, and statsmodels takes a lot of memory.
    import statsmodels.api as sm

    time = rows["week"].to_numpy() / 52
    angles = 2 * np.pi * np.outer(time, [1, 2])
    controls = np.column_stack([
        time - time.mean(), np.sin(angles), np.cos(angles),
        calendar.loc[rows["week"]].to_numpy("float64")])
    controls = controls[:, np.ptp(controls, axis=0) > 0]
    controls = np.column_stack([np.ones(len(rows)), controls])
    price = np.log(rows["price"].to_numpy())
    units = rows["units"].to_numpy("float64")
    try:
        with np.errstate(all="ignore"):
            model = sm.GLM(
                units, np.column_stack([price - price.mean(), controls]),
                family=sm.families.Poisson()).fit(maxiter=50)
    except (ValueError, np.linalg.LinAlgError, sm.tools.sm_exceptions.PerfectSeparationError):
        return np.nan, np.nan
    if not model.converged:
        return np.nan, np.nan
    mean = np.clip(model.mu, 1e-9, None)
    count = len(rows)
    near = min(NEAR_SHIFT, count // 4)
    shifts = np.arange(near, count - near + 1)
    moved = price[(np.arange(count)[:, None] - shifts) % count]
    root = np.sqrt(mean)[:, None]
    basis = np.linalg.qr(controls * root)[0]
    moved = moved * root
    moved = moved - basis @ (basis.T @ moved)
    accidental = moved.T @ ((units - mean) / root[:, 0]) / (moved**2).sum(axis=0)
    return float(model.params[0]), float(max(np.sqrt(np.mean(accidental**2)), model.bse[0]))


def _middle(weekly: pd.DataFrame) -> int:
    return int(weekly["week"].min() + weekly["week"].max() + 1) // 2


def _agree(table: pd.DataFrame, first: str, second: str) -> pd.Series:
    """Say whether two estimates differ by no more than chance explains; missing if unknown."""
    def error(suffix):
        return (table[f"high{suffix}"] - table[f"low{suffix}"]) / (2 * Z_95)

    difference = (table[f"elasticity{first}"] - table[f"elasticity{second}"]).abs()
    agree = difference <= Z_95 * np.sqrt(error(first) ** 2 + error(second) ** 2)
    return agree.astype("boolean").where(difference.notna())


@dataclass(frozen=True)
class PriceEffect:
    """Expected relative differences at a new price, with a 95% range from the elasticity."""

    product_id: str
    current_price: float
    new_price: float
    price_change: float
    units: tuple[float, float, float]  # Estimate, low and high.
    revenue: tuple[float, float, float]
    recent_weekly_units: float


def price_what_if(products: pd.DataFrame, product_id: str, new_price: float) -> PriceEffect:
    """Return the sales associated with another price, for a reliable product and a seen price.

    `products` is the result of product_elasticities. The new price must lie between the lowest and
    highest price seen, and the change must be no larger than the largest one seen.
    """
    row = products[products["product_id"] == product_id]
    if row.empty:
        raise DatasetError(f"Product {product_id!r} is not in the elasticity results")
    row = row.iloc[0]
    if row["status"] != "reliable":
        raise DatasetError(
            f"{product_id} has no reliable elasticity ({row['status']}: "
            f"{STATUSES[row['status']]}), so the effect of a price cannot be estimated")
    if not np.isfinite(new_price) or new_price <= 0:
        raise DatasetError(f"The new price must be a number above zero; got {new_price}")
    current = float(row["current_price"])
    low, high = float(row["lowest_price"]), float(row["highest_price"])
    allowed_low = max(low, current * (1 + row["largest_cut"]))
    allowed_high = min(high, current * (1 + row["largest_rise"]))
    # Prices have two decimals, so a limit reached by rounding is still allowed.
    if not allowed_low - 0.005 <= new_price <= allowed_high + 0.005:
        raise DatasetError(
            f"{new_price:.2f} is outside what the data covers for {product_id}. Its price is "
            f"{current:.2f}, it ranged from {low:.2f} to {high:.2f}, and single changes from "
            f"{row['largest_cut']:+.0%} to {row['largest_rise']:+.0%} were seen. Use a price from "
            f"{allowed_low:.2f} to {allowed_high:.2f}")
    ratio = new_price / current
    units = [ratio ** row[name] - 1 for name in ("elasticity", "low", "high")]
    units = (units[0], min(units), max(units))
    return PriceEffect(
        product_id, current, float(new_price), ratio - 1, tuple(map(float, units)),
        tuple(float((1 + value) * ratio - 1) for value in units),
        float(row["recent_weekly_units"]))
