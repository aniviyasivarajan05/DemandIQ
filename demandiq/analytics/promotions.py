"""Association of promotions with Favorita unit sales and with Rossmann revenue."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from demandiq.analytics.effects import Z_95, fit_effects
from demandiq.errors import DatasetError

MIN_PROMOTED_DAYS = 1_000


def family_rows(sales: pd.DataFrame) -> pd.DataFrame:
    """Return the store-days on which a family could have been sold.

    Left out are dates before the first recorded promotion, days on which the whole store sold
    nothing, and days before a store's first sale of the family.
    """
    promoted = sales.loc[sales["promoted_items"] > 0, "date"]
    if promoted.empty:
        raise DatasetError("The data has no promoted items")
    sales = sales.sort_values(["store_id", "product_id", "date"], ignore_index=True)
    is_open = sales.groupby(["store_id", "date"])["units_sold"].transform("sum") > 0
    started = sales.groupby(["store_id", "product_id"])["units_sold"].cumsum() > 0
    return sales[is_open & started & (sales["date"] >= promoted.min())].reset_index(drop=True)


def family_effects(rows: pd.DataFrame) -> pd.DataFrame:
    """Relate each family's units to its number of promoted items.

    The coefficient belongs to log(1 + promoted items), because each further item adds less.
    `difference` compares the family's median number of items on promotion days with none. It
    controls for every store's weekday pattern, calendar months, holidays, events and make-up
    workdays. `difference_same_date` instead compares stores on the same date.
    """
    with ThreadPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(_family, rows.groupby("product_id")))
    return table.sort_values(
        ["difference", "family"], ascending=[False, True], na_position="last", ignore_index=True)


def _family(group: tuple[str, pd.DataFrame]) -> dict:
    family, rows = group
    items = rows["promoted_items"].to_numpy("float64")
    row = {
        "family": family, "store_days": len(rows), "promoted_store_days": int((items > 0).sum()),
        "typical_items": float(np.median(items[items > 0])) if (items > 0).any() else np.nan,
        "status": "not enough data"}
    columns = ["coefficient", "difference", "low", "high",
               "difference_same_date", "low_same_date", "high_same_date"]
    row |= dict.fromkeys(columns, np.nan)
    if row["promoted_store_days"] < MIN_PROMOTED_DAYS:
        return row
    logged = np.log1p(items)
    controls = np.column_stack([
        rows["is_holiday"].astype(bool), rows["event_name"].notna(),
        rows["is_makeup_workday"].astype(bool)]).astype("float64")
    controls = controls[:, np.ptp(controls, axis=0) > 0]
    store, week = rows["store_id"].to_numpy(str), _week(rows["date"])
    pattern = _store_weekday(rows)
    months = rows["date"].dt.year.to_numpy() * 12 + rows["date"].dt.month.to_numpy()
    step = np.log1p(row["typical_items"])
    for suffix, x, period in (
        ("", np.column_stack([logged, controls]), months),
        ("_same_date", logged, rows["date"].to_numpy()),
    ):
        try:
            effects = fit_effects(
                rows["units_sold"].to_numpy(), x, [pattern, period], [store, week])
        except DatasetError:
            continue
        estimate, error = effects.coefficients[0], effects.errors[0]
        if not suffix:
            row["coefficient"] = float(estimate)
            row["status"] = "estimated"
        for name, value in (
            ("difference", estimate), ("low", estimate - Z_95 * error),
            ("high", estimate + Z_95 * error)):
            row[f"{name}{suffix}"] = float(np.expm1(value * step))
    return row


def open_days(sales: pd.DataFrame) -> pd.DataFrame:
    """Return days with revenue, on weekdays with and without promotions in the same store."""
    rows = sales[sales["is_open"].astype(bool) & (sales["revenue"] > 0)].copy()
    rows["promotion"] = rows["promotion"].astype(bool)
    rows["weekday"] = rows["date"].dt.day_name()
    kinds = rows.groupby(["store_id", "weekday"])["promotion"].transform("nunique")
    rows = rows[kinds == 2].reset_index(drop=True)
    if rows.empty:
        raise DatasetError("No store has open days with and without a promotion on one weekday")
    return rows


def revenue_effects(rows: pd.DataFrame) -> pd.DataFrame:
    """Compare revenue on promotion days with other days, overall and by group.

    `plain_difference` compares averages of the same store and weekday. `difference` also
    controls for calendar months, state holidays and school holidays. Both are shares of revenue.
    """
    rows = rows.assign(year=rows["date"].dt.year.astype(str))
    jobs = [("All", "All open days", rows)]
    for column, label in (("weekday", "Weekday"), ("store_type", "Store type"),
                          ("assortment", "Assortment"), ("year", "Year")):
        order = rows[column].unique() if column == "weekday" else sorted(rows[column].unique())
        if column == "weekday":
            order = [day for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                                     "Saturday", "Sunday") if day in set(order)]
        jobs += [(label, value, rows[rows[column] == value]) for value in order]
    with ThreadPoolExecutor(4) as pool:
        return pd.DataFrame(pool.map(lambda job: _revenue(*job), jobs))


def _revenue(grouping: str, group: str, rows: pd.DataFrame) -> dict:
    cells = rows.groupby(["store_id", "weekday", "promotion"])["revenue"].agg(["mean", "size"])
    cells = cells.unstack("promotion").dropna()
    days = cells["size"][True] if len(cells) else pd.Series(dtype="float64")
    row = {
        "grouping": grouping, "group": group, "open_days": len(rows),
        "promotion_days": int(rows["promotion"].sum()),
        "revenue_without": np.nan, "revenue_with": np.nan, "plain_difference": np.nan,
        "difference": np.nan, "low": np.nan, "high": np.nan}
    if not len(cells):
        return row
    row["revenue_without"] = float(np.average(cells["mean"][False], weights=days))
    row["revenue_with"] = float(np.average(cells["mean"][True], weights=days))
    row["plain_difference"] = row["revenue_with"] / row["revenue_without"] - 1
    controls = np.column_stack([
        rows["state_holiday"] != "none", rows["school_holiday"].astype(bool)]).astype("float64")
    controls = controls[:, np.ptp(controls, axis=0) > 0]
    months = rows["date"].dt.year.to_numpy() * 12 + rows["date"].dt.month.to_numpy()
    try:
        effects = fit_effects(
            rows["revenue"].to_numpy(),
            np.column_stack([rows["promotion"].to_numpy("float64"), controls]),
            [_store_weekday(rows), months], [rows["store_id"].to_numpy(str), _week(rows["date"])])
    except DatasetError:
        return row
    estimate, error = effects.coefficients[0], effects.errors[0]
    row["difference"] = float(np.expm1(estimate))
    row["low"] = float(np.expm1(estimate - Z_95 * error))
    row["high"] = float(np.expm1(estimate + Z_95 * error))
    return row


def _store_weekday(rows: pd.DataFrame) -> np.ndarray:
    return pd.factorize(rows["store_id"].astype(str))[0] * 7 + rows["date"].dt.day_of_week.to_numpy()


def _week(dates: pd.Series) -> np.ndarray:
    return ((dates - pd.Timestamp("2000-01-03")).dt.days // 7).to_numpy()
