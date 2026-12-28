"""Summary tables describing demand in a processed store.

Every figure describes what was observed. Differences between groups of days are associations:
events, SNAP days and price changes coincide with other influences that are not controlled for.
"""

import numpy as np
import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PRICE_WINDOW = 28


def explore(sales: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return named summary tables. Rows before a product was listed are excluded."""
    names = ["store_id", "product_id", "category", "department"]
    listed = sales[sales["is_listed"]].astype({name: "category" for name in names})
    listed = listed.sort_values(["store_id", "product_id", "date"], ignore_index=True)
    listed["revenue"] = listed["units_sold"] * listed["price"]
    listed["no_sales"] = listed["units_sold"] == 0

    daily = _daily(listed)
    products = _performance(listed, ["product_id", "department"])
    return {
        "overview": _overview(listed, daily, len(sales)),
        "sales_distribution": _distribution(listed),
        "daily": daily,
        "monthly": _monthly(daily),
        "weekday": _weekday(daily),
        "month_of_year": _month_of_year(daily),
        "categories": _performance(listed, ["category"]),
        "departments": _performance(listed, ["department"]),
        "products": products,
        "events": _events(daily),
        "snap": _snap(listed),
        "price_bands": _price_bands(listed),
        "price_changes": _price_changes(listed),
    }


def relative_to_usual(units: pd.Series) -> pd.Series:
    """Daily units divided by the mean of the same weekday one and two weeks either side.

    This removes the weekly pattern and slow trends. `units` is indexed by consecutive dates;
    days without any sales (the store was probably closed) are not used as a reference.
    """
    usable = units.where(units > 0)
    around = pd.concat([usable.shift(days) for days in (-14, -7, 7, 14)], axis=1)
    return units / around.mean(axis=1).where(around.notna().sum(axis=1) >= 2)


def _daily(listed: pd.DataFrame) -> pd.DataFrame:
    days = listed.groupby("date")
    daily = days.agg(
        units=("units_sold", "sum"), revenue=("revenue", "sum"),
        listed_products=("product_id", "size"), snap=("snap", "first"),
        event_name_1=("event_name_1", "first"), event_name_2=("event_name_2", "first"),
    ).asfreq("D")
    daily["relative_sales"] = relative_to_usual(daily["units"])
    return daily.reset_index()


def _overview(listed: pd.DataFrame, daily: pd.DataFrame, all_rows: int) -> pd.DataFrame:
    units = listed["units_sold"]
    return pd.DataFrame({
        "first_date": [listed["date"].min()],
        "last_date": [listed["date"].max()],
        "products": [listed["product_id"].nunique()],
        "product_days_on_sale": [len(listed)],
        "product_days_before_listing": [all_rows - len(listed)],
        "units": [units.sum()],
        "revenue": [listed["revenue"].sum()],
        "mean_units_per_product_day": [units.mean()],
        "median_units_per_product_day": [units.median()],
        "p99_units_per_product_day": [units.quantile(0.99)],
        "max_units_per_product_day": [units.max()],
        "zero_sales_share": [listed["no_sales"].mean()],
        "days_without_any_sales": [int((daily["units"] == 0).sum())],
    })


def _distribution(listed: pd.DataFrame) -> pd.DataFrame:
    edges = [-np.inf, 0, 1, 2, 5, 10, 20, np.inf]
    labels = ["0", "Up to 1", "Over 1 to 2", "Over 2 to 5", "Over 5 to 10", "Over 10 to 20", "Over 20"]
    if (listed["units_sold"] % 1 == 0).all():
        labels = ["0", "1", "2", "3-5", "6-10", "11-20", "Over 20"]
    band = pd.cut(listed["units_sold"], edges, labels=labels)
    table = listed.groupby(band, observed=False)["units_sold"].agg(product_days="size", units="sum")
    table["share_of_product_days"] = table["product_days"] / len(listed)
    table["share_of_units"] = table["units"] / listed["units_sold"].sum()
    return table.rename_axis("units_per_day").reset_index()


def _monthly(daily: pd.DataFrame) -> pd.DataFrame:
    month = daily["date"].dt.to_period("M")
    table = daily.groupby(month).agg(
        days=("date", "size"), units_per_day=("units", "mean"),
        listed_products=("listed_products", "mean"),
    )
    table["units_per_listed_product"] = table["units_per_day"] / table["listed_products"]
    # Partial months would show misleading jumps at the ends of the trend.
    complete = table["days"] == table.index.days_in_month
    table = table[complete].rename_axis("month")
    table.index = table.index.to_timestamp()
    return table.reset_index()


def _weekday(daily: pd.DataFrame) -> pd.DataFrame:
    table = daily.groupby(daily["date"].dt.day_of_week)["units"].mean().reindex(range(7))
    return pd.DataFrame({
        "weekday": WEEKDAYS, "units_per_day": table.to_numpy(),
        "relative_to_average": (table / table.mean()).to_numpy(),
    })


def _month_of_year(daily: pd.DataFrame) -> pd.DataFrame:
    """Average month relative to its year, using complete calendar years only."""
    year = daily["date"].dt.year
    days = daily.groupby(year)["units"].transform("size")
    complete = daily[days >= 365]
    index = pd.DataFrame({
        "month": complete["date"].dt.month, "year": complete["date"].dt.year,
        "relative": complete["units"] / complete.groupby(year)["units"].transform("mean"),
    })
    by_year = index.groupby(["month", "year"])["relative"].mean().unstack().reindex(range(1, 13))
    return pd.DataFrame({
        "month": MONTHS, "relative_to_year_average": by_year.mean(axis=1).to_numpy(),
        "lowest_year": by_year.min(axis=1).to_numpy(), "highest_year": by_year.max(axis=1).to_numpy(),
    })


def _performance(listed: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    table = listed.groupby(by, observed=True).agg(
        products=("product_id", "nunique"), product_days=("units_sold", "size"),
        units=("units_sold", "sum"), revenue=("revenue", "sum"),
        zero_sales_share=("no_sales", "mean"),
    )
    table["units_per_product_day"] = table["units"] / table["product_days"]
    table["share_of_units"] = table["units"] / table["units"].sum()
    table["share_of_revenue"] = table["revenue"] / table["revenue"].sum()
    if "product_id" in by:
        table = table.drop(columns="products")
    return table.sort_values("units", ascending=False).reset_index()


def _events(daily: pd.DataFrame) -> pd.DataFrame:
    named = daily.melt(
        id_vars=["date", "relative_sales"], value_vars=["event_name_1", "event_name_2"],
        value_name="event",
    ).dropna(subset=["event", "relative_sales"])
    table = named.groupby(named["event"].astype(str))["relative_sales"].agg(
        days="size", relative_sales="mean", lowest="min", highest="max"
    )
    return table.sort_values("relative_sales").reset_index()


def _snap(listed: pd.DataFrame) -> pd.DataFrame:
    """Compare SNAP days with other days, relative to usual sales, for each category."""
    rows = []
    for category, group in listed.groupby("category", observed=True):
        days = group.groupby("date").agg(units=("units_sold", "sum"), snap=("snap", "first"))
        days = days.asfreq("D")
        relative = relative_to_usual(days["units"]).where(days["units"] > 0)
        on_snap = days["snap"].fillna(False).astype(bool)
        rows.append({
            "category": str(category), "snap_days": int(on_snap.sum()),
            "relative_sales_snap": relative[on_snap].mean(),
            "relative_sales_other": relative[~on_snap].mean(),
        })
    table = pd.DataFrame(rows)
    table["difference"] = table["relative_sales_snap"] / table["relative_sales_other"] - 1
    return table


def _price_bands(listed: pd.DataFrame) -> pd.DataFrame:
    labels = ["Under 2", "2 to 4.99", "5 to 9.99", "10 and over"]
    band = pd.cut(listed["price"], [0, 2, 5, 10, np.inf], right=False, labels=labels)
    table = listed.groupby(band, observed=False).agg(
        product_days=("units_sold", "size"), units=("units_sold", "sum"),
        zero_sales_share=("no_sales", "mean"),
    )
    table["units_per_product_day"] = table["units"] / table["product_days"]
    return table.rename_axis("price_band").reset_index()


def _price_changes(listed: pd.DataFrame) -> pd.DataFrame:
    """Compare units in the 28 days from a price change with the 28 days before it.

    The "No change" row makes the same comparison from every day the price stayed the same. It
    shows the drift to expect without a price change. The median describes a typical case; the
    total can be dominated by a few best sellers.
    """
    series = listed.groupby(["store_id", "product_id"], observed=True)
    change = listed["price"] / series["price"].shift(1) - 1
    # Totals within a series; differences of the running sum give each window.
    running = series["units_sold"].cumsum()
    grouped = running.groupby([listed["store_id"], listed["product_id"]], observed=True)
    previous = grouped.shift(1)
    first_window = series.cumcount() == PRICE_WINDOW
    before = previous - grouped.shift(PRICE_WINDOW + 1).where(~first_window, 0)
    after = grouped.shift(1 - PRICE_WINDOW) - previous

    labels = ["Cut over 10%", "Cut up to 10%", "No change", "Rise up to 10%", "Rise over 10%"]
    band = pd.Series(
        np.select([change < -0.1, change < 0, change == 0, (change > 0) & (change <= 0.1), change > 0.1],
                  labels, default=""), index=listed.index,
    )
    usable = (band != "") & before.notna() & after.notna()
    ratio = after / before.where(before > 0)
    table = pd.DataFrame({"before": before, "after": after, "ratio": ratio})[usable].groupby(band[usable]).agg(
        cases=("before", "size"), units_before=("before", "sum"), units_after=("after", "sum"),
        median_difference=("ratio", "median"),
    ).reindex(labels)
    table["cases"] = table["cases"].fillna(0).astype(int)
    table["median_difference"] -= 1
    table["total_difference"] = table["units_after"] / table["units_before"] - 1
    return table.rename_axis("price_change").reset_index()
