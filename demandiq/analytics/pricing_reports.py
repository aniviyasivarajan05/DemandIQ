"""Reports on price elasticity and promotions, one function per command."""

from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.analytics import pricing, promotions
from demandiq.analytics.output import save_analysis
from demandiq.charts import bar_chart, interval_chart
from demandiq.config import Settings
from demandiq.errors import DatasetError
from demandiq.storage import load_processed

M5, FAVORITA, ROSSMANN = "m5", "favorita", "rossmann"
NO_PROFIT = "There is no cost data, so profit and return on promotions are not calculated."
PRICE_NOTE = (
    "These are associations, not proven effects of price. Prices are not changed at random: they may "
    "be cut because a product sells badly or is being cleared, or together with advertising that the "
    f"data does not record. {NO_PROFIT}")
PROMOTION_NOTE = (
    "These are associations, not proven effects of promotions. Promotions are planned: they are often "
    "placed in busy periods, on popular products and together with advertising or lower prices, which "
    "raise sales as well. Customers may also buy earlier instead of more, which makes the days without "
    f"promotions look weaker. {NO_PROFIT}")


def elasticity_directory(settings: Settings, store: str) -> Path:
    return settings.reports_dir / f"m5_{store}" / "elasticity"


def report_elasticity(settings: Settings, store: str) -> tuple[Path, str]:
    sales = load_processed(settings, f"m5_{store}", [
        "date", "product_id", "department", "units_sold", "price", "event_type_1", "event_type_2",
        "snap", "is_listed"])
    weekly, calendar = pricing.weekly_sales(sales)
    del sales
    history, changes = pricing.price_history(weekly)
    departments = pricing.department_elasticities(weekly)
    products = pricing.product_elasticities(weekly, calendar, history)

    count = products["price_changes"]
    counts = pd.cut(count, [-1, 0, 1, 2, 3, 5, 9, np.inf],
                    labels=["0", "1", "2", "3", "4-5", "6-9", "10 or more"])
    counts = counts.value_counts(sort=False).rename_axis("price_changes").reset_index(
        name="products")
    counts["share_of_products"] = counts["products"] / len(products)
    sizes = pd.cut(
        changes["change"], [-np.inf, -0.25, -0.1, -0.05, 0, 0.05, 0.1, 0.25, np.inf],
        labels=["Cut over 25%", "Cut 10-25%", "Cut 5-10%", "Cut up to 5%", "Rise up to 5%",
                "Rise 5-10%", "Rise 10-25%", "Rise over 25%"])
    sizes = sizes.value_counts(sort=False).rename_axis("size").reset_index(name="changes")
    sizes["share_of_changes"] = sizes["changes"] / max(len(changes), 1)
    by_department = products.groupby("department").agg(
        products=("product_id", "size"), median_changes=("price_changes", "median"),
        share_without_changes=("price_changes", lambda values: float((values == 0).mean())),
        median_change=("median_change", "median"), enough_data=("elasticity", "count"),
        reliable=("status", lambda values: int((values == "reliable").sum()))).reset_index()
    statuses = products["status"].value_counts().reindex(pricing.STATUSES, fill_value=0)
    statuses = statuses.rename_axis("status").reset_index(name="products")
    statuses["meaning"] = statuses["status"].map(pricing.STATUSES)

    tried = products[products["status"] != "not enough data"]
    reliable = products[products["status"] == "reliable"].sort_values("elasticity")
    start, end = (pricing.SATURDAY + pd.Timedelta(days=int(week) * 7) for week in (
        weekly["week"].min(), weekly["week"].max()))
    unusual = weekly["is_unusual_price"]
    points = [
        f"Weekly sales from {start:%Y-%m-%d} to {end + pd.Timedelta(days=6):%Y-%m-%d}. The final "
        f"{pricing.TEST_DAYS} days of the data are not used. {len(products):,} products, "
        f"{len(weekly):,} product-weeks on sale.",
        f"Prices rarely change: {(count == 0).mean():.0%} of products never changed price and the "
        f"median number of changes is {count.median():.0f}. "
        + (f"The median change is {changes['change'].abs().median():.1%}." if len(changes) else ""),
    ]
    known = departments.dropna(subset="elasticity")
    if len(known):
        low, high = (known.loc[known["elasticity"].agg(pick)] for pick in ("idxmin", "idxmax"))
        points.append(
            f"By department, sales are between {-low['elasticity']:.1f}% ({low['department']}) and "
            f"{-high['elasticity']:.1f}% ({high['department']}) lower where prices are 1% higher, "
            "after allowing for each product's level and trend and for season, events and SNAP.")
        changed = known.loc[~known["is_stable"].fillna(True).astype(bool), "department"]
        points.append(
            "Two halves of the period: "
            + (f"the estimates differ by more than chance explains for {', '.join(changed)}; the others "
               "agree within their uncertainty." if len(changed) else
               "every department agrees within its uncertainty."))
    points.append(
        f"{len(reliable)} of {len(products):,} products have a reliable estimate. "
        f"{len(products) - len(tried):,} have too little price variation or sales. Of the {len(tried):,} "
        "others, "
        + ", ".join(f"{row.products} are {row.status}" for row in statuses.itertuples()
                    if row.status not in ("not enough data", "reliable"))
        + f". Each product is counted once; in all, {int(tried['is_wrong_sign'].sum())} have the wrong "
        "sign.")
    if len(tried):
        points.append(
            f"Check of the method: with prices moved to the wrong dates, "
            f"{tried['placebo_excludes_zero'].astype('float64').mean():.0%} of products still seem to "
            f"react (5% expected) and {int(tried['placebo_passes'].sum())} would pass the first rules for "
            "a reliable estimate. Single-product intervals are therefore somewhat too narrow. Because "
            "only clear results pass, reliable estimates also tend to be too large, most of all for "
            "products that sell little.")
    if unusual.any():
        points.append(
            f"{int(unusual.sum())} product-weeks with a price over {pricing.UNUSUAL_PRICE} times above "
            "or below the product's median are treated as errors and left out of the estimates.")

    halves = pd.concat([
        departments[["department", f"elasticity_{half}_half", f"low_{half}_half",
                     f"high_{half}_half"]].set_axis(
            ["department", "elasticity", "low", "high"], axis=1).assign(half=half)
        for half in ("first", "second")])
    halves["label"] = halves["department"] + ", " + halves["half"] + " half"
    halves = halves.sort_values(["department", "half"]).dropna()
    charts = [
        ("Price changes per product", "Share of products",
         bar_chart(counts, "price_changes", "share_of_products", ".0%"), counts),
        ("Size of price changes", "Share of all changes",
         bar_chart(sizes, "size", "share_of_changes", ".0%"), sizes)]
    if len(known):
        charts.append((
            "Elasticity by department", "Estimate and 95% interval; -2 means sales 2% lower where "
            "the price is 1% higher",
            interval_chart(known, "department", "elasticity", "low", "high", ".1f"), departments))
    if len(halves):
        charts.append((
            "Elasticity in each half of the period", "Estimate and 95% interval",
            interval_chart(halves, "label", "elasticity", "low", "high", ".1f"),
            halves.drop(columns="label")))
    charts.append((
        "Product estimates by result", "Number of products; the table explains each result",
        bar_chart(statuses, "status", "products", ",.0f"), statuses))
    if len(reliable):
        charts.append((
            "Products with a reliable estimate", "Elasticity and 95% interval",
            interval_chart(reliable, "product_id", "elasticity", "low", "high", ".1f"),
            reliable[["product_id", "price_changes", "elasticity", "low", "high"]]))
    return save_analysis(
        elasticity_directory(settings, store), f"Price elasticity: M5 store {store}", points,
        PRICE_NOTE, {
            "products": products, "departments": departments, "price_changes": changes,
            "changes_per_product": counts, "change_sizes": sizes, "by_department": by_department,
            "results": statuses,
        }, charts)


def what_if(settings: Settings, store: str, product_id: str, new_price: float) -> str:
    """Describe the sales associated with another price, from the saved elasticity results."""
    path = elasticity_directory(settings, store) / "products.csv"
    if not path.is_file():
        raise DatasetError(
            f"Elasticity results not found: {path}. "
            "Run `python -m demandiq elasticity --dataset m5` first")
    try:
        products = pd.read_csv(path, dtype={"product_id": str, "status": str})
    except (OSError, ValueError) as exc:
        raise DatasetError(f"Cannot read {path}: {exc}") from exc
    effect = pricing.price_what_if(products, product_id, new_price)

    def text(values):
        return f"{values[0]:+.1%} (95% range {values[1]:+.1%} to {values[2]:+.1%})"

    return "\n".join([
        f"Price what-if: {product_id} in store {store}",
        f"Price:      {effect.current_price:.2f} to {effect.new_price:.2f} "
        f"({effect.price_change:+.1%})",
        f"Units:      {text(effect.units)}",
        f"Revenue:    {text(effect.revenue)}",
        f"Recent sales: {effect.recent_weekly_units:.1f} units a week, over the last "
        f"{pricing.BASE_WEEKS} weeks used",
        "The range covers uncertainty in the elasticity only, not normal ups and downs in sales. It "
        "assumes that past associations hold. They are not proven effects. Profit is unknown, "
        "because there is no cost data.",
    ])


def report_promotions(settings: Settings) -> tuple[Path, str]:
    sales = load_processed(settings, FAVORITA, [
        "date", "store_id", "product_id", "units_sold", "promoted_items", "is_holiday", "event_name",
        "is_makeup_workday"])
    rows = promotions.family_rows(sales)
    table = promotions.family_effects(rows)
    known = table[table["status"] == "estimated"]
    points = [
        f"{len(rows):,} of {len(sales):,} rows are used, from {rows['date'].min():%Y-%m-%d}, when "
        "promotions are first recorded. Days on which a store sold nothing at all and days before "
        "its first sale of a family are left out.",
        f"{len(known)} of {len(table)} families have promotions on at least "
        f"{promotions.MIN_PROMOTED_DAYS:,} store-days. The others are marked as not enough data.",
    ]
    if len(known):
        positive, negative = (known["low"] > 0).sum(), (known["high"] < 0).sum()
        top = known.iloc[0]
        points += [
            f"In {positive} families, sales are clearly higher with more promoted items; in {negative} "
            f"clearly lower; in {len(known) - positive - negative} the difference is not clear.",
            f"With each family's usual number of promoted items, the median difference from none is "
            f"{known['difference'].median():+.1%}. The largest is {top['family']} "
            f"({top['difference']:+.0%}, with {top['typical_items']:.0f} items).",
            "Comparing stores on the same date, which also removes busy days shared by all stores, the "
            f"median difference is {known['difference_same_date'].median():+.1%}.",
        ]
        if "SCHOOL AND OFFICE SUPPLIES" in set(known["family"]):
            points.append(
                "School and office supplies show why this is not an effect: school seasons differ by "
                "region, and promotions are likely to be placed in them, when sales are high anyway.")
    charts = []
    # One very large value would flatten all other bars, so it is only in the text and the table.
    shown = known[known["difference"] <= 1]
    if len(shown):
        hidden = known.loc[known["difference"] > 1, "family"]
        charts.append((
            "Sales with the usual number of promoted items against none",
            "Difference and 95% interval, by product family"
            + (f". Not shown, over 100%: {', '.join(hidden)}" if len(hidden) else ""),
            interval_chart(shown, "family", "difference", "low", "high", "+.0%"), table))
    return save_analysis(
        settings.reports_dir / FAVORITA / "promotions", "Promotions and unit sales: Favorita", points,
        PROMOTION_NOTE + " The count of promoted items does not say which products or what discount.",
        {"families": table}, charts)


def report_promotion_revenue(settings: Settings) -> tuple[Path, str]:
    sales = load_processed(settings, ROSSMANN, [
        "date", "store_id", "revenue", "is_open", "promotion", "state_holiday", "school_holiday",
        "store_type", "assortment"])
    rows = promotions.open_days(sales)
    table = promotions.revenue_effects(rows)
    overall = table.iloc[0]
    days = table[table["grouping"] == "Weekday"].dropna(subset="difference")
    points = [
        f"{len(rows):,} open days of {rows['store_id'].nunique():,} stores are compared, on weekdays "
        f"that have days both with and without promotions ({', '.join(days['group'])}). Closed days and "
        "days without revenue are left out.",
        f"Revenue, not units: on promotion days a store takes {overall['revenue_with']:,.0f} on average, "
        f"against {overall['revenue_without']:,.0f} on the same weekday without a promotion "
        f"({overall['plain_difference']:+.1%}).",
        f"Allowing also for calendar months and holidays, the difference is {overall['difference']:+.1%} "
        f"(95% interval {overall['low']:+.1%} to {overall['high']:+.1%}).",
    ]
    if len(days):
        high, low = days.loc[days["difference"].idxmax()], days.loc[days["difference"].idxmin()]
        points.append(f"It is largest on {high['group']} ({high['difference']:+.0%}) and smallest on "
                      f"{low['group']} ({low['difference']:+.0%}).")
    years = table[table["grouping"] == "Year"].dropna(subset="difference")
    if len(years) > 1:
        points.append("By year: " + ", ".join(
            f"{row.group} {row.difference:+.1%}" for row in years.itertuples()) + ".")
    charts = [
        (f"Revenue on promotion days by {name}", "Difference from the same store and weekday without a "
         "promotion, with 95% interval", interval_chart(
             part, "group", "difference", "low", "high", "+.0%"), part.drop(columns="grouping"))
        for name, part in (
            ("weekday", days), ("store type", table[table["grouping"] == "Store type"]),
            ("assortment", table[table["grouping"] == "Assortment"]), ("year", years))
        if part["difference"].notna().any()]
    return save_analysis(
        settings.reports_dir / ROSSMANN / "promotions", "Promotions and revenue: Rossmann", points,
        PROMOTION_NOTE + " Revenue is money, so it does not show how many units were sold.",
        {"revenue": table}, charts)
