"""Reports on customers, retention, returns, baskets and reorders, one function per command."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from demandiq.analytics import baskets, clustering, customers
from demandiq.analytics.output import save_analysis
from demandiq.charts import BLUE, bar_chart, heatmap, multi_line_chart
from demandiq.config import Settings
from demandiq.errors import DatasetError
from demandiq.storage import load_processed

# Averages over fewer cohorts say more about those cohorts than about customers in general.
MIN_CHART_COHORTS = 6
RETAIL, GROCERY = "online_retail_ii", "instacart"
RETAIL_NOTE = (
    "These are patterns in past transactions of one UK online retailer, not causes. Its customers "
    "are unrelated to those of any other dataset.")
GROCERY_NOTE = (
    "These are patterns in past Instacart orders, not causes. The data has no dates, prices or "
    "quantities, and its users are unrelated to the customers of any other dataset.")
LINE_COLUMNS = [
    "invoice_id", "stock_code", "description", "quantity", "invoiced_at", "unit_price",
    "customer_id", "code_type", "line_type", "is_return"]


def _customer_data(settings: Settings) -> tuple:
    lines = load_processed(settings, RETAIL, LINE_COLUMNS)
    kept, exclusions = customers.customer_lines(lines)
    if not len(customers.purchases(kept)):
        raise DatasetError("No purchase has both a customer ID and a product code")
    return lines, kept, exclusions


def _pounds(amount: float) -> str:
    return f"{'-' if amount < 0 else ''}£{abs(amount):,.0f}"


def _exclusion_text(exclusions: pd.DataFrame) -> str:
    rows = exclusions.set_index("step")
    parts = ", ".join(
        f"{rows.at[step, 'lines']:,} {text} ({rows.at[step, 'share_of_lines']:.1%} of lines, "
        f"{_pounds(rows.at[step, 'sales_value'])} in sales, {_pounds(rows.at[step, 'net_value'])} net "
        "of cancellations and adjustments)"
        for step, text in (
            ("Removed: not a product", "lines that are not products"),
            ("Removed: product, no customer ID", "product lines without a customer ID")))
    used = rows.loc["Used for customers"]
    return (f"Removed: {parts}. Used: {used['lines']:,.0f} lines with a net value of "
            f"{_pounds(used['net_value'])}, {used['share_of_net_value']:.1%} of the total.")


def segment_customers(settings: Settings) -> tuple[Path, str]:
    lines, kept, exclusions = _customer_data(settings)
    reference = customers.reference_date(lines)
    table = customers.rfm(kept, reference)
    if len(table) <= max(clustering.CLUSTER_COUNTS):
        raise DatasetError(f"{len(table)} customers are too few to compare clusters")
    table["segment"] = customers.assign_segments(table, reference)
    features = clustering.scale(table)
    comparison = clustering.compare_counts(features)
    count = clustering.choose_count(comparison)
    table["cluster"] = clustering.assign_clusters(table, features, count)
    table["is_outlier"] = clustering.find_outliers(features)
    table = table.sort_values(["monetary", "customer_id"], ascending=[False, True],
                              ignore_index=True)

    segments = customers.describe_groups(table, "segment", list(customers.SEGMENTS))
    segments["rule"] = segments["segment"].map(customers.SEGMENTS)
    clusters = customers.describe_groups(table, "cluster")
    overlap = pd.crosstab(table["segment"], table["cluster"]).reindex(segments["segment"])
    shares = overlap.div(overlap.sum(axis=1), axis=0)
    shares.columns = [f"Cluster {name}" for name in shares.columns]
    agreement = adjusted_rand_score(table["segment"], table["cluster"])
    outliers = table["is_outlier"].to_numpy()
    without = clustering.agreement_without(
        clustering.scale(table), table["cluster"], outliers) if outliers.any() else 1.0

    chosen = comparison.set_index("clusters").loc[count]
    best = comparison.loc[comparison["silhouette"].idxmax()]
    excluded = kept["customer_id"].nunique() - len(table)
    largest = segments.loc[segments["share_of_net_value"].idxmax()]
    top = table.head(max(1, round(len(table) / 100)))
    points = [
        _exclusion_text(exclusions),
        f"{len(table):,} customers made a purchase that was not fully cancelled. {excluded} others "
        "have only cancellations, fully cancelled orders or free items and are left out. Recency "
        f"counts days up to {reference:%Y-%m-%d}.",
        f"{int(kept.loc[kept['line_type'] == 'cancellation', 'is_reversed'].sum()):,} of "
        f"{int((kept['line_type'] == 'cancellation').sum()):,} cancellation lines undo a whole "
        "earlier sale line. Orders undone completely do not count as purchases.",
        f"{largest['segment']} are {largest['share_of_customers']:.1%} of customers and "
        f"{largest['share_of_net_value']:.1%} of net value.",
        f"K-means with {count} clusters was chosen: silhouette {chosen['silhouette']:.2f}, mean "
        f"agreement across seeds {chosen['mean_agreement']:.2f}, smallest cluster "
        f"{chosen['smallest_share']:.1%} of customers. The highest silhouette is "
        f"{best['silhouette']:.2f}, with {best['clusters']:.0f} clusters."
        + ("" if chosen["is_eligible"] else " No count met the rules for stability and size."),
        ("Separation is weak: the clusters divide a continuous spread of customers and are not "
         "distinct types." if chosen["silhouette"] < clustering.WEAK_SILHOUETTE else
         "The clusters are reasonably separated."),
        f"Clusters and rule-based segments agree only in part (adjusted Rand index "
        f"{agreement:.2f}, where 1 is identical and 0 is chance)." if agreement < 0.8 else
        f"Clusters and rule-based segments largely agree (adjusted Rand index {agreement:.2f}).",
        f"{int(outliers.sum())} customers are outliers in orders or net value, possibly wholesale "
        f"buyers; the source does not say. They hold "
        f"{table.loc[outliers, 'monetary'].sum() / table['monetary'].sum():.1%} of net value, and "
        f"clustering without them gives an adjusted Rand index of {without:.2f} for the rest. The "
        f"top 1% of customers ({len(top)}) hold "
        f"{top['monetary'].sum() / table['monetary'].sum():.1%} of net value.",
    ]
    lines_shown = comparison.assign(measure="Silhouette").rename(columns={"silhouette": "value"})
    charts = [
        ("Customers by segment", "Share of customers",
         bar_chart(segments, "segment", "share_of_customers", ".1%"),
         segments.drop(columns="rule")),
        ("Net value by segment", "Share of net value",
         bar_chart(segments, "segment", "share_of_net_value", ".1%"),
         segments[["segment", "rule"]]),
        ("Number of clusters", "Silhouette score; higher means better separated",
         multi_line_chart(lines_shown, "clusters", "value", "measure", {"Silhouette": BLUE}, ".2f"),
         comparison),
        ("Clusters", "Median net value in pounds",
         bar_chart(clusters, "cluster", "median_net_value", ",.0f"), clusters),
        ("Segments and clusters", "Share of each segment's customers in each cluster",
         heatmap(shares, ".0%"), overlap.reset_index()),
    ]
    return save_analysis(
        settings.reports_dir / RETAIL / "segments", "Customer segments: Online Retail II", points,
        RETAIL_NOTE, {
            "customers": table, "segments": segments, "clusters": clusters,
            "cluster_choice": comparison, "segments_by_cluster": overlap.reset_index(),
            "exclusions": exclusions,
        }, charts)


def report_retention(settings: Settings) -> tuple[Path, str]:
    lines, kept, exclusions = _customer_data(settings)
    end = lines["invoiced_at"].max()
    table = customers.retention(customers.purchases(kept), end)
    curve = customers.average_retention(table)
    complete = table[table["is_complete"]]
    matrix = complete[complete["months_since"] > 0].pivot(
        index="cohort", columns="months_since", values="retention")
    points = [
        f"{table.groupby('cohort')['customers'].first().sum():,} customers in "
        f"{table['cohort'].nunique()} monthly cohorts, by the month of their first purchase in the "
        "data. Fully cancelled orders do not count as purchases."]
    shown = curve.set_index("months_since")
    parts = [f"{shown.at[month, 'retention']:.1%} after {month} month(s)"
             for month in (1, 3, 6, 12) if month in shown.index]
    if parts:
        points.append(
            f"Share of customers buying in a later month, over all cohorts: {', '.join(parts)}. "
            "This is the share active in that month; customers may skip months and return.")
    first = table["cohort"].iloc[0]
    points.append(
        f"The {first} cohort also contains customers who bought before the data begins, so it is "
        "not made up of new customers and its retention is not comparable.")
    later = customers.average_retention(complete[complete["cohort"] != first])
    if later["months_since"].max() > 0:
        rest = later.set_index("months_since")["retention"]
        points.append("Without that cohort: " + ", ".join(
            f"{rest[month]:.1%} after {month} month(s)" for month in (1, 3, 6, 12)
            if month in rest.index) + ".")
    if not table["is_complete"].all():
        points.append(f"The data ends on {end:%Y-%m-%d}, so that month is incomplete. It is marked "
                      "in the table and left out of averages and charts.")
    charts = []
    line = later[(later["months_since"] > 0) & (later["cohorts"] >= MIN_CHART_COHORTS)]
    if len(line):
        name = f"Cohorts after {first}"
        charts.append((
            "Average retention", f"Share of customers buying in a later month, without the {first} "
            f"cohort, where at least {MIN_CHART_COHORTS} cohorts are complete",
            multi_line_chart(line.assign(measure=name), "months_since", "retention", "measure",
                             {name: BLUE}, ".0%"), later))
    if len(matrix):
        charts.append(("Retention by cohort", "Rows are months of first purchase, columns are "
                       "months since then", heatmap(matrix, ".0%"), table))
    return save_analysis(
        settings.reports_dir / RETAIL / "retention", "Customer retention: Online Retail II",
        points, RETAIL_NOTE,
        {"cohorts": table, "average": curve,
         "average_without_first_cohort": later, "exclusions": exclusions}, charts)


def report_returns(settings: Settings) -> tuple[Path, str]:
    table = customers.product_performance(load_processed(settings, RETAIL, LINE_COLUMNS))
    if table.empty:
        raise DatasetError("There are no product sales to analyse")
    top = table.head(15)
    common = table[table["orders"] >= customers.MIN_PRODUCT_ORDERS]
    returned = common.sort_values(["return_rate", "product"], ascending=[False, True]).head(15)
    points = [
        f"{len(table):,} products with £{table['sales_value'].sum():,.0f} in sales, "
        f"£{table['returned_value'].sum():,.0f} cancelled or returned and "
        f"£{table['net_revenue'].sum():,.0f} net. Lines without a customer ID are included.",
        f"Highest net revenue: {top['description'].iloc[0]} (£{top['net_revenue'].iloc[0]:,.0f}). "
        f"The top 15 products make up {top['net_revenue'].sum() / table['net_revenue'].sum():.1%}.",
        f"{table['units_returned'].sum() / table['units_sold'].sum():.1%} of units sold were "
        "cancelled or returned. The source does not separate the two.",
    ]
    if len(returned):
        single = int((returned["largest_return_share"] > 0.5).sum())
        points.append(
            f"Return rates are ranked for the {len(common):,} products in at least "
            f"{customers.MIN_PRODUCT_ORDERS} orders. For {single} of the {len(returned)} highest, one "
            "cancellation makes up more than half of the units, which suggests a corrected order "
            "rather than a product that is often returned.")
    charts = [
        ("Top products", "Net revenue in pounds, top 15",
         bar_chart(top, "description", "net_revenue", ",.3s", horizontal=True), top)]
    if len(returned):
        charts.append((
            "Highest return rates", "Units cancelled or returned per unit sold, products in at "
            f"least {customers.MIN_PRODUCT_ORDERS} orders",
            bar_chart(returned, "description", "return_rate", ".1%", horizontal=True), returned))
    return save_analysis(
        settings.reports_dir / RETAIL / "returns", "Products and returns: Online Retail II",
        points, RETAIL_NOTE, {"products": table, "highest_return_rates": returned}, charts)


def _items(settings: Settings, order_set: str, columns: list[str]) -> pd.DataFrame:
    return load_processed(
        settings, "instacart_order_items", columns, [("order_set", "==", order_set)])


def report_baskets(settings: Settings) -> tuple[Path, str]:
    columns = ["order_id", "product_id"]
    products = load_processed(settings, "instacart_products")
    prior = _items(settings, "prior", columns)
    orders = prior["order_id"].nunique()
    pairs = baskets.product_pairs(prior, baskets.MIN_PAIR_ORDERS)
    del prior
    if pairs.empty:
        raise DatasetError(
            f"No two products were ordered together in at least {baskets.MIN_PAIR_ORDERS} orders")
    train = _items(settings, "train", columns)
    pairs = baskets.name_pairs(baskets.check_pairs(pairs, train), products)
    checked = pairs[~pairs["check"].isin(["no positive association", "too few orders"])]
    counts = pairs["check"].value_counts()
    across = pairs[~pairs["same_aisle"].fillna(True).astype(bool)]
    strongest = pairs["same_aisle"].dropna().head(100)
    frequent = pairs.sort_values(["orders_both", "product_a"], ascending=[False, True])

    points = [
        f"{len(pairs):,} product pairs occur together in at least {baskets.MIN_PAIR_ORDERS:,} of "
        f"{orders:,} prior orders. Rarer pairs are left out, because their lift is unreliable.",
        f"{int((pairs['lift'] > 1).sum()):,} pairs have a lift above 1. Large baskets raise the lift "
        "of most pairs, so a lift just above 1 means little.",
        f"Most frequent pair: {_pair(frequent.iloc[0])}. Highest lift: {_pair(pairs.iloc[0])}.",
    ]
    if len(strongest):
        points.append(
            f"{strongest.mean():.0%} of the {len(strongest)} pairs with the highest lift and known "
            "aisles are from the same aisle, often varieties of one product.")
    if len(across):
        points.append(f"Highest lift across different aisles: {_pair(across.iloc[0])}.")
    if len(checked):
        points.append(
            f"Check in {train['order_id'].nunique():,} separate train orders: of {len(checked):,} "
            f"pairs with a lift above 1, {counts.get('confirmed', 0) / len(checked):.1%} are "
            f"confirmed, {counts.get('same direction', 0):,} point the same way without being clear, "
            f"and {counts.get('not confirmed', 0):,} are not confirmed. The median ratio of train to "
            f"prior lift is {(checked['check_lift'] / checked['lift']).median():.2f}.")
    points.append("The train orders are later orders of users who are also in the prior orders. They "
                  "show that pairs persist, not that they hold for other people.")

    def chart(title, note, table, value, number):
        table = table.head(15)
        table = table.assign(pair=table["name_a"] + " + " + table["name_b"])
        shown = ["pair", "orders_both", "support", "confidence_a_to_b", "confidence_b_to_a", "lift",
                 "check_lift", "check"]
        return title, note, bar_chart(table, "pair", value, number, horizontal=True), table[shown]

    charts = [
        chart("Strongest pairs", "Lift, top 15", pairs, "lift", ".1f"),
        chart("Most frequent pairs", "Prior orders with both products, top 15", frequent,
              "orders_both", ",.3s")]
    if len(across):
        charts.insert(1, chart(
            "Strongest pairs across aisles", "Lift, top 15", across, "lift", ".1f"))
    return save_analysis(
        settings.reports_dir / GROCERY / "baskets", "Basket analysis: Instacart", points,
        GROCERY_NOTE, {"pairs": pairs}, charts)


def _pair(row: pd.Series) -> str:
    return (f"{row['name_a']} and {row['name_b']} ({row['orders_both']:,} orders, support "
            f"{row['support']:.2%}, lift {row['lift']:.1f})")


def report_reorders(settings: Settings) -> tuple[Path, str]:
    products = load_processed(settings, "instacart_products")
    orders = load_processed(
        settings, "instacart_orders", ["order_id", "order_number", "days_since_prior_order"])
    items = _items(settings, "prior", ["order_id", "product_id", "reordered"])
    rates = baskets.reorder_rates(items, products)
    departments = baskets.reorder_rates_by(rates, "department")
    aisles = baskets.reorder_rates_by(rates, "aisle")
    sizes = baskets.basket_sizes(items)
    size_table = baskets.size_distribution(sizes)
    days = baskets.days_distribution(orders)
    first = items["order_id"].isin(orders.loc[orders["order_number"] == 1, "order_id"])
    later = items.loc[~first, "reordered"]
    common = rates[rates["items"] >= baskets.MIN_PRODUCT_ITEMS]
    gaps = orders["days_since_prior_order"].dropna().astype("int64")

    points = [
        f"{items['reordered'].mean():.1%} of {len(items):,} items in prior orders had been ordered "
        f"before by the same user, or {later.mean():.1%} without first orders, where nothing can be "
        "a reorder.",
        f"By department, the rate runs from {_rate(departments.iloc[0], 'department')} to "
        f"{_rate(departments.iloc[-1], 'department')}; by aisle, from {_rate(aisles.iloc[0], 'aisle')} "
        f"to {_rate(aisles.iloc[-1], 'aisle')}.",
    ]
    if len(common):
        points.append(
            f"Of the {len(common):,} products with at least {baskets.MIN_PRODUCT_ITEMS:,} items, "
            f"{_rate(common.iloc[0], 'product_name')} has the highest rate and "
            f"{_rate(common.iloc[-1], 'product_name')} the lowest.")
    points += [
        f"A prior order holds a median of {sizes.median():.0f} different products (mean "
        f"{sizes.mean():.1f}, largest {sizes.max()}). Quantities are not recorded.",
        f"The median time between orders is {gaps.median():.0f} days. Days are capped at "
        f"{baskets.DAYS_CAP}: {(gaps == baskets.DAYS_CAP).mean():.1%} of later orders have that value, "
        "which may also mean longer, so no mean is given.",
    ]
    if "missing" in set(departments["department"]):
        points.append("The department and aisle called missing hold products that the source did not "
                      "classify.")
    top = common.head(15)
    charts = [
        ("Reorder rate by department", "Share of items that the user had ordered before",
         bar_chart(departments, "department", "reorder_rate", ".1%", horizontal=True), departments),
        ("Aisles with the highest reorder rate", "Top 15; the table lists every aisle",
         bar_chart(aisles.head(15), "aisle", "reorder_rate", ".1%", horizontal=True), aisles),
        ("Basket size", "Share of prior orders by number of different products",
         bar_chart(size_table, "products", "share_of_orders", ".1%"), size_table),
        ("Days between orders", "Share of orders after a user's first; 30 means 30 or more",
         bar_chart(days, "days", "share_of_orders", ".0%", horizontal=True), days),
    ]
    if len(top):
        charts.insert(2, (
            "Products with the highest reorder rate", f"Top 15 with at least "
            f"{baskets.MIN_PRODUCT_ITEMS:,} items",
            bar_chart(top, "product_name", "reorder_rate", ".1%", horizontal=True), top))
    return save_analysis(
        settings.reports_dir / GROCERY / "reorders", "Reorder behaviour: Instacart", points,
        GROCERY_NOTE, {
            "products": rates, "departments": departments, "aisles": aisles,
            "basket_sizes": size_table, "days_between_orders": days,
        }, charts)


def _rate(row: pd.Series, name: str) -> str:
    return f"{row[name]} ({row['reorder_rate']:.1%})"
