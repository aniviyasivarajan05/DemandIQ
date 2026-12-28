"""Customer value, rule-based segments, retention and product returns from invoice lines.

Everything here reads the converted Online Retail II transactions. Money is in pounds sterling.
"""

from collections import defaultdict

import numpy as np
import pandas as pd

ACTIVE_DAYS = 90
LOST_DAYS = 365
REGULAR_ORDERS = 4
FREQUENT_ORDERS = 10
HIGH_VALUE_QUANTILE = 0.8
MIN_PRODUCT_ORDERS = 50

# The first rule that applies decides. Days count from the last purchase to the reference date.
SEGMENTS = {
    "New": f"first purchase at most {ACTIVE_DAYS} days ago",
    "Champions": f"last purchase at most {ACTIVE_DAYS} days ago, at least {FREQUENT_ORDERS} orders "
                 "and net value in the top 20% of customers",
    "Loyal": f"last purchase at most {ACTIVE_DAYS} days ago and at least {REGULAR_ORDERS} orders",
    "Occasional": f"last purchase at most {ACTIVE_DAYS} days ago and fewer than {REGULAR_ORDERS} "
                  "orders",
    "At risk": f"last purchase {ACTIVE_DAYS + 1} to {LOST_DAYS} days ago and at least "
               f"{REGULAR_ORDERS} orders",
    "Cooling off": f"last purchase {ACTIVE_DAYS + 1} to {LOST_DAYS} days ago and fewer than "
                   f"{REGULAR_ORDERS} orders",
    "Lost": f"last purchase more than {LOST_DAYS} days ago",
}


def customer_lines(lines: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return product sales and cancellations of known customers, and what was left out."""
    lines = lines.assign(value=lines["quantity"] * lines["unit_price"])
    product = lines["code_type"] == "product"
    known = lines["customer_id"].notna()
    sale, cancelled = (lines["line_type"] == name for name in ("sale", "cancellation"))
    kept = product & known & (sale | cancelled)
    rows = []
    for step, mask in (
        ("All invoice lines", product | ~product),
        ("Removed: not a product", ~product),
        ("Removed: product, no customer ID", product & ~known),
        ("Removed: product, neither sale nor cancellation", product & known & ~kept),
        ("Used for customers", kept),
    ):
        rows.append({
            "step": step, "lines": int(mask.sum()),
            "sales_value": float(lines.loc[mask & sale, "value"].sum()),
            "cancelled_value": float(lines.loc[mask & cancelled, "value"].sum()),
            "net_value": float(lines.loc[mask, "value"].sum()),
        })
    exclusions = pd.DataFrame(rows)
    for name in ("lines", "net_value"):
        exclusions[f"share_of_{name}"] = exclusions[name] / exclusions[name].iloc[0]
    kept = lines[kept].reset_index(drop=True)
    kept["is_reversed"] = find_reversed(kept)
    return kept, exclusions


def find_reversed(lines: pd.DataFrame) -> np.ndarray:
    """Mark sale lines that a later cancellation undoes completely, and those cancellations.

    The source does not link cancellations to orders. A cancellation is matched to the latest
    earlier sale of the same customer, product, price and quantity, each sale at most once.
    """
    reversed_lines = np.zeros(len(lines), dtype=bool)
    key = pd.DataFrame({
        "customer": lines["customer_id"], "product": lines["stock_code"].str.upper(),
        "price": lines["unit_price"], "quantity": lines["quantity"].abs(),
    })
    group = key.groupby(list(key), sort=False).ngroup().to_numpy()
    cancelled = (lines["line_type"] == "cancellation").to_numpy(bool)
    returned = cancelled & (lines["quantity"] < 0).to_numpy(bool)
    relevant = np.flatnonzero(np.isin(group, group[returned]) & (returned | ~cancelled))
    times = lines["invoiced_at"].to_numpy()
    # At the same time, the sale comes first.
    relevant = relevant[np.lexsort((relevant, returned[relevant], times[relevant]))]
    open_sales = defaultdict(list)
    for row in relevant:
        sales = open_sales[group[row]]
        if not returned[row]:
            sales.append(row)
        elif sales:
            reversed_lines[[sales.pop(), row]] = True
    return reversed_lines


def purchases(lines: pd.DataFrame) -> pd.DataFrame:
    """Return one row per order that was paid for and not cancelled completely."""
    bought = lines[
        (lines["line_type"] == "sale") & (lines["unit_price"] > 0) & ~lines["is_reversed"]]
    return bought.groupby("invoice_id").agg(
        customer_id=("customer_id", "first"), invoiced_at=("invoiced_at", "min")).reset_index()


def rfm(lines: pd.DataFrame, reference: pd.Timestamp) -> pd.DataFrame:
    """Return recency in days, number of orders and net value of every customer with a purchase.

    Net value is sales minus all cancellations, including those of orders before the data begins.
    """
    orders = purchases(lines)
    table = orders.groupby("customer_id").agg(
        first_purchase=("invoiced_at", "min"), last_purchase=("invoiced_at", "max"),
        frequency=("invoice_id", "nunique"))
    for name in ("first", "last"):
        table[f"{name}_purchase"] = table[f"{name}_purchase"].dt.normalize()
    table["recency"] = (reference - table["last_purchase"]).dt.days
    sale = lines["line_type"] == "sale"
    for name, part in (
        ("sales_value", lines[sale]), ("cancelled_value", lines[~sale]), ("monetary", lines),
    ):
        table[name] = part.groupby("customer_id")["value"].sum().astype("float64").round(2)
    table["cancelled_value"] = table["cancelled_value"].fillna(0.0)
    return table.reset_index()


def reference_date(lines: pd.DataFrame) -> pd.Timestamp:
    """Return the day after the last transaction of any kind."""
    return lines["invoiced_at"].max().normalize() + pd.Timedelta(days=1)


def assign_segments(customers: pd.DataFrame, reference: pd.Timestamp) -> pd.Series:
    """Apply the rules in SEGMENTS, in order."""
    age = (reference - customers["first_purchase"]).dt.days
    active = customers["recency"] <= ACTIVE_DAYS
    recent = customers["recency"] <= LOST_DAYS
    orders = customers["frequency"]
    valuable = customers["monetary"] >= customers["monetary"].quantile(HIGH_VALUE_QUANTILE)
    names = np.select([
        age <= ACTIVE_DAYS,
        active & (orders >= FREQUENT_ORDERS) & valuable,
        active & (orders >= REGULAR_ORDERS),
        active,
        recent & (orders >= REGULAR_ORDERS),
        recent,
    ], list(SEGMENTS)[:-1], "Lost")
    return pd.Series(names, index=customers.index, dtype="string")


def describe_groups(customers: pd.DataFrame, by: str, order=None) -> pd.DataFrame:
    """Return the size, value and typical RFM of each group."""
    table = customers.groupby(by).agg(
        customers=("customer_id", "size"), median_recency=("recency", "median"),
        median_orders=("frequency", "median"), median_net_value=("monetary", "median"),
        net_value=("monetary", "sum"))
    if order is not None:
        table = table.reindex(order).dropna(subset="customers").astype({"customers": int})
    table.insert(1, "share_of_customers", table["customers"] / len(customers))
    table["share_of_net_value"] = table["net_value"] / customers["monetary"].sum()
    return table.reset_index()


def retention(orders: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Return the share of each monthly cohort that buys again, by months since first purchase.

    A cohort is everyone whose first purchase in the data falls in that month. `is_complete` is
    False for a month that the data, which ends at `end`, covers only in part.
    """
    month = orders["invoiced_at"].dt.year * 12 + orders["invoiced_at"].dt.month - 1
    first = month.groupby(orders["customer_id"]).transform("min")
    active = pd.DataFrame({
        "customer": orders["customer_id"], "cohort": first, "months_since": month - first})
    counts = active.groupby(["cohort", "months_since"])["customer"].nunique()
    last = end.year * 12 + end.month - 1
    # Every month that could be observed is listed, so a month without purchases shows as zero.
    index = pd.MultiIndex.from_tuples(
        [(cohort, since) for cohort in sorted(first.unique()) for since in range(last - cohort + 1)],
        names=["cohort", "months_since"])
    table = counts.reindex(index, fill_value=0).rename("active").reset_index()
    sizes = counts.xs(0, level="months_since")
    table.insert(1, "customers", table["cohort"].map(sizes))
    table["retention"] = table["active"] / table["customers"]
    last_complete = last if (end + pd.Timedelta(days=1)).month != end.month else last - 1
    table["is_complete"] = table["cohort"] + table["months_since"] <= last_complete
    table["cohort"] = [f"{value // 12}-{value % 12 + 1:02d}" for value in table["cohort"]]
    return table


def average_retention(table: pd.DataFrame) -> pd.DataFrame:
    """Return retention by months since first purchase, over complete months of all cohorts."""
    complete = table[table["is_complete"]]
    curve = complete.groupby("months_since").agg(
        cohorts=("cohort", "size"), customers=("customers", "sum"), active=("active", "sum"))
    curve["retention"] = curve["active"] / curve["customers"]
    return curve.reset_index()


def product_performance(lines: pd.DataFrame) -> pd.DataFrame:
    """Return sales, returns and net revenue per product, best net revenue first.

    Lines without a customer count too. Stock codes that differ only in case are combined.
    """
    lines = lines[
        (lines["code_type"] == "product") & lines["line_type"].isin(["sale", "cancellation"])
        & (lines["unit_price"] > 0)]
    lines = lines.assign(
        value=lines["quantity"] * lines["unit_price"], product=lines["stock_code"].str.upper())
    sales = lines[lines["line_type"] == "sale"]
    returns = lines[lines["is_return"]]
    table = sales.groupby("product").agg(
        orders=("invoice_id", "nunique"), units_sold=("quantity", "sum"),
        sales_value=("value", "sum"))
    names = sales.dropna(subset="description").groupby(["product", "description"]).size()
    names = names.reset_index(name="count").sort_values(
        ["count", "description"], ascending=[False, True])
    table.insert(0, "description", names.drop_duplicates("product").set_index("product")[
        "description"])
    returned = returns.groupby("product").agg(
        return_lines=("quantity", "size"), units_returned=("quantity", "sum"),
        returned_value=("value", "sum"), largest=("quantity", "min"))
    # Some products have returns only, of sales before the data begins.
    table = table.join(returned, how="outer").rename_axis("product")
    sold = ["orders", "units_sold", "sales_value"]
    table[sold] = table[sold].fillna(0)
    counts = ["return_lines", "units_returned", "returned_value", "largest"]
    table[counts] = table[counts].fillna(0).abs()
    table["net_revenue"] = table["sales_value"] - table["returned_value"]
    table["return_rate"] = table["units_returned"] / table["units_sold"].where(table["units_sold"] > 0)
    # Near 1 means that a single cancellation, often a corrected order, decides the rate.
    table["largest_return_share"] = (
        table.pop("largest") / table["units_returned"].where(table["units_returned"] > 0))
    table = table.astype({"orders": "int64", "units_sold": "int64", "return_lines": "int64",
                          "units_returned": "int64", "sales_value": "float64",
                          "returned_value": "float64", "net_revenue": "float64",
                          "return_rate": "float64", "largest_return_share": "float64"})
    return table.reset_index().sort_values(
        ["net_revenue", "product"], ascending=[False, True], ignore_index=True)
