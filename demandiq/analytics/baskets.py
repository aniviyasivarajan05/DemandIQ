"""Product pairs and reorder behaviour from order baskets.

Everything here reads the converted Instacart tables, which have no dates, prices or quantities.
"""

import numpy as np
import pandas as pd
from scipy import sparse

MIN_PAIR_ORDERS = 1_000
# A pair is checked only if at least this many train orders are expected to contain it.
MIN_EXPECTED_CHECK = 10
MIN_PRODUCT_ITEMS = 1_000
DAYS_CAP = 30


def _pair_counts(
    items: pd.DataFrame, products: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray, int]:
    """Return orders per pair and per product, for sorted product IDs, and the number of orders."""
    orders, rows = np.unique(items["order_id"].to_numpy(), return_inverse=True)
    ids = items["product_id"].to_numpy()
    columns = np.searchsorted(products, ids).clip(max=len(products) - 1)
    used = products[columns] == ids
    baskets = sparse.csr_matrix(
        (np.ones(int(used.sum()), dtype="int32"), (rows[used], columns[used])),
        shape=(len(orders), len(products)))
    baskets.data[:] = 1  # A product counts once per order, even if it were listed twice.
    return (baskets.T @ baskets).tocsr(), np.bincount(
        baskets.indices, minlength=len(products)), len(orders)


def product_pairs(items: pd.DataFrame, min_orders: int = MIN_PAIR_ORDERS) -> pd.DataFrame:
    """Return every pair found together in at least `min_orders` orders, highest lift first.

    Support is the share of orders with both products. Confidence from a to b is the share of
    orders with a that also have b. Lift is the support divided by the support expected if the
    two were independent. Products in fewer orders than `min_orders` cannot form such a pair, so
    leaving them out first loses nothing and limits memory.
    """
    products, counts = np.unique(items["product_id"].to_numpy(), return_counts=True)
    products = products[counts >= min_orders]
    if not len(products):
        return _measure(pd.DataFrame({"product_a": [], "product_b": [], "orders_both": [],
                                      "orders_a": [], "orders_b": []}, dtype="int64"), 1)
    together, single, orders = _pair_counts(items, products)
    together = sparse.triu(together, k=1).tocoo()
    kept = together.data >= min_orders
    first, second = together.row[kept], together.col[kept]
    table = pd.DataFrame({
        "product_a": products[first], "product_b": products[second],
        "orders_both": together.data[kept].astype("int64"),
        "orders_a": single[first], "orders_b": single[second],
    })
    return _measure(table, orders).sort_values(
        ["lift", "product_a", "product_b"], ascending=[False, True, True], ignore_index=True)


def _measure(table: pd.DataFrame, orders: int) -> pd.DataFrame:
    table["support"] = table["orders_both"] / orders
    table["confidence_a_to_b"] = table["orders_both"] / table["orders_a"]
    table["confidence_b_to_a"] = table["orders_both"] / table["orders_b"]
    table["lift"] = table["orders_both"] * orders / (
        table["orders_a"].astype("float64") * table["orders_b"])
    return table


def check_pairs(pairs: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Measure the same pairs in other orders and say whether the association holds there.

    `confirmed` needs a lift above 1 even at the lower end of an approximate 95% interval, which
    treats the number of orders with both products as a Poisson count.
    """
    if pairs.empty:
        return pairs.assign(check_orders_both=0, check_lift=0.0, check="")
    products = np.unique(pairs[["product_a", "product_b"]].to_numpy())
    together, single, orders = _pair_counts(items, products)
    first, second = (np.searchsorted(products, pairs[name]) for name in ("product_a", "product_b"))
    both = np.asarray(together[first, second]).ravel().astype("float64")
    independent = single[first].astype("float64") * single[second] / orders
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(independent > 0, both / independent, np.nan)
        lower = lift * np.exp(-1.96 / np.sqrt(both))
    result = np.select([
        pairs["lift"] <= 1,
        pairs["support"] * orders < MIN_EXPECTED_CHECK,
        lower > 1,
        lift > 1,
    ], ["no positive association", "too few orders", "confirmed", "same direction"],
        "not confirmed")
    return pairs.assign(check_orders_both=both.astype("int64"), check_lift=lift, check=result)


def name_pairs(pairs: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Add product names and whether both products come from the same aisle, if that is known."""
    products = products.set_index("product_id")
    named = pairs.copy()
    for position, side in enumerate(("a", "b")):
        ids = pairs[f"product_{side}"]
        named.insert(position * 2 + 1, f"name_{side}", ids.map(products["product_name"]))
    aisle = products["aisle"].where(products["aisle"] != "missing")
    first, second = pairs["product_a"].map(aisle), pairs["product_b"].map(aisle)
    named["same_aisle"] = (first == second).astype("boolean").where(first.notna() & second.notna())
    return named


def reorder_rates(items: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Return the share of each product's order items that the same user had ordered before."""
    counts = items.groupby("product_id")["reordered"].agg(["size", "sum"])
    counts.columns = ["items", "reordered_items"]
    table = products[["product_id", "product_name", "aisle", "department"]].merge(
        counts.reset_index(), on="product_id")
    # The first item of each user is not a reorder, so these count the product's users.
    table["users"] = table["items"] - table["reordered_items"]
    table["reorder_rate"] = table["reordered_items"] / table["items"]
    return table.sort_values(
        ["reorder_rate", "product_id"], ascending=[False, True], ignore_index=True)


def reorder_rates_by(rates: pd.DataFrame, group: str) -> pd.DataFrame:
    table = rates.groupby(group).agg(
        products=("product_id", "size"), items=("items", "sum"),
        reordered_items=("reordered_items", "sum")).reset_index()
    table["reorder_rate"] = table["reordered_items"] / table["items"]
    return table.sort_values(["reorder_rate", group], ascending=[False, True], ignore_index=True)


def basket_sizes(items: pd.DataFrame) -> pd.Series:
    """Return the number of different products in each order."""
    return items.groupby("order_id").size().rename("products")


def size_distribution(sizes: pd.Series) -> pd.DataFrame:
    labels = ["1", "2-5", "6-10", "11-20", "21-30", "Over 30"]
    groups = pd.cut(sizes, [0, 1, 5, 10, 20, 30, np.inf], labels=labels)
    table = groups.value_counts().reindex(labels).rename_axis("products").reset_index(name="orders")
    return table.assign(share_of_orders=table["orders"] / len(sizes))


def days_distribution(orders: pd.DataFrame) -> pd.DataFrame:
    """Count orders by days since the user's previous order. The last value is 30 or more."""
    days = orders["days_since_prior_order"].dropna().astype("int64")
    counts = days.value_counts().reindex(range(DAYS_CAP + 1), fill_value=0)
    table = counts.rename_axis("days").reset_index(name="orders")
    table["days"] = [str(day) if day < DAYS_CAP else f"{DAYS_CAP} or more" for day in table["days"]]
    return table.assign(share_of_orders=table["orders"] / max(len(days), 1))
