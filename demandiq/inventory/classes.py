"""ABC classes by revenue and XYZ classes by the variation of weekly demand."""

import numpy as np
import pandas as pd

DAYS = 364  # 52 whole weeks, so that every season counts once.
A_SHARE, B_SHARE = 0.80, 0.95  # Shares of revenue that the A, and the A and B products reach.
X_LIMIT, Y_LIMIT = 0.5, 1.0  # Highest coefficient of variation of X and of Y products.
MIN_WEEKS = 13
NEW, NO_SALES = "New", "No sales"
ABC, XYZ = ["A", "B", "C"], ["X", "Y", "Z", NEW, NO_SALES]


def classify(sales: pd.DataFrame, last_date: pd.Timestamp) -> pd.DataFrame:
    """Return the revenue, weekly demand and classes of every product on sale on `last_date`.

    Only days on which the product was listed count. A product with fewer than 13 complete weeks
    has no reliable variation yet and is "New"; its ABC class rests on the weeks it has. One
    without sales is "No sales" and always C. Days with a missing price add no revenue.
    """
    sales = sales[
        (sales["date"] > last_date - pd.Timedelta(days=DAYS)) & (sales["date"] <= last_date)
        & sales["is_listed"]]
    week = (last_date - sales["date"]).dt.days // 7
    product = sales["product_id"].astype(str)
    table = pd.DataFrame({
        "revenue": (sales["units_sold"] * sales["price"]).groupby(product).sum(),
        "units": sales["units_sold"].groupby(product).sum()})
    weekly = sales["units_sold"].groupby([product, week]).agg(["sum", "size"])
    weekly = weekly.loc[weekly["size"] == 7, "sum"].groupby(level=0)
    table["weeks"] = weekly.size().reindex(table.index, fill_value=0)
    table["weekly_mean"] = weekly.mean()
    table["weekly_std"] = weekly.std()
    table["variation"] = table["weekly_std"] / table["weekly_mean"].where(table["weekly_mean"] > 0)
    return table.assign(abc=abc_classes(table["revenue"]), xyz=xyz_classes(table))


def abc_classes(revenue: pd.Series) -> pd.Series:
    """A product is A if the products above it hold less than 80% of revenue, then B until 95%."""
    ordered = revenue.rename_axis("product").reset_index(name="revenue").sort_values(
        ["revenue", "product"], ascending=[False, True])
    total = ordered["revenue"].sum()
    # Rounded, so that a share of exactly 80% is not missed by a floating-point error.
    above = ((ordered["revenue"].cumsum() - ordered["revenue"]) / (total or 1)).round(12)
    classes = np.select(
        [ordered["revenue"] <= 0, above < A_SHARE, above < B_SHARE], ["C", "A", "B"], "C")
    return pd.Series(classes, index=ordered["product"].to_numpy()).reindex(revenue.index)


def xyz_classes(table: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select(
        [table["units"] <= 0, table["weeks"] < MIN_WEEKS, table["variation"] <= X_LIMIT,
         table["variation"] <= Y_LIMIT], [NO_SALES, NEW, "X", "Y"], "Z"), index=table.index)


def combine(table: pd.DataFrame) -> pd.DataFrame:
    """Products, revenue and share of revenue for each pair of classes."""
    pairs = pd.MultiIndex.from_product([ABC, XYZ], names=["abc", "xyz"])
    combined = table.groupby(["abc", "xyz"]).agg(
        products=("revenue", "size"), revenue=("revenue", "sum")).reindex(pairs, fill_value=0)
    combined["share_of_products"] = combined["products"] / max(len(table), 1)
    combined["share_of_revenue"] = combined["revenue"] / (combined["revenue"].sum() or 1)
    return combined.reset_index()
