"""Adapter for the Rossmann store sales dataset."""

import pandas as pd

from demandiq.errors import DatasetError
from demandiq.ingestion.base import (
    DatasetAdapter, Details, read_csv, read_table, require_columns,
)
from demandiq.validation.checks import row_issue
from demandiq.validation.schema import Column, TableFormat

SALES_FILE = "train.csv"  # test.csv has no sales, so it is not used.
STORES_FILE = "store.csv"

SALES_COLUMNS = {
    "Date": "date", "Store": "store_id", "Sales": "revenue", "Customers": "customers",
    "Open": "is_open", "Promo": "promotion", "StateHoliday": "state_holiday",
    "SchoolHoliday": "school_holiday",
}
STATE_HOLIDAYS = {"0": "none", "a": "public", "b": "easter", "c": "christmas"}
STORE_COLUMNS = {
    "Store": "store_id", "StoreType": "store_type", "Assortment": "assortment",
    "CompetitionDistance": "competition_distance",
    "CompetitionOpenSinceMonth": "competition_since_month",
    "CompetitionOpenSinceYear": "competition_since_year",
    "Promo2": "long_promotion", "Promo2SinceWeek": "long_promotion_since_week",
    "Promo2SinceYear": "long_promotion_since_year",
    "PromoInterval": "long_promotion_months",
}
STORE_DETAILS = (
    Column("store_type", "text", True, choices=("a", "b", "c", "d")),
    Column("assortment", "text", True, choices=("a", "b", "c")),
    Column("competition_distance", "number", False),
    Column("competition_since_month", "integer", False, maximum=12),
    Column("competition_since_year", "integer", False),
    Column("long_promotion", "boolean", True),
    # Empty for stores that do not take part in the long promotion.
    Column("long_promotion_since_week", "integer", False, maximum=53, sparse=True),
    Column("long_promotion_since_year", "integer", False, sparse=True),
    Column("long_promotion_months", "text", False, sparse=True),
)
STORES = TableFormat("stores", (Column("store_id", "text", True), *STORE_DETAILS), ("store_id",))


class RossmannAdapter(DatasetAdapter):
    """Converts sales to one row of revenue per store and date.

    The amounts are called `revenue`, and there is no `units_sold` column, so that they cannot
    be mistaken for unit demand.
    """

    name = "rossmann"
    format = TableFormat("daily store revenue", (
        Column("date", "date", True),
        Column("store_id", "text", True),
        Column("revenue", "number", True),
        Column("customers", "integer", True),
        Column("is_open", "boolean", True),
        Column("promotion", "boolean", True),
        Column("state_holiday", "text", True, choices=tuple(STATE_HOLIDAYS.values())),
        Column("school_holiday", "boolean", True),
        *STORE_DETAILS,
    ), ("date", "store_id"))
    limits = (
        "revenue is money (the source does not name the currency), not units. Never use it as "
        "unit demand or for stock levels.",
        "Rows with is_open false are closed days. Their zero revenue is not zero demand.",
        "customers is known only after the day, so do not use it as a known future input.",
        "Missing store-days are not filled.",
        "long_promotion says that a store takes part, from the given week and year and in the "
        "listed months. It does not say that the promotion was running on the date of the row.",
    )

    def read(self) -> pd.DataFrame:
        path = self.path / SALES_FILE
        sales = read_csv(path)
        require_columns(path, sales.columns, list(SALES_COLUMNS))
        sales = sales[list(SALES_COLUMNS)].rename(columns=SALES_COLUMNS)
        # Unknown codes are left as they are, so validation reports them.
        sales["state_holiday"] = sales["state_holiday"].replace(STATE_HOLIDAYS)

        stores = read_table(self.path / STORES_FILE, STORES, STORE_COLUMNS)
        unknown = sorted(set(sales["store_id"].str.strip()) - set(stores["store_id"]) - {""})
        if unknown:
            raise DatasetError(
                f"{self.path / STORES_FILE} has no entry for {len(unknown)} store(s) in "
                f"{SALES_FILE}: {', '.join(unknown[:5])}")
        return sales.merge(stores, on="store_id", how="left")

    def add_details(self, frame: pd.DataFrame) -> Details:
        is_open = frame["is_open"].astype(bool)
        no_revenue = frame["revenue"] == 0
        dates = pd.date_range(frame["date"].min(), frame["date"].max())
        per_store = frame.groupby("store_id").size()
        incomplete = per_store[per_store < len(dates)]
        return Details(frame, issues=(
            row_issue("closed_with_revenue", "warning", "revenue", ~is_open & ~no_revenue,
                      "The store is closed but has revenue"),
            row_issue("open_without_revenue", "warning", "revenue", is_open & no_revenue,
                      "The store is open but has no revenue"),
        ), figures={
            "Closed store-days": int((~is_open).sum()),
            "Promotion store-days": int(frame["promotion"].sum()),
            "Stores with missing days": len(incomplete),
            "Missing store-days": int((len(dates) - incomplete).sum()),
        })
