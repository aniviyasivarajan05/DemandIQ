"""Adapter for the Corporacion Favorita store sales dataset."""

import logging

import pandas as pd

from demandiq.errors import DatasetError
from demandiq.ingestion.base import (
    DatasetAdapter, Details, read_csv, read_table, require_columns,
)
from demandiq.validation.schema import COLUMNS, KEY, Column, TableFormat

logger = logging.getLogger(__name__)

SALES_FILE = "train.csv"  # test.csv has no sales, so it is not used.
STORES_FILE = "stores.csv"
HOLIDAYS_FILE = "holidays_events.csv"
TRANSACTIONS_FILE = "transactions.csv"

SALES_COLUMNS = {
    "date": "date", "store_nbr": "store_id", "family": "product_id", "sales": "units_sold",
    "onpromotion": "promoted_items",
}
STORE_COLUMNS = {
    "store_nbr": "store_id", "city": "city", "state": "state", "type": "store_type",
    "cluster": "store_cluster",
}
STORES = TableFormat(
    "stores", tuple(Column(name, "text", True) for name in STORE_COLUMNS.values()), ("store_id",))
TRANSACTIONS = TableFormat("transactions", (
    Column("date", "date", True), Column("store_id", "text", True),
    Column("transactions", "integer", True),
), ("date", "store_id"))
# Several holidays may share a date and place, so the table has no key.
HOLIDAYS = TableFormat("holidays", (
    Column("date", "date", True),
    Column("type", "text", True, choices=(
        "Holiday", "Transfer", "Additional", "Bridge", "Work Day", "Event")),
    Column("locale", "text", True, choices=("Local", "Regional", "National")),
    Column("locale_name", "text", True),
    Column("description", "text", True),
    Column("transferred", "boolean", True),
), ())


class FavoritaAdapter(DatasetAdapter):
    """Converts sales to one row per product family, store and date.

    `product_id` holds the family. The source counts promoted items, so that count is kept in
    `promoted_items` and the yes/no `promotion` column stays empty. `transactions` belongs to
    the whole store and is repeated for every family.
    """

    name = "favorita"
    format = TableFormat("daily sales", (
        *COLUMNS,
        Column("promoted_items", "integer", True),
        Column("city", "text", True),
        Column("state", "text", True),
        Column("store_type", "text", True),
        Column("store_cluster", "text", True),
        Column("transactions", "integer", False),
        Column("is_holiday", "boolean", True),
        Column("holiday_name", "text", False, sparse=True),
        Column("event_name", "text", False, sparse=True),
        Column("is_makeup_workday", "boolean", True),
        Column("transferred_holiday", "text", False, sparse=True),
    ), tuple(KEY))
    limits = (
        "product_id is a product family, not a single product. units_sold may be fractional "
        "(for example kilograms), so do not round it.",
        "promoted_items counts promoted items in the family. It is not a yes/no flag.",
        "There are no prices, so revenue and price effects cannot be calculated.",
        "transactions is a store total repeated for every family. Never sum it across families, "
        "and do not use it as a known future input.",
        "Zero units may mean that a store was closed or not yet open, not that demand was zero.",
        "Rows are missing for 25 December, when no sales are recorded.",
    )

    def read(self) -> pd.DataFrame:
        path = self.path / SALES_FILE
        sales = read_csv(path)
        require_columns(path, sales.columns, list(SALES_COLUMNS))
        sales = sales[list(SALES_COLUMNS)].rename(columns=SALES_COLUMNS)

        stores = read_table(self.path / STORES_FILE, STORES, STORE_COLUMNS)
        unknown = sorted(set(sales["store_id"].str.strip()) - set(stores["store_id"]) - {""})
        if unknown:
            raise DatasetError(
                f"{self.path / STORES_FILE} has no entry for {len(unknown)} store(s) in "
                f"{SALES_FILE}: {', '.join(unknown[:5])}")

        # Dates are joined as text, so an invalid one stays visible to validation.
        days = sales[["date", "store_id"]].drop_duplicates()
        days = days.merge(stores, on="store_id", how="left")
        days = days.merge(self._read_transactions(), on=["date", "store_id"], how="left")
        days = self._add_holidays(days)
        return sales.merge(days, on=["date", "store_id"], how="left")

    def add_details(self, frame: pd.DataFrame) -> Details:
        store_days = frame.groupby(["date", "store_id"], observed=True).agg(
            units=("units_sold", "sum"), transactions=("transactions", "first"))
        no_count = store_days["transactions"].isna()
        never_sold = frame.groupby(["store_id", "product_id"])["units_sold"].sum() == 0
        calendar = pd.date_range(frame["date"].min(), frame["date"].max())
        absent = calendar.difference(frame["date"].unique())
        return Details(frame, figures={
            "Rows with fractional units": int((frame["units_sold"] % 1 != 0).sum()),
            "Rows with promoted items": int((frame["promoted_items"] > 0).sum()),
            "Store-days with sales but no transaction count": int(
                (no_count & (store_days["units"] > 0)).sum()),
            "Store-days without sales or transactions (closed or not yet open)": int(
                (no_count & (store_days["units"] == 0)).sum()),
            "Store and family pairs that never sold": int(never_sold.sum()),
            "Dates without any rows": ", ".join(
                date.date().isoformat() for date in absent[:10]) or "none",
        })

    def _read_transactions(self) -> pd.DataFrame:
        columns = {"date": "date", "store_nbr": "store_id", "transactions": "transactions"}
        table = read_table(self.path / TRANSACTIONS_FILE, TRANSACTIONS, columns)
        table["date"] = table["date"].dt.strftime("%Y-%m-%d").astype("string")
        return table

    def _add_holidays(self, days: pd.DataFrame) -> pd.DataFrame:
        """Add the holidays and events that apply to each store's city, state or country."""
        path = self.path / HOLIDAYS_FILE
        names = [column.name for column in HOLIDAYS.columns]
        holidays = read_table(path, HOLIDAYS, dict(zip(names, names)))
        holidays["date"] = holidays["date"].dt.strftime("%Y-%m-%d").astype("string")

        places = {"Local": "city", "Regional": "state"}
        found = [days.merge(holidays[holidays["locale"] == "National"], on="date")]
        for locale, column in places.items():
            local = holidays[holidays["locale"] == locale]
            unmatched = sorted(set(local["locale_name"]) - set(days[column]))
            if unmatched:
                logger.warning("%s: no store is in %s, so %s holidays there are not used",
                               path.name, ", ".join(unmatched), locale.lower())
            found.append(days.merge(
                local, left_on=["date", column], right_on=["date", "locale_name"]))
        found = pd.concat(found, ignore_index=True)

        moved = found["transferred"].astype(bool)  # Worked as a normal day.
        workday = found["type"] == "Work Day"
        event = found["type"] == "Event"
        for name, mask in (
            ("holiday_name", ~(moved | workday | event)),
            ("event_name", event),
            ("transferred_holiday", moved),
            ("makeup", workday),
        ):
            text = found[mask].groupby(["date", "store_id"])["description"].agg(
                lambda values: "; ".join(dict.fromkeys(values)))
            days = days.merge(
                text.rename(name).astype("string").reset_index(),
                on=["date", "store_id"], how="left")
        days["is_holiday"] = days["holiday_name"].notna()
        days["is_makeup_workday"] = days.pop("makeup").notna()
        return days
