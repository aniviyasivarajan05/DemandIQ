"""Adapter for one store of the M5 Forecasting dataset."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.errors import DatasetError
from demandiq.ingestion.base import (
    DatasetAdapter, csv_errors, read_csv, read_header, require_columns,
)

logger = logging.getLogger(__name__)

# sales_train_validation.csv holds the same sales without the last 28 days, so it is not used.
SALES_FILE = "sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"

PRODUCT_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_COLUMNS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
PRICE_COLUMNS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]


class M5Adapter(DatasetAdapter):
    """Converts one store to one row per product and date.

    `is_listed` is False before a product's first price. Those rows have zero units because
    the product was not yet on sale, so they must not be treated as zero demand. `snap` tells
    whether SNAP purchases were allowed that day in the store's state. M5 does not record
    promotions, so that column stays empty.
    """

    extra_columns = ("department", "state", *EVENT_COLUMNS, "snap", "is_listed")

    def __init__(self, path: Path, store: str):
        super().__init__(path)
        self.store = store
        self.name = f"m5_{store}"

    def read(self) -> pd.DataFrame:
        for name in (SALES_FILE, CALENDAR_FILE, PRICES_FILE):
            if not (self.path / name).is_file():
                raise DatasetError(f"M5 file not found: {self.path / name}")

        sales, days = self._read_sales()
        states = sales["state_id"].unique()
        if len(states) != 1:
            raise DatasetError(f"{SALES_FILE} lists store {self.store} in several states")
        calendar = self._read_calendar(days, f"snap_{states[0]}")
        prices = self._read_prices(sales["item_id"], calendar["wm_yr_wk"])

        # Rows are ordered by product and then date, matching the flattened matrices.
        products, dates = len(sales), len(days)

        def per_product(name):
            return pd.Series(sales[name].astype("category").array.repeat(dates))

        def per_date(values):
            codes, categories = pd.factorize(values)
            return pd.Series(pd.Categorical.from_codes(np.tile(codes, products), categories))

        frame = {
            "date": np.tile(calendar["date"].to_numpy(), products),
            "store_id": per_product("store_id"),
            "product_id": per_product("item_id"),
            "units_sold": sales[days].to_numpy().ravel(),
            "price": prices.ravel(),
            "category": per_product("cat_id"),
            "department": per_product("dept_id"),
            "state": per_product("state_id"),
            **{name: per_date(calendar[name]) for name in EVENT_COLUMNS},
            "snap": np.tile(calendar["snap"].to_numpy(), products),
            "is_listed": np.logical_or.accumulate(~np.isnan(prices), axis=1).ravel(),
        }
        return pd.DataFrame(frame)

    def read_future(self, sales: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Return the rows of the days after `sales`, with events, SNAP days and prices.

        M5 publishes its calendar and prices beyond its last sales. Units are missing. `sales` are
        the converted rows of the store; the result has the same columns that vary by day.
        """
        last = sales[sales["date"] == sales["date"].max()].reset_index(drop=True)
        start = last["date"].iloc[0] + pd.Timedelta(days=1)
        dates = pd.date_range(start, periods=horizon).strftime("%Y-%m-%d")
        for name in (CALENDAR_FILE, PRICES_FILE):
            if not (self.path / name).is_file():
                raise DatasetError(f"M5 file not found: {self.path / name}")
        listed = read_csv(self.path / CALENDAR_FILE)
        require_columns(self.path / CALENDAR_FILE, listed.columns, ["d", "date"])
        days = listed.loc[listed["date"].isin(dates), "d"].tolist()
        if len(days) != horizon:
            raise DatasetError(
                f"{self.path / CALENDAR_FILE} covers {len(days)} of the {horizon} days to forecast, "
                f"{dates[0]} to {dates[-1]}")
        calendar = self._read_calendar(days, f"snap_{last['state'].iloc[0]}")
        prices = self._read_prices(last["product_id"].astype(str), calendar["wm_yr_wk"])
        count = len(last)
        future = last.loc[last.index.repeat(horizon)].reset_index(drop=True)
        future["date"] = np.tile(calendar["date"].to_numpy(), count)
        future["price"] = prices.ravel()
        future["snap"] = np.tile(calendar["snap"].to_numpy(), count)
        for name in EVENT_COLUMNS:
            future[name] = np.tile(calendar[name].to_numpy(dtype=object), count)
        return future.assign(units_sold=np.nan)

    def _read_sales(self) -> tuple[pd.DataFrame, list[str]]:
        """Return the store's wide sales rows and the names of the daily columns."""
        path = self.path / SALES_FILE
        header = read_header(path)
        require_columns(path, header, PRODUCT_COLUMNS)
        days = [name for name in header if name.startswith("d_")]
        if not days:
            raise DatasetError(f"{path} has no daily sales columns (d_1, d_2, ...)")
        rows, stores = _read_store_rows(path, self.store, PRODUCT_COLUMNS + days, 2_000)
        if rows.empty:
            raise DatasetError(
                f"Store {self.store!r} is not in {path}. "
                f"Set DEMANDIQ_M5_STORES to any of: {', '.join(sorted(stores)) or 'none found'}"
            )
        return rows, days

    def _read_calendar(self, days: list[str], snap_column: str) -> pd.DataFrame:
        """Return one row per daily sales column, in the same order."""
        path = self.path / CALENDAR_FILE
        calendar = read_csv(path)
        require_columns(
            path, calendar.columns, ["d", "date", "wm_yr_wk", *EVENT_COLUMNS, snap_column])
        if calendar["d"].duplicated().any():
            raise DatasetError(f"{path} lists a day more than once in column d")
        known = set(calendar["d"])
        absent = [day for day in days if day not in known]
        if absent:
            raise DatasetError(
                f"{path} has no entry for {len(absent)} day(s) in {SALES_FILE}: "
                f"{', '.join(absent[:5])}"
            )
        calendar = calendar.set_index("d").loc[days].reset_index()

        dates = pd.to_datetime(calendar["date"], format="%Y-%m-%d", errors="coerce")
        if dates.isna().any() or (dates.diff().iloc[1:] != pd.Timedelta(days=1)).any():
            raise DatasetError(f"{path} dates must be consecutive and written as YYYY-MM-DD")
        if not calendar[snap_column].isin(["0", "1"]).all():
            raise DatasetError(f"{path} column {snap_column} must contain only 0 and 1")
        calendar["date"] = dates
        calendar["snap"] = calendar[snap_column] == "1"
        calendar[EVENT_COLUMNS] = calendar[EVENT_COLUMNS].replace("", pd.NA)
        return calendar

    def _read_prices(self, products: pd.Series, weeks: pd.Series) -> np.ndarray:
        """Return a product by date matrix of weekly prices, NaN where none is recorded."""
        path = self.path / PRICES_FILE
        require_columns(path, read_header(path), PRICE_COLUMNS)
        prices, _ = _read_store_rows(path, self.store, PRICE_COLUMNS, 1_000_000)
        numbers = pd.to_numeric(prices["sell_price"], errors="coerce").astype("float64")
        invalid = numbers.isna() & prices["sell_price"].notna()
        if invalid.any():
            raise DatasetError(
                f"{path} has {int(invalid.sum())} price(s) for {self.store} that are not numbers"
            )
        prices["sell_price"] = numbers
        prices["wm_yr_wk"] = prices["wm_yr_wk"].astype("string")
        repeated = int(prices.duplicated(["item_id", "wm_yr_wk"]).sum())
        if repeated:
            raise DatasetError(
                f"{path} has {repeated} repeated product and week price(s) for {self.store}"
            )
        unknown = ~prices["item_id"].isin(products)
        if unknown.any():
            logger.warning(
                "%d price rows for %s were not used: their products are not in %s",
                unknown.sum(), self.store, SALES_FILE,
            )
        matrix = prices.pivot(index="item_id", columns="wm_yr_wk", values="sell_price")
        return matrix.reindex(index=products, columns=weeks.unique())[weeks].to_numpy("float64")


def _read_store_rows(
    path: Path, store: str, columns: list[str], chunk_rows: int
) -> tuple[pd.DataFrame, set[str]]:
    """Read a large file in chunks, keeping one store. Also return every store seen."""
    kept, stores = [], set()
    with csv_errors(path):
        # No usecols: with it, pandas would accept rows that have too many fields.
        with pd.read_csv(
            path, chunksize=chunk_rows, index_col=False, encoding="utf-8-sig", low_memory=False
        ) as chunks:
            for chunk in chunks:
                stores.update(chunk["store_id"].dropna().astype(str).unique())
                kept.append(chunk.loc[chunk["store_id"] == store, columns])
    return pd.concat(kept, ignore_index=True), stores
