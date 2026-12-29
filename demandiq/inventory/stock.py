"""Current stock and stock on order: reading a CSV file, and making a simulated one.

M5 records no stock. Every row therefore states its `source`, "actual" or "simulated", and the
reports repeat it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError, DataValidationError
from demandiq.ingestion.base import read_csv, read_table
from demandiq.storage import replacing
from demandiq.validation.schema import Column, TableFormat

ACTUAL, SIMULATED = "actual", "simulated"
STOCK = TableFormat("current stock", (
    Column("store_id", "text", True),
    Column("product_id", "text", True),
    Column("stock_date", "date", True),
    Column("on_hand", "integer", True),
    Column("on_order", "integer", True),
    Column("source", "text", True, choices=(ACTUAL, SIMULATED)),
), ("store_id", "product_id"))
SEED = 42


def stock_path(settings: Settings, store: str) -> Path:
    return settings.stock_path or settings.data_dir / "raw" / "inventory" / f"stock_{store}.csv"


def load_stock(path: Path, store: str, products: pd.Series, date: pd.Timestamp) -> pd.DataFrame:
    """Return the stock of the store at the end of `date`, one row per product, indexed by product.

    Products without a row are left out; a file must not contain products that are not forecast.
    """
    if not path.is_file():
        raise DatasetError(
            f"Stock file not found: {path}. Provide one with the columns {', '.join(STOCK.names)}, or "
            "run `python -m demandiq sample-stock` for simulated data")
    stock = read_table(path, STOCK, {name: name for name in STOCK.names})
    stock = stock[stock["store_id"] == store]
    if stock.empty:
        raise DataValidationError(f"{path} has no rows for store {store}")
    wrong = stock["stock_date"] != date
    if wrong.any():
        raise DataValidationError(
            f"{path} has {int(wrong.sum())} row(s) with a stock_date other than {date:%Y-%m-%d}, the "
            "last day of sales before the forecast")
    unknown = sorted(set(stock["product_id"]) - set(products))
    if unknown:
        raise DataValidationError(
            f"{path} has {len(unknown)} product(s) without a forecast: {', '.join(unknown[:5])}")
    sources = stock["source"].unique()
    if len(sources) > 1:
        raise DataValidationError(f"{path} mixes actual and simulated stock for store {store}")
    return stock.set_index("product_id")[["on_hand", "on_order", "source"]].astype(
        {"on_hand": "int64", "on_order": "int64", "source": str})


def simulate_stock(
    daily_sales: pd.Series, store: str, date: pd.Timestamp, seed: int = SEED
) -> pd.DataFrame:
    """Make up stock from each product's recent mean daily sales. These are not real stock levels.

    On-hand stock covers a random number of days, half of them between about 16 and 48. One
    product in twenty has none. A third of the products have about a week of sales on order.
    """
    random = np.random.default_rng(seed)
    daily = daily_sales.sort_index()
    cover = random.lognormal(np.log(28), 0.8, len(daily)) * (random.random(len(daily)) >= 0.05)
    ordered = random.random(len(daily)) < 1 / 3
    return pd.DataFrame({
        "store_id": store, "product_id": daily.index.astype(str), "stock_date": f"{date:%Y-%m-%d}",
        "on_hand": np.rint(daily.to_numpy() * cover).astype(int),
        "on_order": np.where(ordered, np.ceil(daily.to_numpy() * 7), 0).astype(int),
        "source": SIMULATED})


def write_sample(path: Path, stock: pd.DataFrame) -> None:
    """Save simulated stock, but never over a file that may hold actual stock."""
    if path.is_file():
        existing = read_csv(path)
        if "source" not in existing or not (existing["source"] == SIMULATED).all():
            raise DatasetError(f"{path} is not simulated data, so it was not replaced")
    with replacing(path) as partial:
        stock.to_csv(partial, index=False)
