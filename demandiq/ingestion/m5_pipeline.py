"""Convert an M5 store to Parquet and prove that the result matches the raw files."""

import csv
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError, ReconciliationError
from demandiq.ingestion.base import csv_errors
from demandiq.ingestion.m5 import CALENDAR_FILE, PRICES_FILE, SALES_FILE, M5Adapter
from demandiq.validation.report import QualityReport, Reconciliation
from demandiq.validation.schema import KEY


def ingest_store(settings: Settings, store: str) -> tuple[Path, QualityReport]:
    """Save one store as Parquet with its quality report.

    The previous output is replaced only after the new file has been reconciled.
    """
    adapter = M5Adapter(settings.m5_dir, store)
    data = adapter.load()
    output = settings.processed_dir / f"{adapter.name}.parquet"
    partial = output.with_suffix(".partial")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        data.frame.to_parquet(partial, index=False, compression="zstd")
        results = reconcile(raw_totals(settings.m5_dir, store), output_totals(partial))
        report = replace(data.report, reconciliation=results)
        report.write(settings.processed_dir)
        failed = [item for item in results if not item.matches]
        if failed:
            details = "\n".join(
                f"  - {item.name}: raw {item.raw}, output {item.output}" for item in failed
            )
            raise ReconciliationError(
                f"Store {store} does not match the raw M5 files; {output} was not updated:\n"
                f"{details}"
            )
        partial.replace(output)
    except OSError as exc:
        raise DatasetError(f"Cannot write {output}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    return output, report


def reconcile(raw: dict, output: dict) -> tuple[Reconciliation, ...]:
    def matches(name):
        if isinstance(raw[name], float):
            return math.isclose(raw[name], output[name], rel_tol=1e-9)
        return raw[name] == output[name]

    return tuple(Reconciliation(name, raw[name], output[name], matches(name)) for name in raw)


def raw_totals(directory: Path, store: str) -> dict:
    """Calculate the expected totals directly from the raw files.

    This deliberately shares no code with M5Adapter, so that a mistake in the conversion
    cannot hide itself.
    """
    path = directory / CALENDAR_FILE
    with csv_errors(path), path.open(encoding="utf-8-sig", newline="") as file:
        calendar = {row["d"]: (row["date"], row["wm_yr_wk"]) for row in csv.DictReader(file)}

    products = Counter()
    units = 0
    path = directory / SALES_FILE
    with csv_errors(path), path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        item, store_column = header.index("item_id"), header.index("store_id")
        day_positions = [i for i, name in enumerate(header) if name.startswith("d_")]
        days = [header[i] for i in day_positions]
        for row in reader:
            if row and row[store_column] == store:
                products[row[item]] += 1
                units += sum(float(row[i]) for i in day_positions)

    dates = [calendar[day][0] for day in days]
    week_days = Counter(calendar[day][1] for day in days)
    first_priced_date = {}
    first_date_of_week = defaultdict(lambda: "9999-12-31")
    for day in days:
        date, week = calendar[day]
        first_date_of_week[week] = min(first_date_of_week[week], date)

    priced_rows, price_sum = 0, 0.0
    path = directory / PRICES_FILE
    with csv_errors(path), path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        store_column, item, week_column, price = (
            header.index(name) for name in ("store_id", "item_id", "wm_yr_wk", "sell_price")
        )
        for row in reader:
            if not row or row[store_column] != store or not row[price]:
                continue
            product, week = row[item], row[week_column]
            if product not in products or week not in week_days:
                continue
            priced_rows += week_days[week]
            price_sum += week_days[week] * float(row[price])
            date = first_date_of_week[week]
            first_priced_date[product] = min(first_priced_date.get(product, date), date)

    row_count = sum(products.values()) * len(days)
    listed_rows = sum(
        sum(date >= first for date in dates) for first in first_priced_date.values()
    )
    return {
        "Products": len(products),
        "Rows": row_count,
        "First date": min(dates),
        "Last date": max(dates),
        "Units sold": int(units) if units == int(units) else units,
        "Duplicate rows": (sum(products.values()) - len(products)) * len(days),
        "Rows without a price": row_count - priced_rows,
        "Rows before the first price": row_count - listed_rows,
        "Rows without a price after the first price": listed_rows - priced_rows,
        "Sum of daily prices": round(price_sum, 2),
    }


def output_totals(path: Path) -> dict:
    """Calculate the same totals from the saved Parquet file."""
    frame = pd.read_parquet(path, columns=[*KEY, "units_sold", "price", "is_listed"])
    units = float(frame["units_sold"].sum())
    no_price = frame["price"].isna()
    return {
        "Products": int(frame["product_id"].nunique()),
        "Rows": len(frame),
        "First date": frame["date"].min().date().isoformat(),
        "Last date": frame["date"].max().date().isoformat(),
        "Units sold": int(units) if units == int(units) else units,
        "Duplicate rows": int(frame.duplicated(KEY).sum()),
        "Rows without a price": int(no_price.sum()),
        "Rows before the first price": int((~frame["is_listed"]).sum()),
        "Rows without a price after the first price": int((no_price & frame["is_listed"]).sum()),
        "Sum of daily prices": round(float(frame["price"].sum()), 2),
    }
