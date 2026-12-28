"""Totals calculated separately from the raw files and from the saved Parquet files.

This deliberately shares no code with the adapters, so that a mistake in a conversion cannot
hide itself. Both functions for a dataset return the same names.
"""

import csv
import datetime
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import openpyxl
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from demandiq.ingestion.base import csv_errors


def _rows(path: Path, *names: str) -> Iterator[tuple[str, ...]]:
    with csv_errors(path), path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        positions = [header.index(name) for name in names]
        for row in reader:
            if row:
                yield tuple([row[position] for position in positions])


def favorita_raw(path: Path) -> dict:
    counts = {(date, store): int(count) for date, store, count in _rows(
        path / "transactions.csv", "date", "store_nbr", "transactions")}
    days_off = {"National": set(), "Regional": set(), "Local": set()}
    for date, kind, locale, place, moved in _rows(
            path / "holidays_events.csv", "date", "type", "locale", "locale_name", "transferred"):
        if kind in ("Holiday", "Transfer", "Additional", "Bridge") and moved != "True":
            days_off[locale].add((date, "" if locale == "National" else place))
    places = {store: (city, state) for store, city, state in _rows(
        path / "stores.csv", "store_nbr", "city", "state")}

    keys, families, store_days = set(), set(), set()
    rows = promoted = without_count = holidays = 0
    units, dates = 0.0, set()
    for date, store, family, sales, promotions in _rows(
            path / "train.csv", "date", "store_nbr", "family", "sales", "onpromotion"):
        rows += 1
        units += float(sales)
        promoted += int(promotions)
        dates.add(date)
        families.add(family)
        store_days.add((date, store))
        keys.add(hash((date, store, family)))
        without_count += (date, store) not in counts
        city, state = places[store]
        holidays += (
            (date, "") in days_off["National"] or (date, state) in days_off["Regional"]
            or (date, city) in days_off["Local"])
    return {
        "Rows": rows,
        "Stores": len({store for _, store in store_days}),
        "Product families": len(families),
        "First date": min(dates),
        "Last date": max(dates),
        "Units sold": units,
        "Promoted items": promoted,
        "Duplicate rows": rows - len(keys),
        "Rows without a transaction count": without_count,
        "Transactions": sum(counts[day] for day in store_days if day in counts),
        "Holiday rows": holidays,
    }


def favorita_output(paths: list[Path]) -> dict:
    frame = pd.read_parquet(paths[0], columns=[
        "date", "store_id", "product_id", "units_sold", "promoted_items", "transactions",
        "is_holiday"])
    store_days = frame.drop_duplicates(["date", "store_id"])
    return {
        "Rows": len(frame),
        "Stores": int(frame["store_id"].nunique()),
        "Product families": int(frame["product_id"].nunique()),
        "First date": frame["date"].min().date().isoformat(),
        "Last date": frame["date"].max().date().isoformat(),
        "Units sold": float(frame["units_sold"].sum()),
        "Promoted items": int(frame["promoted_items"].sum()),
        "Duplicate rows": int(frame.duplicated(["date", "store_id", "product_id"]).sum()),
        "Rows without a transaction count": int(frame["transactions"].isna().sum()),
        "Transactions": int(store_days["transactions"].sum()),
        "Holiday rows": int(frame["is_holiday"].sum()),
    }


def rossmann_raw(path: Path) -> dict:
    distances = {store: distance for store, distance in _rows(
        path / "store.csv", "Store", "CompetitionDistance")}
    totals, stores, dates, keys = Counter(), set(), set(), set()
    revenue = distance_sum = 0.0
    for store, date, sales, customers, is_open, promotion, holiday, school in _rows(
            path / "train.csv", "Store", "Date", "Sales", "Customers", "Open", "Promo",
            "StateHoliday", "SchoolHoliday"):
        stores.add(store)
        dates.add(date)
        keys.add((store, date))
        revenue += float(sales)
        distance_sum += float(distances[store] or 0)
        totals["rows"] += 1
        totals["customers"] += int(customers)
        totals["closed"] += is_open == "0"
        totals["promotion"] += promotion == "1"
        totals["holiday"] += holiday != "0"
        totals["school"] += school == "1"
    return {
        "Rows": totals["rows"],
        "Stores": len(stores),
        "First date": min(dates),
        "Last date": max(dates),
        "Revenue": revenue,
        "Customers": totals["customers"],
        "Closed store-days": totals["closed"],
        "Promotion store-days": totals["promotion"],
        "State holiday store-days": totals["holiday"],
        "School holiday store-days": totals["school"],
        "Duplicate rows": totals["rows"] - len(keys),
        "Sum of competition distances": distance_sum,
    }


def rossmann_output(paths: list[Path]) -> dict:
    frame = pd.read_parquet(paths[0])
    return {
        "Rows": len(frame),
        "Stores": int(frame["store_id"].nunique()),
        "First date": frame["date"].min().date().isoformat(),
        "Last date": frame["date"].max().date().isoformat(),
        "Revenue": float(frame["revenue"].sum()),
        "Customers": int(frame["customers"].sum()),
        "Closed store-days": int((~frame["is_open"].astype(bool)).sum()),
        "Promotion store-days": int(frame["promotion"].sum()),
        "State holiday store-days": int((frame["state_holiday"] != "none").sum()),
        "School holiday store-days": int(frame["school_holiday"].sum()),
        "Duplicate rows": int(frame.duplicated(["date", "store_id"]).sum()),
        "Sum of competition distances": float(frame["competition_distance"].sum()),
    }


def online_retail_raw(path: Path) -> dict:
    """Count the first sheet, and the second only from after the end of the first."""
    path = path / "online_retail_II.xlsx" if path.is_dir() else path
    totals, invoices, customers = Counter(), set(), set()
    value = 0.0
    end = datetime.datetime.min
    first = last = None
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            rows = sheet.iter_rows(values_only=True)
            header = list(next(rows))
            invoice, quantity, time, price, customer = (header.index(name) for name in (
                "Invoice", "Quantity", "InvoiceDate", "Price", "Customer ID"))
            sheet_end = end
            for row in rows:
                totals["raw"] += 1
                moment = row[time]
                if moment <= end:
                    totals["overlap"] += 1
                    continue
                sheet_end = max(sheet_end, moment)
                first = moment if first is None else min(first, moment)
                last = moment if last is None else max(last, moment)
                totals["rows"] += 1
                totals["quantity"] += row[quantity]
                value += row[quantity] * row[price]
                invoices.add(str(row[invoice]))
                if row[customer] is None:
                    totals["no customer"] += 1
                else:
                    customers.add(int(row[customer]))
                totals["cancelled"] += str(row[invoice]).startswith("C")
                totals["negative"] += row[quantity] < 0
                totals["free"] += row[price] == 0
            end = sheet_end
    finally:
        workbook.close()
    return {
        "Raw rows": totals["raw"],
        "Rows in both sheets, counted once": totals["overlap"],
        "Rows": totals["rows"],
        "First time": first.isoformat(),
        "Last time": last.isoformat(),
        "Net quantity": totals["quantity"],
        "Net value": value,
        "Invoices": len(invoices),
        "Customers": len(customers),
        "Lines without a customer": totals["no customer"],
        "Cancellation lines": totals["cancelled"],
        "Negative quantity lines": totals["negative"],
        "Zero price lines": totals["free"],
    }


def online_retail_output(paths: list[Path], figures: dict) -> dict:
    """The removed rows are not in the file, so their count comes from the adapter."""
    frame = pd.read_parquet(paths[0])
    return {
        "Raw rows": figures["Raw rows in both sheets"],
        "Rows in both sheets, counted once": figures["Rows in both sheets, counted once"],
        "Rows": len(frame),
        "First time": frame["invoiced_at"].min().isoformat(),
        "Last time": frame["invoiced_at"].max().isoformat(),
        "Net quantity": int(frame["quantity"].sum()),
        "Net value": float((frame["quantity"] * frame["unit_price"]).sum()),
        "Invoices": int(frame["invoice_id"].nunique()),
        "Customers": int(frame["customer_id"].nunique()),
        "Lines without a customer": int(frame["is_missing_customer"].sum()),
        "Cancellation lines": int((frame["line_type"] == "cancellation").sum()),
        "Negative quantity lines": int((frame["quantity"] < 0).sum()),
        "Zero price lines": int(frame["is_zero_price"].sum()),
    }


def instacart_raw(path: Path) -> dict:
    orders, users, sets = 0, set(), Counter()
    order_sum = gap_sum = first_orders = 0
    for order, user, order_set, gap in _rows(
            path / "orders.csv", "order_id", "user_id", "eval_set", "days_since_prior_order"):
        orders += 1
        users.add(user)
        sets[order_set] += 1
        order_sum += int(order)
        if gap:
            gap_sum += int(float(gap))
        else:
            first_orders += 1
    totals = {
        "Orders": orders, "Users": len(users),
        **{f"Orders in the {name} set": sets[name] for name in ("prior", "train", "test")},
        "Orders without a gap in days": first_orders,
        "Sum of order IDs": order_sum, "Sum of gaps in days": gap_sum,
    }
    for name in ("prior", "train"):
        rows = reordered = products = positions = order_ids = 0
        for order, product, position, again in _rows(
                path / f"order_products__{name}.csv",
                "order_id", "product_id", "add_to_cart_order", "reordered"):
            rows += 1
            order_ids += int(order)
            products += int(product)
            positions += int(position)
            reordered += again == "1"
        label = name.capitalize()
        totals |= {
            f"{label} order items": rows,
            f"{label} items reordered": reordered,
            f"{label} sum of item order IDs": order_ids,
            f"{label} sum of product IDs": products,
            f"{label} sum of cart positions": positions,
        }
    totals["Products"] = sum(1 for _ in _rows(path / "products.csv", "product_id"))
    return totals


def instacart_output(paths: list[Path]) -> dict:
    orders = pd.read_parquet(paths[0])
    sets = orders["order_set"].value_counts()
    totals = {
        "Orders": len(orders), "Users": int(orders["user_id"].nunique()),
        **{f"Orders in the {name} set": int(sets.get(name, 0))
           for name in ("prior", "train", "test")},
        "Orders without a gap in days": int(orders["days_since_prior_order"].isna().sum()),
        "Sum of order IDs": int(orders["order_id"].sum()),
        "Sum of gaps in days": int(orders["days_since_prior_order"].sum()),
    }
    items = Counter()
    with pq.ParquetFile(paths[1]) as file:
        for batch in file.iter_batches(batch_size=2_000_000):
            for name in ("prior", "train"):
                part = batch.filter(pc.equal(batch["order_set"], name))
                label = name.capitalize()
                items[f"{label} order items"] += part.num_rows
                for title, column in (
                    ("items reordered", "reordered"), ("sum of item order IDs", "order_id"),
                    ("sum of product IDs", "product_id"),
                    ("sum of cart positions", "cart_position"),
                ):
                    items[f"{label} {title}"] += pc.sum(part[column]).as_py() or 0
    return {**totals, **items, "Products": pq.read_metadata(paths[2]).num_rows}
