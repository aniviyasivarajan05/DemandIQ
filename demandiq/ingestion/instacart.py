"""Adapter for the Instacart order baskets."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from demandiq.ingestion.base import (
    DatasetAdapter, csv_errors, raise_errors, read_header, read_table, require_columns,
)
from demandiq.validation.checks import Issue, merge_issues, row_issue, validate_table
from demandiq.validation.report import QualityReport, build_report
from demandiq.validation.schema import Column, TableFormat, parse_table

ORDERS_FILE = "orders.csv"
ITEM_FILES = {"prior": "order_products__prior.csv", "train": "order_products__train.csv"}
CHUNK_ROWS = 2_000_000
MAX_ID = 2**31 - 1  # IDs are stored as 32-bit numbers.

ORDER_COLUMNS = {
    "order_id": "order_id", "user_id": "user_id", "eval_set": "order_set",
    "order_number": "order_number", "order_dow": "day_of_week_code",
    "order_hour_of_day": "hour_of_day", "days_since_prior_order": "days_since_prior_order",
}
ITEM_COLUMNS = {
    "order_id": "order_id", "product_id": "product_id", "add_to_cart_order": "cart_position",
    "reordered": "reordered",
}
ITEMS = TableFormat("order items", (
    Column("order_id", "integer", True, maximum=MAX_ID),
    Column("product_id", "integer", True, maximum=MAX_ID),
    Column("cart_position", "integer", True, maximum=MAX_ID),
    Column("reordered", "boolean", True),
), ())  # Repeats are found across all chunks, not within each one.
ITEM_SCHEMA = pa.schema([
    ("order_id", pa.int32()), ("product_id", pa.int32()), ("cart_position", pa.int32()),
    ("reordered", pa.bool_()), ("order_set", pa.string()),
])


def _lookup(name: str) -> TableFormat:
    return TableFormat(
        f"{name}s", (Column(f"{name}_id", "integer", True), Column(name, "text", True)),
        (f"{name}_id",))


PRODUCTS = TableFormat("products", (
    Column("product_id", "integer", True, maximum=MAX_ID),
    Column("product_name", "text", True),
    Column("aisle_id", "integer", True),
    Column("department_id", "integer", True),
), ("product_id",))


class InstacartAdapter(DatasetAdapter):
    """Saves three tables: orders, order items and products.

    `read` returns the orders. The items are much larger, so they are checked and saved in
    chunks and never held in memory together.
    """

    name = "instacart"
    format = TableFormat("order baskets", (
        Column("order_id", "integer", True, maximum=MAX_ID),
        Column("user_id", "integer", True, maximum=MAX_ID),
        Column("order_set", "text", True, choices=("prior", "train", "test")),
        Column("order_number", "integer", True),
        Column("day_of_week_code", "integer", True, maximum=6),
        Column("hour_of_day", "integer", True, maximum=23),
        Column("days_since_prior_order", "integer", False, maximum=30, sparse=True),
    ), ("order_id",))
    outputs = ("instacart_orders", "instacart_order_items", "instacart_products")
    limits = (
        "There are no dates, prices or quantities. Orders can be put in sequence only within "
        "one user, with order_number.",
        "An item row says that a product was in the basket, not how many were bought.",
        "The source does not say which weekday each day_of_week_code from 0 to 6 stands for.",
        "days_since_prior_order never exceeds 30, so 30 may also mean longer. It is empty for "
        "a user's first order.",
        "Orders in the test set have no items. Do not treat them as empty baskets.",
    )

    def read(self) -> pd.DataFrame:
        path = self.path / ORDERS_FILE
        require_columns(path, read_header(path), list(ORDER_COLUMNS))
        with csv_errors(path):
            # Numbers are recognised here to save memory; anything else is left as text.
            orders = pd.read_csv(path, index_col=False, encoding="utf-8-sig", low_memory=False)
        return orders[list(ORDER_COLUMNS)].rename(columns=ORDER_COLUMNS)

    def quality_report(self) -> QualityReport:
        return self._process(None)

    def save(self, paths: list[Path]) -> QualityReport:
        report = self._process(paths)
        raise_errors(self.path, report.issues)
        return report

    def _process(self, paths: list[Path] | None) -> QualityReport:
        """Check every file and, if paths are given, save valid data to them."""
        raw = self.read()
        parsed = parse_table(raw, self.format)
        report = replace(
            build_report(raw, self.name, self.path, parsed, table_format=self.format),
            limits=self.limits)
        if not report.passed:
            return report  # Items cannot be matched to unreliable orders.
        orders, products = parsed.values, self._read_products()
        del raw, parsed
        first = orders["order_number"] == 1
        issues = [row_issue(
            "unexpected_gap", "error", "days_since_prior_order",
            orders["days_since_prior_order"].isna() != first,
            "days_since_prior_order must be empty for first orders only")]
        if paths:
            _compact(orders).to_parquet(paths[0], index=False, compression="zstd")
            products.to_parquet(paths[2], index=False, compression="zstd")

        figures = {
            "Users": int(orders["user_id"].nunique()),
            **{f"Orders in the {name} set": int((orders["order_set"] == name).sum())
               for name in ("prior", "train", "test")},
        }
        product_ids = np.sort(products["product_id"].to_numpy("int64"))
        writer = (
            pq.ParquetWriter(paths[1], ITEM_SCHEMA, compression="zstd") if paths
            else nullcontext())
        with writer as output:
            for order_set, file in ITEM_FILES.items():
                order_ids = np.sort(
                    orders.loc[orders["order_set"] == order_set, "order_id"].to_numpy("int64"))
                rows, found = self._process_items(file, order_set, order_ids, product_ids, output)
                figures[f"Items in {order_set} orders"] = rows
                issues += found
        figures |= {
            "Products": len(products),
            "Products in the 'missing' department": int(
                (products["department"] == "missing").sum()),
        }
        return replace(
            report, issues=report.issues + tuple(issue for issue in issues if issue),
            figures=figures)

    def _process_items(
        self, file: str, order_set: str, order_ids, product_ids, output
    ) -> tuple[int, list[Issue | None]]:
        path = self.path / file
        require_columns(path, read_header(path), list(ITEM_COLUMNS))
        rows, parts, keys = 0, [], []
        has_items = np.zeros(len(order_ids), dtype=bool)
        with csv_errors(path), pd.read_csv(
            path, chunksize=CHUNK_ROWS, index_col=False, encoding="utf-8-sig", low_memory=False
        ) as chunks:
            for chunk in chunks:
                chunk = chunk[list(ITEM_COLUMNS)].rename(columns=ITEM_COLUMNS)
                parsed = parse_table(chunk, ITEMS)
                found = [
                    replace(issue, message=f"{file}: {issue.message}")
                    for issue in validate_table(chunk, ITEMS, parsed)
                ]
                if not found:
                    items = parsed.values
                    order, product = (
                        items[name].to_numpy("int64") for name in ("order_id", "product_id"))
                    positions, known = _find(order_ids, order)
                    has_items[positions[known]] = True
                    found = [issue for issue in (
                        row_issue("unknown_order", "error", "order_id", ~known,
                                  f"{file}: order_id is not a {order_set} order"),
                        row_issue("unknown_product", "error", "product_id",
                                  ~_find(product_ids, product)[1],
                                  f"{file}: product_id is not in products.csv"),
                    ) if issue]
                    keys.append(order << 32 | product)
                    if output and not found:
                        items["order_set"] = order_set
                        output.write_table(pa.Table.from_pandas(
                            items, schema=ITEM_SCHEMA, preserve_index=False))
                parts.append((rows, found))
                rows += len(chunk)
        issues = merge_issues(parts)
        if not rows:
            issues.append(Issue("no_rows", "error", None, 0, f"{file}: no data rows"))
        keys = np.concatenate(keys) if keys else np.empty(0, "int64")
        keys.sort()
        repeats = int((keys[1:] == keys[:-1]).sum())
        if repeats:
            issues.append(Issue(
                "duplicate_row", "error", None, repeats,
                f"{file}: a product is listed more than once in an order in {repeats} row(s)"))
        empty = int((~has_items).sum())
        if rows and empty:
            issues.append(Issue(
                "order_without_items", "warning", None, empty,
                f"{file}: {empty} {order_set} order(s) have no items"))
        return rows, issues

    def _read_products(self) -> pd.DataFrame:
        names = PRODUCTS.names
        products = read_table(self.path / "products.csv", PRODUCTS, dict(zip(names, names)))
        for name in ("aisle", "department"):
            path = self.path / f"{name}s.csv"
            key = f"{name}_id"
            table = read_table(path, _lookup(name), {key: key, name: name})
            products = products.merge(table, on=key, how="left")
            raise_errors(path, filter(None, [row_issue(
                f"unknown_{name}", "error", key, products[name].isna(),
                f"products.csv: {key} is not in {path.name}")]))
        return products


def _find(ids: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the position of each value in sorted ids, and whether it is there at all."""
    if not len(ids):
        return np.zeros(len(values), dtype="int64"), np.zeros(len(values), dtype=bool)
    positions = np.searchsorted(ids, values).clip(max=len(ids) - 1)
    return positions, ids[positions] == values


def _compact(orders: pd.DataFrame) -> pd.DataFrame:
    small = {"order_id": "int32", "user_id": "int32", "order_number": "int32",
             "day_of_week_code": "int8", "hour_of_day": "int8", "days_since_prior_order": "Int8"}
    return orders.astype(small)
