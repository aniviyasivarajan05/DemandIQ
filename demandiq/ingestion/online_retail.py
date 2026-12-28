"""Adapter for the Online Retail II workbook of customer transactions."""

import zipfile
from itertools import zip_longest

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException

from demandiq.errors import DatasetError
from demandiq.ingestion.base import DatasetAdapter, Details, require_columns
from demandiq.validation.checks import row_issue
from demandiq.validation.report import Change
from demandiq.validation.schema import Column, TableFormat

WORKBOOK = "online_retail_II.xlsx"
COLUMNS = {
    "Invoice": "invoice_id", "StockCode": "stock_code", "Description": "description",
    "Quantity": "quantity", "InvoiceDate": "invoiced_at", "Price": "unit_price",
    "Customer ID": "customer_id", "Country": "country",
}
# Codes that are not products. Case is ignored, because the source uses both M and m.
OTHER_CODES = {
    "POST": "shipping", "DOT": "shipping", "C2": "shipping", "C3": "shipping",
    "M": "manual", "D": "discount", "S": "sample",
    "BANK CHARGES": "fee", "AMAZONFEE": "fee", "CRUK": "fee",
    "ADJUST": "adjustment", "ADJUST2": "adjustment", "B": "adjustment",
    "TEST001": "test", "TEST002": "test", "GIFT": "gift_voucher",
}
# Five digits and optional letters, or one of the few products with other codes.
PRODUCT_CODE = r"[0-9]{5}[A-Z]*|DCGS[0-9A-Z]+|PADS|SP1002"


class OnlineRetailAdapter(DatasetAdapter):
    """Reads both sheets as one row per invoice line.

    The second sheet repeats the last days of the first. The repeated rows are removed once
    both copies are proven identical. No other row is removed: unusual lines are marked in
    `line_type`, `code_type` and the `is_` columns.
    """

    name = "online_retail_ii"
    # Invoices may list the same line twice, so there is no key.
    format = TableFormat("transactions", (
        Column("invoice_id", "text", True),
        Column("stock_code", "text", True),
        Column("description", "text", False),
        Column("quantity", "integer", True, negative=True),
        Column("invoiced_at", "datetime", True),
        Column("unit_price", "number", True, negative=True),
        Column("customer_id", "text", False),
        Column("country", "text", True),
    ), ())
    extra_columns = ("sheet",)
    limits = (
        "Use line_type 'sale' and code_type 'product' for product sales. Other lines are "
        "cancellations, stock or debt adjustments, postage, fees, vouchers and tests.",
        "Lines without a customer_id cannot be used to analyse customers. Never treat them as "
        "one customer.",
        "The source does not separate cancelled orders from returned goods. is_return marks "
        "cancellation lines with a negative quantity.",
        "is_repeated_line marks exact repeats within an invoice. They may be genuine, so they "
        "are kept.",
        "Prices are in pounds sterling. Many customers are wholesalers.",
        "Stock codes are kept as written. Some differ only in upper and lower case.",
    )

    def read(self) -> pd.DataFrame:
        path = self.path / WORKBOOK if self.path.is_dir() else self.path
        if not path.is_file():
            raise DatasetError(f"Dataset file not found: {path}")
        try:
            workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                sheets = [self._read_sheet(path, sheet) for sheet in workbook.worksheets]
            finally:
                workbook.close()
        except (InvalidFileException, zipfile.BadZipFile, KeyError, OSError) as exc:
            raise DatasetError(f"{path} is not a readable Excel workbook: {exc}") from exc
        if len(sheets) != 2:
            raise DatasetError(f"{path} must have two sheets, one per year; found {len(sheets)}")
        return pd.concat(sheets, ignore_index=True)

    def _read_sheet(self, path, sheet) -> pd.DataFrame:
        rows = sheet.iter_rows(values_only=True)
        header = [str(name).strip() for name in next(rows, ())]
        label = f"{path} sheet {sheet.title!r}"
        require_columns(label, header, list(COLUMNS))
        columns = list(zip_longest(*rows))
        if not columns:
            raise DatasetError(f"{label} has no data rows")
        frame = {}
        for source, name in COLUMNS.items():
            values = columns[header.index(source)]
            # Excel stores codes and customer IDs as numbers where it can.
            frame[name] = pd.Series([_text(value) for value in values], dtype="string")
        return pd.DataFrame(frame).assign(sheet=sheet.title)

    def add_details(self, frame: pd.DataFrame) -> Details:
        copies = self._find_copies(frame)
        removed = int(copies.sum())
        codes = frame["stock_code"].str.upper()
        code_type = codes.map(OTHER_CODES)
        code_type = code_type.mask(codes.str.startswith("GIFT_"), "gift_voucher")
        code_type = code_type.mask(codes.str.fullmatch(PRODUCT_CODE), "product")
        frame["code_type"] = code_type.fillna("unknown").astype("string")

        quantity, price = frame["quantity"], frame["unit_price"]
        prefix = frame["invoice_id"].str.upper().str.extract(r"^([A-Z]*)[0-9]+$")[0]
        prefix = prefix.fillna("?").to_numpy(object)
        negative = (quantity < 0).to_numpy(bool)
        frame["line_type"] = pd.Series(np.select(
            [prefix == "C", prefix == "A", (prefix == "") & ~negative,
             (prefix == "") & negative & (price == 0)],
            ["cancellation", "debt_adjustment", "sale", "stock_adjustment"], "unknown",
        ), index=frame.index, dtype="string")
        cancelled = frame["line_type"] == "cancellation"
        frame["is_return"] = (cancelled & negative).astype(bool)
        frame["is_zero_price"] = price == 0
        frame["is_missing_customer"] = frame["customer_id"].isna()
        issues = (
            row_issue("unknown_code", "warning", "stock_code", frame["code_type"] == "unknown",
                      "stock_code is of an unknown kind"),
            row_issue("unknown_line", "warning", "invoice_id", frame["line_type"] == "unknown",
                      "The kind of invoice line is unknown"),
            row_issue("positive_cancellation", "warning", "quantity", cancelled & ~negative,
                      "A cancellation has a positive quantity"),
            row_issue("negative_price", "warning", "unit_price", price < 0,
                      "unit_price is negative"),
        )
        raw_rows = len(frame)
        frame = frame[~copies].reset_index(drop=True)
        frame["is_repeated_line"] = frame.duplicated(self.format.names)

        def count(name):
            return {f"{name} {value}": int(size)
                    for value, size in frame[name].value_counts().items()}

        spellings = frame["stock_code"].nunique() - frame["stock_code"].str.upper().nunique()
        return Details(frame, changes=(Change(
            "drop_row", None, removed, "rows",
            "dropped, identical copies of rows in the first sheet",
        ),) if removed else (), issues=issues, figures={
            "Raw rows in both sheets": raw_rows,
            "Rows in both sheets, counted once": removed,
            "Rows kept": len(frame),
            **count("line_type"),
            **count("code_type"),
            "Return lines": int(frame["is_return"].sum()),
            "Zero price lines": int(frame["is_zero_price"].sum()),
            "Lines without a customer": int(frame["is_missing_customer"].sum()),
            "Exact repeats within an invoice": int(frame["is_repeated_line"].sum()),
            "Extra spellings of stock codes (upper or lower case)": int(spellings),
            "Invoices": int(frame["invoice_id"].nunique()),
            "Customers": int(frame["customer_id"].nunique()),
        })

    def _find_copies(self, frame: pd.DataFrame) -> pd.Series:
        """Mark the second sheet's copy of the period that both sheets cover."""
        names = self.format.names
        first_sheet = frame["sheet"] == frame["sheet"].iloc[0]
        start = frame.loc[~first_sheet, "invoiced_at"].min()
        end = frame.loc[first_sheet, "invoiced_at"].max()
        shared = frame["invoiced_at"].between(start, end)
        if not shared.any():
            return shared
        copies = [
            frame.loc[shared & sheet, names].sort_values(names).reset_index(drop=True)
            for sheet in (first_sheet, ~first_sheet)
        ]
        if not copies[0].equals(copies[1]):
            raise DatasetError(
                f"{self.path}: both sheets cover {start} to {end} but list different rows "
                f"({len(copies[0])} and {len(copies[1])}), so sales cannot be counted once safely")
        return shared & ~first_sheet


def _text(value) -> str | None:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return None if value is None else str(value)
