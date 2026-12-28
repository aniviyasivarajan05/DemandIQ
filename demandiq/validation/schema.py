"""Table formats and the conversion of raw columns to their types.

SALES is the common sales format: one row holds the units of one product sold by one store on
one day. Datasets that do not record that have formats of their own.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # "date", "datetime", "text", "number", "integer" or "boolean"
    required: bool
    negative: bool = False  # Whether numbers below zero are valid.
    maximum: float | None = None
    choices: tuple[str, ...] = ()  # The only values allowed, if any are listed.
    sparse: bool = False  # Normally empty, so missing values are not worth a warning.


@dataclass(frozen=True)
class TableFormat:
    name: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]  # Identifies a row. Empty when rows may repeat or are checked elsewhere.

    @property
    def names(self) -> list[str]:
        return [column.name for column in self.columns]

    @property
    def required(self) -> list[str]:
        return [column.name for column in self.columns if column.required]

    @property
    def optional(self) -> list[str]:
        return [column.name for column in self.columns if not column.required]


COLUMNS = (
    Column("date", "date", True),
    Column("store_id", "text", True),
    Column("product_id", "text", True),
    Column("units_sold", "number", True),  # Fractional units (e.g. kilograms) are allowed.
    Column("price", "number", False),
    Column("promotion", "boolean", False),
    Column("category", "text", False),
)
COLUMN_NAMES = [column.name for column in COLUMNS]
REQUIRED = [column.name for column in COLUMNS if column.required]
OPTIONAL = [column.name for column in COLUMNS if not column.required]
KEY = ["date", "store_id", "product_id"]
SALES = TableFormat("daily sales", COLUMNS, tuple(KEY))

EXPECTED = {
    "date": "a real date written as YYYY-MM-DD",
    "datetime": "a real time written as YYYY-MM-DD HH:MM:SS",
    "text": "text",
    "number": "a finite number",
    "integer": "a whole number",
    "boolean": "true, false, 1 or 0",
}
BOOLEANS = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}


@dataclass(frozen=True)
class ParsedSales:
    """Typed values plus masks saying which cells were missing, invalid or padded.

    `values` always has every common column; cells that are missing or invalid are null.
    """

    values: pd.DataFrame
    missing: pd.DataFrame
    invalid: pd.DataFrame
    padded: pd.DataFrame
    format: TableFormat = SALES

    @property
    def usable(self) -> pd.Series:
        """Rows whose required fields are all present, valid and non-negative."""
        usable = self.values[self.format.required].notna().all(axis=1)
        for column in self.format.columns:
            if column.required and column.kind in ("number", "integer") and not column.negative:
                usable &= ~self.negative(column.name)
        return usable

    def negative(self, name: str) -> pd.Series:
        return (self.values[name] < 0).fillna(False).astype(bool)

    def duplicates(self) -> tuple[pd.Series, pd.Series]:
        """Return masks of exact repeats and of rows that conflict on the same key.

        Only usable rows are compared. The first of several identical rows is not a repeat.
        """
        key = list(self.format.key)
        usable = self.values[self.usable]
        shared = usable[usable.duplicated(key, keep=False)]
        repeats = shared.duplicated()
        conflicts = shared[~repeats].duplicated(key, keep=False)
        index = self.values.index
        return (
            repeats.reindex(index, fill_value=False),
            conflicts.reindex(index, fill_value=False),
        )


def parse_sales(frame: pd.DataFrame) -> ParsedSales:
    """Convert columns to the common types without dropping rows or raising."""
    return parse_table(frame, SALES)


def parse_table(frame: pd.DataFrame, table_format: TableFormat) -> ParsedSales:
    """Convert columns to the types of a format without dropping rows or raising."""
    frame = frame.reset_index(drop=True)
    values, missing, invalid, padded = {}, {}, {}, {}
    for column in table_format.columns:
        if column.name in frame:
            raw = frame[column.name]
        else:
            raw = pd.Series(pd.NA, index=frame.index, dtype="string")
        parsed = _parse(raw, column.kind)
        values[column.name], missing[column.name] = parsed[0], parsed[1]
        invalid[column.name] = parsed[0].isna() & ~parsed[1]
        padded[column.name] = parsed[2]
    return ParsedSales(
        *(pd.DataFrame(part) for part in (values, missing, invalid, padded)), table_format)


def _parse(raw: pd.Series, kind: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return typed values, a missing mask and a surrounding-whitespace mask."""
    if kind == "date" and pd.api.types.is_datetime64_dtype(raw):
        return raw.where(raw == raw.dt.normalize()), raw.isna(), _none(raw)
    if kind == "number" and pd.api.types.is_numeric_dtype(raw):
        numbers = raw.astype("Float64").astype("float64")
        return _finite(numbers), raw.isna(), _none(raw)
    if kind == "datetime" and pd.api.types.is_datetime64_dtype(raw):
        return raw, raw.isna(), _none(raw)
    # NumPy integers cannot be missing, so large files skip the conversion through text.
    if isinstance(raw.dtype, np.dtype) and raw.dtype.kind == "i":
        if kind == "integer":
            return raw, _none(raw), _none(raw)
        if kind == "boolean":
            return raw.eq(1).astype("boolean").where(raw.isin([0, 1])), _none(raw), _none(raw)

    original = raw.astype("string")
    text = original.str.strip()
    padded = (original != text).fillna(False).astype(bool)
    text = text.mask(text == "")
    missing = text.isna()
    if kind == "text":
        parsed = text
    elif kind == "date":
        iso = text.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").fillna(False).astype(bool)
        parsed = pd.to_datetime(text.where(iso), format="%Y-%m-%d", errors="coerce")
    elif kind == "datetime":
        iso = text.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}")
        parsed = pd.to_datetime(
            text.where(iso.fillna(False).astype(bool)), format="%Y-%m-%d %H:%M:%S",
            errors="coerce")
    elif kind == "integer":
        numbers = _finite(pd.to_numeric(text, errors="coerce").astype("Float64").astype("float64"))
        parsed = numbers.where((numbers % 1 == 0) & (numbers.abs() < 2**53)).astype("Int64")
    elif kind == "number":
        numbers = pd.to_numeric(text, errors="coerce")
        parsed = _finite(numbers.astype("Float64").astype("float64"))
    elif missing.all():
        parsed = pd.Series(pd.NA, index=raw.index, dtype="boolean")
    else:
        parsed = text.str.lower().map(BOOLEANS).astype("boolean")
    return parsed, missing, padded


def _finite(numbers: pd.Series) -> pd.Series:
    return numbers.where(numbers.abs() != float("inf"))


def _none(raw: pd.Series) -> pd.Series:
    return pd.Series(False, index=raw.index)
