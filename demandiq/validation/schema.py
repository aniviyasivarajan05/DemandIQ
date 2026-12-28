"""The common sales format that every dataset is converted into.

One row holds the units of one product sold by one store on one day.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # "date", "text", "number" or "boolean"
    required: bool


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

EXPECTED = {
    "date": "a real date written as YYYY-MM-DD",
    "text": "text",
    "number": "a finite number",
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

    @property
    def usable(self) -> pd.Series:
        """Rows whose required fields are all present, valid and non-negative."""
        return self.values[REQUIRED].notna().all(axis=1) & ~self.negative("units_sold")

    def negative(self, name: str) -> pd.Series:
        return self.values[name] < 0

    def duplicates(self) -> tuple[pd.Series, pd.Series]:
        """Return masks of exact repeats and of rows that conflict on the same key.

        Only usable rows are compared. The first of several identical rows is not a repeat.
        """
        usable = self.values[self.usable]
        shared = usable[usable.duplicated(KEY, keep=False)]
        repeats = shared.duplicated()
        conflicts = shared[~repeats].duplicated(KEY, keep=False)
        index = self.values.index
        return (
            repeats.reindex(index, fill_value=False),
            conflicts.reindex(index, fill_value=False),
        )


def parse_sales(frame: pd.DataFrame) -> ParsedSales:
    """Convert columns to the common types without dropping rows or raising."""
    frame = frame.reset_index(drop=True)
    values, missing, invalid, padded = {}, {}, {}, {}
    for column in COLUMNS:
        if column.name in frame:
            raw = frame[column.name]
        else:
            raw = pd.Series(pd.NA, index=frame.index, dtype="string")
        parsed = _parse(raw, column.kind)
        values[column.name], missing[column.name] = parsed[0], parsed[1]
        invalid[column.name] = parsed[0].isna() & ~parsed[1]
        padded[column.name] = parsed[2]
    return ParsedSales(*(pd.DataFrame(part) for part in (values, missing, invalid, padded)))


def _parse(raw: pd.Series, kind: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return typed values, a missing mask and a surrounding-whitespace mask."""
    if kind == "date" and pd.api.types.is_datetime64_dtype(raw):
        return raw.where(raw == raw.dt.normalize()), raw.isna(), _none(raw)
    if kind == "number" and pd.api.types.is_numeric_dtype(raw):
        numbers = raw.astype("Float64").astype("float64")
        return _finite(numbers), raw.isna(), _none(raw)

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
