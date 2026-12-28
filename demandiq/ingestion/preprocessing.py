"""Clean data in the common sales format, recording every change."""

import logging
from collections.abc import Sequence

import pandas as pd

from demandiq.errors import DataValidationError
from demandiq.validation.report import Change
from demandiq.validation.schema import (
    COLUMN_NAMES, COLUMNS, KEY, OPTIONAL, REQUIRED, parse_sales,
)

logger = logging.getLogger(__name__)


def clean_sales(
    frame: pd.DataFrame, extra_columns: Sequence[str] = ()
) -> tuple[pd.DataFrame, list[Change]]:
    """Return typed, valid rows and the list of changes made to get there.

    A dropped row is counted once, under the first reason that applies. Rows that
    disagree about the same date, store and product raise an error, because choosing
    between them would be a guess. `extra_columns` are kept unchanged.
    """
    absent = [name for name in REQUIRED if name not in frame]
    if absent:
        raise DataValidationError(f"Cannot clean data without columns: {', '.join(absent)}")

    changes = []

    def record(action, column, count, unit, description):
        if count:
            changes.append(Change(action, column, int(count), unit, description))

    extra = [str(name) for name in frame.columns if name not in (*COLUMN_NAMES, *extra_columns)]
    record("drop_column", None, len(extra), "columns",
           f"dropped, outside the common format: {', '.join(extra)}")

    parsed = parse_sales(frame)
    values = parsed.values.copy()
    for column in COLUMNS:
        record("trim_whitespace", column.name, parsed.padded[column.name].sum(), "cells",
               f"{column.name} trimmed of surrounding whitespace")
    for name in OPTIONAL:
        record("set_missing", name, parsed.invalid[name].sum(), "cells",
               f"{name} set to missing because it was invalid")
    negative_price = parsed.negative("price")
    record("set_missing", "price", negative_price.sum(), "cells",
           "price set to missing because it was negative")
    values.loc[negative_price, "price"] = float("nan")

    keep = pd.Series(True, index=values.index)

    def drop(column, mask, reason):
        nonlocal keep
        record("drop_row", column, (mask & keep).sum(), "rows", f"dropped, {reason}")
        keep &= ~mask

    for name in REQUIRED:
        drop(name, parsed.missing[name], f"{name} is missing")
        drop(name, parsed.invalid[name], f"{name} is invalid")
    drop("units_sold", parsed.negative("units_sold"), "units_sold is negative")
    repeated = values[keep].duplicated().reindex(values.index, fill_value=False)
    drop(None, repeated, "exact repeat of an earlier row")

    conflicts = values[keep].duplicated(KEY, keep=False)
    if conflicts.any():
        rows = ", ".join(str(index + 1) for index in conflicts.index[conflicts][:5])
        raise DataValidationError(
            f"{int(conflicts.sum())} rows give different values for the same "
            f"{', '.join(KEY)} (first rows: {rows}). Correct them in the source data"
        )

    for change in changes:
        logger.warning("Preprocessing: %d %s %s", change.count, change.unit, change.description)
    for name in extra_columns:
        values[name] = frame[name].array
    return values[keep].reset_index(drop=True), changes
