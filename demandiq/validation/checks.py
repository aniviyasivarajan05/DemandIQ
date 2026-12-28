"""Check a dataset against the common sales format."""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from demandiq.validation.schema import (
    COLUMN_NAMES, COLUMNS, EXPECTED, KEY, OPTIONAL, REQUIRED, ParsedSales, parse_sales,
)

MAX_EXAMPLES = 5


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str  # "error" or "warning"
    column: str | None
    count: int
    message: str
    example_rows: tuple[int, ...] = ()  # Row 1 is the first row after the header.


def validate_sales(
    frame: pd.DataFrame,
    parsed: ParsedSales | None = None,
    extra_columns: Sequence[str] = (),
) -> list[Issue]:
    """Return every problem found; an empty list means the data is fully valid.

    `extra_columns` are dataset-specific columns that are expected but not checked.
    """
    issues = []
    absent = [name for name in REQUIRED if name not in frame]
    if absent:
        found = ", ".join(map(str, frame.columns)) or "none"
        issues.append(Issue(
            "missing_column", "error", None, len(absent),
            f"Required columns are missing: {', '.join(absent)}. Columns found: {found}",
        ))
    extra = [str(name) for name in frame.columns if name not in (*COLUMN_NAMES, *extra_columns)]
    if extra:
        issues.append(Issue(
            "unexpected_column", "warning", None, len(extra),
            f"Columns outside the common format are not used: {', '.join(extra)}",
        ))
    if frame.empty:
        issues.append(Issue("no_rows", "error", None, 0, "The dataset has no data rows"))
        return issues

    parsed = parsed or parse_sales(frame)

    def check(code, severity, column, mask, text):
        positions = mask.to_numpy().nonzero()[0]
        count = len(positions)
        if count:
            examples = tuple(int(position) + 1 for position in positions[:MAX_EXAMPLES])
            shown = ", ".join(map(str, examples)) + (", ..." if count > MAX_EXAMPLES else "")
            issues.append(Issue(
                code, severity, column, count, f"{text} in {count} row(s): {shown}", examples,
            ))

    for column in COLUMNS:
        name = column.name
        if name not in frame:
            continue
        severity = "error" if column.required else "warning"
        check("missing_value", severity, name, parsed.missing[name], f"{name} is missing")
        code = "invalid_date" if column.kind == "date" else "invalid_type"
        check(code, "error", name, parsed.invalid[name],
              f"{name} is not {EXPECTED[column.kind]}")
        check("surrounding_whitespace", "warning", name, parsed.padded[name],
              f"{name} has surrounding whitespace")
        if column.kind == "number":
            check("negative_value", "error", name, parsed.negative(name), f"{name} is negative")

    # Without every key column, unrelated rows would look like duplicates.
    if not absent:
        repeats, conflicts = parsed.duplicates()
        check("duplicate_row", "error", None, repeats,
              "An earlier row is repeated exactly")
        check("conflicting_rows", "error", None, conflicts,
              f"The same {', '.join(KEY)} appears with different values")
    return issues


def absent_optional_columns(frame: pd.DataFrame) -> list[str]:
    return [name for name in OPTIONAL if name not in frame]
