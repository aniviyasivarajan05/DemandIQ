"""Check a dataset against the common sales format, or against another table format."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from demandiq.validation.schema import (
    EXPECTED, SALES, ParsedSales, TableFormat, parse_table,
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
    return validate_table(frame, SALES, parsed, extra_columns)


def validate_table(
    frame: pd.DataFrame,
    table_format: TableFormat,
    parsed: ParsedSales | None = None,
    extra_columns: Sequence[str] = (),
) -> list[Issue]:
    """Check a frame against any table format. See validate_sales."""
    issues = []
    absent = [name for name in table_format.required if name not in frame]
    if absent:
        found = ", ".join(map(str, frame.columns)) or "none"
        issues.append(Issue(
            "missing_column", "error", None, len(absent),
            f"Required columns are missing: {', '.join(absent)}. Columns found: {found}",
        ))
    known = (*table_format.names, *extra_columns)
    extra = [str(name) for name in frame.columns if name not in known]
    if extra:
        issues.append(Issue(
            "unexpected_column", "warning", None, len(extra),
            f"Columns outside the common format are not used: {', '.join(extra)}",
        ))
    if frame.empty:
        issues.append(Issue("no_rows", "error", None, 0, "The dataset has no data rows"))
        return issues

    parsed = parsed or parse_table(frame, table_format)

    def check(code, severity, column, mask, text):
        issue = row_issue(code, severity, column, mask, text)
        if issue:
            issues.append(issue)

    for column in table_format.columns:
        name = column.name
        if name not in frame:
            continue
        severity = "error" if column.required else "warning"
        if not column.sparse:
            check("missing_value", severity, name, parsed.missing[name], f"{name} is missing")
        code = "invalid_date" if column.kind in ("date", "datetime") else "invalid_type"
        check(code, "error", name, parsed.invalid[name],
              f"{name} is not {EXPECTED[column.kind]}")
        check("surrounding_whitespace", "warning", name, parsed.padded[name],
              f"{name} has surrounding whitespace")
        if column.kind in ("number", "integer") and not column.negative:
            check("negative_value", "error", name, parsed.negative(name), f"{name} is negative")
        if column.maximum is not None:
            too_large = (parsed.values[name] > column.maximum).fillna(False).astype(bool)
            check("out_of_range", "error", name, too_large,
                  f"{name} is above {column.maximum}")
        if column.choices:
            values = parsed.values[name]
            check("unexpected_value", "error", name, values.notna() & ~values.isin(column.choices),
                  f"{name} is not one of {', '.join(column.choices)}")

    # Without every key column, unrelated rows would look like duplicates.
    if not absent and table_format.key:
        repeats, conflicts = parsed.duplicates()
        check("duplicate_row", "error", None, repeats,
              "An earlier row is repeated exactly")
        check("conflicting_rows", "error", None, conflicts,
              f"The same {', '.join(table_format.key)} appears with different values")
    return issues


def row_issue(code: str, severity: str, column: str | None, mask, text: str) -> Issue | None:
    """Describe the rows selected by a mask, or return None if there are none."""
    positions = np.asarray(mask).nonzero()[0]
    examples = tuple(int(position) + 1 for position in positions[:MAX_EXAMPLES])
    return _issue(code, severity, column, len(positions), text, examples)


def merge_issues(parts: Iterable[tuple[int, Sequence[Issue]]]) -> list[Issue]:
    """Combine row issues found in consecutive chunks, given the rows before each chunk."""
    merged = {}
    for offset, issues in parts:
        for issue in issues:
            text = issue.message.rsplit(" in ", 1)[0]
            key = (issue.code, issue.severity, issue.column, text)
            count, examples = merged.get(key, (0, ()))
            examples += tuple(row + offset for row in issue.example_rows)
            merged[key] = count + issue.count, examples[:MAX_EXAMPLES]
    return [
        _issue(code, severity, column, count, text, examples)
        for (code, severity, column, text), (count, examples) in merged.items()
    ]


def _issue(code, severity, column, count, text, examples) -> Issue | None:
    if not count:
        return None
    shown = ", ".join(map(str, examples)) + (", ..." if count > MAX_EXAMPLES else "")
    return Issue(code, severity, column, count, f"{text} in {count} row(s): {shown}", examples)


def absent_optional_columns(
    frame: pd.DataFrame, table_format: TableFormat = SALES
) -> list[str]:
    return [name for name in table_format.optional if name not in frame]
