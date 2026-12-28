"""Data quality report, as JSON and readable text."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from demandiq.errors import DatasetError
from demandiq.validation.checks import Issue, absent_optional_columns, validate_table
from demandiq.validation.schema import SALES, ParsedSales, TableFormat, parse_table

# Left out of the JSON when empty: only some datasets have them.
DATASET_FIELDS = ("figures", "expected", "limits", "supported_analyses")


@dataclass(frozen=True)
class Change:
    """One preprocessing step that altered the data."""

    action: str
    column: str | None
    count: int
    unit: str  # "rows", "cells" or "columns"
    description: str


@dataclass(frozen=True)
class Reconciliation:
    """One figure calculated separately from the raw files and from the saved output.

    In QualityReport.expected, `raw` is the published figure and `output` the one found.
    """

    name: str
    raw: int | float | str
    output: int | float | str
    matches: bool


@dataclass(frozen=True)
class QualityReport:
    """The state of a dataset as it was read, plus what was done with it afterwards."""

    dataset: str
    source: str
    generated_at: str
    rows: int
    columns: tuple[str, ...]
    absent_optional_columns: tuple[str, ...]
    stores: int | None  # None when the format does not have this column.
    products: int | None
    first_date: str | None
    last_date: str | None
    issues: tuple[Issue, ...]
    changes: tuple[Change, ...] = ()
    rows_after_changes: int | None = None
    reconciliation: tuple[Reconciliation, ...] = ()
    figures: dict[str, int | float | str] = field(default_factory=dict)
    expected: tuple[Reconciliation, ...] = ()
    limits: tuple[str, ...] = ()
    supported_analyses: tuple[str, ...] = ()

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def passed(self) -> bool:
        return not self.errors and all(
            item.matches for item in (*self.reconciliation, *self.expected))

    def with_changes(self, changes: list[Change], rows: int) -> "QualityReport":
        return replace(self, changes=tuple(changes), rows_after_changes=rows)

    def to_json(self) -> str:
        content = asdict(self)
        for name in DATASET_FIELDS:
            if not content[name]:
                del content[name]
        return json.dumps({"passed": self.passed, **content}, indent=2)

    def to_text(self) -> str:
        warnings = len(self.issues) - len(self.errors)
        lines = [
            f"Data quality report: {self.dataset}",
            f"Source:     {self.source}",
            f"Generated:  {self.generated_at}",
            f"Result:     {'PASSED' if self.passed else 'FAILED'} "
            f"({len(self.errors)} error(s), {warnings} warning(s))",
            f"Rows:       {self.rows}",
        ]
        if self.stores is not None:
            lines.append(f"Stores:     {self.stores}")
        if self.products is not None:
            lines.append(f"Products:   {self.products}")
        lines.append(f"Dates:      {self.first_date or 'none'} to {self.last_date or 'none'}")
        if self.absent_optional_columns:
            lines.append(f"Not provided (optional): {', '.join(self.absent_optional_columns)}")
        lines += ["", "Issues (row 1 is the first row after the header):"]
        lines += [f"  [{issue.severity.upper()}] {issue.message}" for issue in self.issues]
        if not self.issues:
            lines.append("  none")
        if self.rows_after_changes is not None:
            lines += ["", "Preprocessing changes:"]
            lines += [f"  {c.count} {c.unit}: {c.description}" for c in self.changes]
            if not self.changes:
                lines.append("  none")
            lines.append(f"  Rows: {self.rows} before, {self.rows_after_changes} after")
        if self.figures:
            lines += ["", "Contents:"]
            lines += [f"  {name}: {value}" for name, value in self.figures.items()]
        for title, items in (
            ("Reconciliation (raw files / saved output):", self.reconciliation),
            ("Expected size of the dataset (published / found):", self.expected),
        ):
            if items:
                lines += ["", title]
                lines += [
                    f"  [{'OK' if item.matches else 'MISMATCH'}] "
                    f"{item.name}: {item.raw} / {item.output}"
                    for item in items
                ]
        if self.limits:
            lines += ["", "Usage limits:", *(f"  - {limit}" for limit in self.limits)]
        if self.supported_analyses:
            lines += ["", f"Supported analyses: {', '.join(self.supported_analyses)}"]
        return "\n".join(lines) + "\n"

    def write(self, directory: Path) -> tuple[Path, Path]:
        """Write <dataset>_quality.json and .txt, replacing any previous report."""
        json_path = directory / f"{self.dataset}_quality.json"
        text_path = directory / f"{self.dataset}_quality.txt"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            json_path.write_text(self.to_json() + "\n", encoding="utf-8")
            text_path.write_text(self.to_text(), encoding="utf-8")
        except OSError as exc:
            raise DatasetError(f"Cannot write the quality report to {directory}: {exc}") from exc
        return json_path, text_path


def build_report(
    frame: pd.DataFrame,
    dataset: str,
    source: Path | str,
    parsed: ParsedSales | None = None,
    extra_columns: Sequence[str] = (),
    table_format: TableFormat = SALES,
) -> QualityReport:
    parsed = parsed or parse_table(frame, table_format)
    times = [column.name for column in table_format.columns if column.kind in ("date", "datetime")]
    dates = parsed.values[times[0]].dropna() if times else pd.Series(dtype="datetime64[ns]")

    def distinct(name):
        return int(parsed.values[name].nunique()) if name in parsed.values else None

    return QualityReport(
        dataset=dataset,
        source=str(source),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        rows=len(frame),
        columns=tuple(map(str, frame.columns)),
        absent_optional_columns=tuple(absent_optional_columns(frame, table_format)),
        stores=distinct("store_id"),
        products=distinct("product_id"),
        first_date=None if dates.empty else dates.min().date().isoformat(),
        last_date=None if dates.empty else dates.max().date().isoformat(),
        issues=tuple(validate_table(frame, table_format, parsed, extra_columns)),
    )
