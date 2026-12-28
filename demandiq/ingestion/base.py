"""Base class for dataset adapters."""

import csv
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from demandiq.errors import DatasetError, DataValidationError
from demandiq.ingestion.preprocessing import clean_sales
from demandiq.validation.checks import Issue, validate_table
from demandiq.validation.report import Change, QualityReport, build_report
from demandiq.validation.schema import SALES, ParsedSales, TableFormat, parse_table


@dataclass(frozen=True)
class SalesData:
    """Typed rows with every column of their format, and the report on their source."""

    frame: pd.DataFrame
    report: QualityReport


@dataclass(frozen=True)
class Details:
    """What an adapter adds after validation: derived columns, removed rows and findings."""

    frame: pd.DataFrame
    changes: tuple[Change, ...] = ()
    issues: tuple[Issue | None, ...] = ()  # None entries are ignored.
    figures: dict[str, int | float | str] | None = None


class DatasetAdapter(ABC):
    """Reads one kind of dataset. Subclasses set `name` and implement `read`.

    Datasets that do not record daily units per product also set their own `format`.
    """

    name: str
    format: TableFormat = SALES
    limits: tuple[str, ...] = ()  # What users must know before analysing the data.
    extra_columns: tuple[str, ...] = ()  # Kept alongside the common columns.

    def __init__(self, path: Path):
        self.path = path

    @abstractmethod
    def read(self) -> pd.DataFrame:
        """Return the data with the column names of its format, leaving bad values in place.

        Any row the adapter itself removes or combines must be logged with counts.
        """

    def add_details(self, frame: pd.DataFrame) -> Details:
        """Extend valid, typed data. Called only when validation found no errors."""
        return Details(frame)

    def save(self, paths: list[Path]) -> QualityReport:
        """Write valid data to the given Parquet files, one for each name in `outputs`."""
        data = self.load()
        data.frame.to_parquet(paths[0], index=False, compression="zstd")
        return data.report

    @property
    def outputs(self) -> tuple[str, ...]:
        return (self.name,)

    def quality_report(self) -> QualityReport:
        return self._check(self.read())[1]

    def _check(
        self, raw: pd.DataFrame, parsed: ParsedSales | None = None
    ) -> tuple[pd.DataFrame, QualityReport]:
        """Return typed data and its report. Details are added only to valid data."""
        parsed = parsed or parse_table(raw, self.format)
        report = replace(
            build_report(raw, self.name, self.path, parsed, self.extra_columns, self.format),
            limits=self.limits,
        )
        frame = parsed.values
        if not report.passed:
            return frame, report
        for name in self.extra_columns:
            frame[name] = raw[name].array
        details = self.add_details(frame)
        issues = tuple(issue for issue in details.issues if issue)
        report = replace(
            report, issues=report.issues + issues, figures=details.figures or {})
        if details.changes:
            report = report.with_changes(list(details.changes), len(details.frame))
        return details.frame, report

    def load(self, clean: bool = False) -> SalesData:
        """Return valid sales data, or raise DataValidationError.

        By default nothing is repaired. With clean=True, fixable problems are handled by
        preprocessing and every change is listed in the report.
        """
        if clean and self.format is not SALES:
            raise DatasetError(f"Automatic cleaning is not available for {self.name}")
        raw = self.read()
        parsed = parse_table(raw, self.format)
        if clean:
            report = build_report(raw, self.name, self.path, parsed, self.extra_columns)
            frame, changes = clean_sales(raw, self.extra_columns)
            if frame.empty:
                raise DataValidationError(f"{self.path} has no valid rows after cleaning")
            return SalesData(frame, report.with_changes(changes, len(frame)))
        frame, report = self._check(raw, parsed)
        raise_errors(self.path, report.issues)
        return SalesData(frame, report)


def raise_errors(path: Path, issues: Iterable[Issue]) -> None:
    problems = [f"  - {issue.message}" for issue in issues if issue.severity == "error"]
    if problems:
        raise DataValidationError(f"{path} is not valid:\n" + "\n".join(problems))


def read_table(path: Path, table_format: TableFormat, columns: dict[str, str]) -> pd.DataFrame:
    """Read a small supporting CSV file and return it typed, or raise if it is not valid.

    `columns` maps the names in the file to the names in the format.
    """
    raw = read_csv(path)
    require_columns(path, raw.columns, list(columns))
    raw = raw[list(columns)].rename(columns=columns)
    parsed = parse_table(raw, table_format)
    raise_errors(path, validate_table(raw, table_format, parsed))
    return parsed.values


def require_columns(path: Path, found, required: list[str]) -> None:
    absent = [name for name in required if name not in found]
    if absent:
        raise DatasetError(f"{path} is missing required columns: {', '.join(absent)}")


def read_csv(path: Path) -> pd.DataFrame:
    """Read a UTF-8 CSV as text, so validation sees exactly what the file contains.

    Blank lines are kept as empty rows, and rows with too many fields raise an error.
    """
    read_header(path)
    with csv_errors(path):
        return pd.read_csv(
            path, dtype="string", keep_default_na=False, index_col=False,
            skip_blank_lines=False, encoding="utf-8-sig",
        )


def read_header(path: Path) -> list[str]:
    """Return the column names, raising an error if any is repeated."""
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}")
    with csv_errors(path), path.open(encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file), [])
    repeated = sorted({name for name in header if header.count(name) > 1})
    if repeated:
        raise DatasetError(f"{path} has repeated column names: {', '.join(repeated)}")
    return header


@contextmanager
def csv_errors(path: Path) -> Iterator[None]:
    """Turn failures while reading `path` into a DatasetError."""
    try:
        with warnings.catch_warnings():
            # pandas only warns when it discards the extra fields of a first row.
            warnings.simplefilter("error", pd.errors.ParserWarning)
            yield
    except pd.errors.EmptyDataError as exc:
        raise DatasetError(f"{path} is empty") from exc
    except pd.errors.ParserWarning as exc:
        raise DatasetError(
            f"{path} is not a well-formed CSV: the first row has more fields than the header"
        ) from exc
    except (pd.errors.ParserError, csv.Error) as exc:
        raise DatasetError(f"{path} is not a well-formed CSV: {str(exc).strip()}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetError(f"{path} is not UTF-8 text; save it as a UTF-8 CSV") from exc
    except OSError as exc:
        raise DatasetError(f"Cannot read {path}: {exc}") from exc
