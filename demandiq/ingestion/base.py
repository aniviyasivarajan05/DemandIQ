"""Base class for dataset adapters."""

import csv
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from demandiq.errors import DatasetError, DataValidationError
from demandiq.ingestion.preprocessing import clean_sales
from demandiq.validation.report import QualityReport, build_report
from demandiq.validation.schema import parse_sales


@dataclass(frozen=True)
class SalesData:
    """Typed sales rows with every common column, and the report on their source."""

    frame: pd.DataFrame
    report: QualityReport


class DatasetAdapter(ABC):
    """Reads one kind of dataset. Subclasses set `name` and implement `read`."""

    name: str
    extra_columns: tuple[str, ...] = ()  # Kept alongside the common columns.

    def __init__(self, path: Path):
        self.path = path

    @abstractmethod
    def read(self) -> pd.DataFrame:
        """Return the data with common column names, leaving bad values in place.

        Any row the adapter itself removes or combines must be logged with counts.
        """

    def quality_report(self) -> QualityReport:
        return build_report(self.read(), self.name, self.path, extra_columns=self.extra_columns)

    def load(self, clean: bool = False) -> SalesData:
        """Return valid sales data, or raise DataValidationError.

        By default nothing is repaired. With clean=True, fixable problems are handled by
        preprocessing and every change is listed in the report.
        """
        raw = self.read()
        parsed = parse_sales(raw)
        report = build_report(raw, self.name, self.path, parsed, self.extra_columns)
        if clean:
            frame, changes = clean_sales(raw, self.extra_columns)
            if frame.empty:
                raise DataValidationError(f"{self.path} has no valid rows after cleaning")
            return SalesData(frame, report.with_changes(changes, len(frame)))
        if not report.passed:
            problems = "\n".join(f"  - {issue.message}" for issue in report.errors)
            raise DataValidationError(f"{self.path} is not valid:\n{problems}")
        frame = parsed.values
        for name in self.extra_columns:
            frame[name] = raw[name].array
        return SalesData(frame, report)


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
