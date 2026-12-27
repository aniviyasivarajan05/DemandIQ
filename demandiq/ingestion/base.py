"""Base class for dataset adapters."""

import csv
import warnings
from abc import ABC, abstractmethod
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

    def __init__(self, path: Path):
        self.path = path

    @abstractmethod
    def read(self) -> pd.DataFrame:
        """Return the data with common column names, leaving bad values in place.

        Any row the adapter itself removes or combines must be logged with counts.
        """

    def quality_report(self) -> QualityReport:
        return build_report(self.read(), self.name, self.path)

    def load(self, clean: bool = False) -> SalesData:
        """Return valid sales data, or raise DataValidationError.

        By default nothing is repaired. With clean=True, fixable problems are handled by
        preprocessing and every change is listed in the report.
        """
        raw = self.read()
        report = build_report(raw, self.name, self.path)
        if clean:
            frame, changes = clean_sales(raw)
            if frame.empty:
                raise DataValidationError(f"{self.path} has no valid rows after cleaning")
            return SalesData(frame, report.with_changes(changes, len(frame)))
        if not report.passed:
            problems = "\n".join(f"  - {issue.message}" for issue in report.errors)
            raise DataValidationError(f"{self.path} is not valid:\n{problems}")
        return SalesData(parse_sales(raw).values, report)


def read_csv(path: Path) -> pd.DataFrame:
    """Read a UTF-8 CSV as text, so validation sees exactly what the file contains.

    Blank lines are kept as empty rows, and rows with too many fields raise an error.
    """
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}")
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            header = next(csv.reader(file), [])
        repeated = sorted({name for name in header if header.count(name) > 1})
        if repeated:
            raise DatasetError(f"{path} has repeated column names: {', '.join(repeated)}")
        with warnings.catch_warnings():
            # pandas only warns when it discards the extra fields of a first row.
            warnings.simplefilter("error", pd.errors.ParserWarning)
            return pd.read_csv(
                path, dtype="string", keep_default_na=False, index_col=False,
                skip_blank_lines=False, encoding="utf-8-sig",
            )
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
