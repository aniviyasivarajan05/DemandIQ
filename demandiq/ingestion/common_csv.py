"""Adapter for a CSV file that already uses the common sales column names."""

import pandas as pd

from demandiq.ingestion.base import DatasetAdapter, read_csv


class CommonCsvAdapter(DatasetAdapter):
    name = "csv"

    def read(self) -> pd.DataFrame:
        """Read the configured file, or sales.csv when the path is a directory."""
        path = self.path / "sales.csv" if self.path.is_dir() else self.path
        return read_csv(path)
