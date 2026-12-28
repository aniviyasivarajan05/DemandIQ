"""Choose the dataset adapter named in the configuration."""

from pathlib import Path

from demandiq.config import Settings
from demandiq.errors import ConfigurationError
from demandiq.ingestion.base import DatasetAdapter
from demandiq.ingestion.common_csv import CommonCsvAdapter
from demandiq.ingestion.m5 import M5Adapter

DATASETS = ("csv", "m5")


def get_adapters(settings: Settings, path: Path | None = None) -> list[DatasetAdapter]:
    """Build the configured adapters: one per store for M5, otherwise a single one.

    `path` overrides the configured location.
    """
    path = path or settings.dataset_path
    if settings.dataset == "csv":
        return [CommonCsvAdapter(path)]
    if settings.dataset == "m5":
        return [M5Adapter(path, store) for store in settings.m5_stores]
    raise ConfigurationError(
        f"DEMANDIQ_DATASET must be one of {', '.join(DATASETS)}; got {settings.dataset!r}"
    )
