"""Choose the dataset adapter named in the configuration."""

from pathlib import Path

from demandiq.config import Settings
from demandiq.errors import ConfigurationError
from demandiq.ingestion.base import DatasetAdapter
from demandiq.ingestion.common_csv import CommonCsvAdapter

ADAPTERS: dict[str, type[DatasetAdapter]] = {
    adapter.name: adapter for adapter in (CommonCsvAdapter,)
}


def get_adapter(settings: Settings, path: Path | None = None) -> DatasetAdapter:
    """Build the configured adapter. `path` overrides the configured location."""
    adapter = ADAPTERS.get(settings.dataset)
    if adapter is None:
        raise ConfigurationError(
            f"DEMANDIQ_DATASET must be one of {', '.join(ADAPTERS)}; got {settings.dataset!r}"
        )
    return adapter(path or settings.dataset_path)
