"""Choose the dataset adapter named in the configuration."""

from pathlib import Path

from demandiq.config import Settings
from demandiq.errors import ConfigurationError
from demandiq.ingestion.base import DatasetAdapter
from demandiq.ingestion.common_csv import CommonCsvAdapter
from demandiq.ingestion.favorita import FavoritaAdapter
from demandiq.ingestion.instacart import InstacartAdapter
from demandiq.ingestion.m5 import M5Adapter
from demandiq.ingestion.online_retail import OnlineRetailAdapter
from demandiq.ingestion.rossmann import RossmannAdapter

# Datasets read by a single adapter. M5 needs one per store.
ADAPTERS = {
    adapter.name: adapter for adapter in (
        CommonCsvAdapter, FavoritaAdapter, RossmannAdapter, OnlineRetailAdapter, InstacartAdapter)
}
DATASETS = ("csv", "m5", *(name for name in ADAPTERS if name != "csv"))


def get_adapters(settings: Settings, path: Path | None = None) -> list[DatasetAdapter]:
    """Build the configured adapters: one per store for M5, otherwise a single one.

    `path` overrides the configured location.
    """
    path = path or settings.dataset_path
    if settings.dataset == "m5":
        return [M5Adapter(path, store) for store in settings.m5_stores]
    if settings.dataset in ADAPTERS:
        return [ADAPTERS[settings.dataset](path)]
    raise ConfigurationError(
        f"DEMANDIQ_DATASET must be one of {', '.join(DATASETS)}; got {settings.dataset!r}"
    )
