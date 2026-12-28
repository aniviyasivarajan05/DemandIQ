"""Build and save the features of one store."""

import logging
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.errors import ReconciliationError
from demandiq.features.build import TARGET, build_features, feature_columns
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)


def build_store_features(settings: Settings, store: str) -> tuple[Path, int, int]:
    """Save features as Parquet; return the path, row count and number of features."""
    name = f"m5_{store}"
    sales = load_processed(settings, name)
    listed = sales["is_listed"]
    expected = (int(listed.sum()), float(sales.loc[listed, TARGET].sum()))
    logger.info("%d rows left out: product not yet on sale", len(sales) - expected[0])

    features = build_features(sales, settings.forecast_horizon)
    # Saved in the file, so that training can refuse features built for another horizon.
    features.attrs["horizon"] = settings.forecast_horizon
    output = settings.features_dir / f"{name}.parquet"
    with replacing(output) as partial:
        features.to_parquet(partial, index=False, compression="zstd")
        saved = pd.read_parquet(partial, columns=[TARGET])[TARGET]
        actual = (len(saved), float(saved.astype("float64").sum()))
        if actual != expected:
            raise ReconciliationError(
                f"Features for {store} do not match the processed data; {output} was not "
                f"updated. Rows and units: expected {expected}, got {actual}"
            )
    return output, len(features), len(feature_columns(settings.forecast_horizon))
