"""Application settings, read from environment variables and an optional .env file."""

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import dotenv_values

from demandiq.errors import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Keeps every recent lag shorter than the one-year lag.
MAX_HORIZON = 329
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# Models that can forecast every product. ETS and ARIMA run only on a product sample.
FORECAST_MODELS = (
    "blend_50_50", "lightgbm_weekly", "lightgbm", "xgboost", "random_forest",
    "moving_average_28", "seasonal_naive", "naive",
)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    log_level: str
    dataset: str
    dataset_path: Path
    m5_stores: tuple[str, ...]
    forecast_horizon: int
    training_days: int | None
    default_model: str
    fallback_model: str

    @property
    def m5_dir(self) -> Path:
        if self.dataset == "m5":
            return self.dataset_path
        return self.data_dir / "raw" / "m5"

    def for_dataset(self, dataset: str | None) -> "Settings":
        """Return settings that use another dataset from its default location.

        The configured path belongs to the configured dataset, so it is not carried over.
        """
        dataset = (dataset or self.dataset).strip().lower()
        if dataset == self.dataset:
            return self
        return replace(self, dataset=dataset, dataset_path=self.data_dir / "raw" / dataset)

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features"

    @property
    def forecasts_dir(self) -> Path:
        return self.data_dir / "forecasts"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def backtests_dir(self) -> Path:
        return self.data_dir / "backtests"

    def create_directories(self) -> None:
        try:
            self.m5_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ConfigurationError(
                f"Cannot create data directory {self.m5_dir}: {exc}"
            ) from exc


def load_settings(env_file: Path = PROJECT_ROOT / ".env") -> Settings:
    """Build settings. Environment variables win over .env, which wins over defaults."""
    values = {**dotenv_values(env_file), **os.environ}

    log_level = (values.get("DEMANDIQ_LOG_LEVEL") or "INFO").strip().upper()
    if log_level not in LOG_LEVELS:
        raise ConfigurationError(
            f"DEMANDIQ_LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}; got {log_level!r}"
        )

    # Relative paths are resolved from the project root, not the current directory.
    data_dir = PROJECT_ROOT / (values.get("DEMANDIQ_DATA_DIR") or "data").strip()
    dataset = (values.get("DEMANDIQ_DATASET") or "csv").strip().lower()
    configured_path = (values.get("DEMANDIQ_DATASET_PATH") or "").strip()
    dataset_path = PROJECT_ROOT / configured_path if configured_path else data_dir / "raw" / dataset
    stores = (values.get("DEMANDIQ_M5_STORES") or "CA_1").upper().split(",")
    m5_stores = tuple(dict.fromkeys(store.strip() for store in stores if store.strip()))
    if not m5_stores:
        raise ConfigurationError("DEMANDIQ_M5_STORES must list at least one store, such as CA_1")
    horizon = (values.get("DEMANDIQ_FORECAST_HORIZON") or "28").strip()
    if not horizon.isdecimal() or not 1 <= int(horizon) <= MAX_HORIZON:
        raise ConfigurationError(
            f"DEMANDIQ_FORECAST_HORIZON must be a whole number of days from 1 to {MAX_HORIZON}; "
            f"got {horizon!r}"
        )
    training_days = (values.get("DEMANDIQ_TRAINING_DAYS") or "").strip()
    if training_days and (not training_days.isdecimal() or int(training_days) < 1):
        raise ConfigurationError(
            "DEMANDIQ_TRAINING_DAYS must be a whole number of days, or blank for all history; "
            f"got {training_days!r}"
        )
    default_model = _model(values, "DEMANDIQ_DEFAULT_MODEL", "blend_50_50")
    fallback_model = _model(values, "DEMANDIQ_FALLBACK_MODEL", "moving_average_28")
    return Settings(
        data_dir=data_dir.resolve(),
        log_level=log_level,
        dataset=dataset,
        dataset_path=dataset_path.resolve(),
        m5_stores=m5_stores,
        forecast_horizon=int(horizon),
        training_days=int(training_days) if training_days else None,
        default_model=default_model,
        fallback_model=fallback_model,
    )


def _model(values: dict, name: str, default: str) -> str:
    model = (values.get(name) or default).strip().lower()
    if model not in FORECAST_MODELS:
        raise ConfigurationError(
            f"{name} must be one of {', '.join(FORECAST_MODELS)}; got {model!r}")
    return model
