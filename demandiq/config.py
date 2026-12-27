"""Application settings, read from environment variables and an optional .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from demandiq.errors import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    log_level: str
    dataset: str
    dataset_path: Path

    @property
    def m5_dir(self) -> Path:
        return self.data_dir / "raw" / "m5"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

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
    return Settings(
        data_dir=data_dir.resolve(),
        log_level=log_level,
        dataset=dataset,
        dataset_path=dataset_path.resolve(),
    )
