"""Application settings, read from environment variables and an optional .env file."""

import os
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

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


# Service levels outside this range would need more past forecast errors than there are.
SERVICE_LEVELS = (0.5, 0.99)


@dataclass(frozen=True)
class Assumptions:
    """Inventory inputs that M5 does not record. They are assumed, not measured."""

    lead_time_days: int = 7
    review_period_days: int = 7
    service_level: float = 0.95
    ordering_cost: float = 5.0  # Per order of one product, in the currency of the prices.
    holding_rate: float = 0.25  # Per year, as a share of unit cost.
    unit_cost_share: float = 0.7  # Unit cost as a share of price.
    pack_size: int = 6  # Orders are whole packs.
    minimum_order: int = 6  # Units.
    cover_limit_days: int = 84  # An order may not raise stock above this many days of demand.
    cover_limit_days_food: int = 42
    order_budget: float | None = None  # For all orders of one review. None means no limit.
    salvage_share: float = 0.5  # What an unsold unit is worth, as a share of unit cost.
    selling_period_days: int = 7  # Of the single-period calculation.
    fixed_cover_weeks: float = 4.0  # Of the simple policy that the simulation compares with.

    @property
    def protection_days(self) -> int:
        """Days that stock must last: until the next review, and then until delivery."""
        return self.lead_time_days + self.review_period_days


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
    assumptions: Assumptions
    stock_path: Path | None  # None means the default file of each store.
    simulation_runs: int
    simulation_days: int
    # Left out of the text form of the settings, because they contain passwords.
    database_url: str | None = field(default=None, repr=False)
    test_database_url: str | None = field(default=None, repr=False)
    cors_origins: tuple[str, ...] = ()
    simulations_per_minute: int = 30
    api_url: str = "http://127.0.0.1:8000"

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

    @property
    def inventory_dir(self) -> Path:
        return self.data_dir / "inventory"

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
    stock_path = (values.get("DEMANDIQ_STOCK_PATH") or "").strip()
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
        assumptions=_assumptions(values),
        stock_path=(PROJECT_ROOT / stock_path).resolve() if stock_path else None,
        simulation_runs=_whole(values, "DEMANDIQ_SIMULATION_RUNS", 100, 2, 1_000),
        simulation_days=_whole(values, "DEMANDIQ_SIMULATION_DAYS", 84, 1, 364),
        database_url=_database_url(values, "DEMANDIQ_DATABASE_URL"),
        test_database_url=_database_url(values, "DEMANDIQ_TEST_DATABASE_URL"),
        cors_origins=_origins(values),
        simulations_per_minute=_whole(values, "DEMANDIQ_SIMULATIONS_PER_MINUTE", 30, 1, 10_000),
        api_url=_api_url(values),
    )


def _api_url(values: dict) -> str:
    """The address at which the dashboard finds the API, without a slash at the end."""
    url = (values.get("DEMANDIQ_API_URL") or "http://127.0.0.1:8000").strip().rstrip("/")
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
        valid = valid and not (parts.username or parts.password or parts.query or parts.fragment)
    except ValueError:
        valid = False
    if not valid:
        raise ConfigurationError("DEMANDIQ_API_URL must look like http://127.0.0.1:8000")
    return url


def _database_url(values: dict, name: str) -> str | None:
    """Name the driver in a PostgreSQL address. Errors never repeat the address itself."""
    url = (values.get(name) or "").strip()
    if not url:
        return None
    scheme, separator, rest = url.partition("://")
    if not separator or not rest or scheme not in ("postgres", "postgresql", "postgresql+psycopg"):
        raise ConfigurationError(
            f"{name} must look like postgresql://user:password@host:5432/database")
    return f"postgresql+psycopg://{rest}"


def _origins(values: dict) -> tuple[str, ...]:
    text = values.get("DEMANDIQ_CORS_ORIGINS")
    text = "http://localhost:8501" if text is None else text
    origins = tuple(part.strip().rstrip("/") for part in text.split(",") if part.strip())
    for origin in origins:
        if not origin.startswith(("http://", "https://")) or "*" in origin:
            raise ConfigurationError(
                "DEMANDIQ_CORS_ORIGINS must list full addresses such as https://example.com, "
                f"without wildcards; got {origin!r}")
    return origins


def _whole(values: dict, name: str, fallback: int, low: int, high: int) -> int:
    text = (values.get(name) or str(fallback)).strip()
    if not text.isdecimal() or not low <= int(text) <= high:
        raise ConfigurationError(f"{name} must be a whole number from {low} to {high}; got {text!r}")
    return int(text)


def _assumptions(values: dict) -> Assumptions:
    default = Assumptions()

    def days(name, fallback):
        text = (values.get(name) or str(fallback)).strip()
        if not text.isdecimal():
            raise ConfigurationError(f"{name} must be a whole number of days, 0 or more; got {text!r}")
        return int(text)

    def number(name, fallback, allowed, valid):
        text = (values.get(name) or str(fallback)).strip()
        try:
            value = float(text)
        except ValueError:
            value = float("nan")
        if not isfinite(value) or not valid(value):
            raise ConfigurationError(f"{name} must be {allowed}; got {text!r}")
        return value

    low, high = SERVICE_LEVELS
    assumptions = Assumptions(
        lead_time_days=days("DEMANDIQ_LEAD_TIME_DAYS", default.lead_time_days),
        review_period_days=days("DEMANDIQ_REVIEW_PERIOD_DAYS", default.review_period_days),
        service_level=number(
            "DEMANDIQ_SERVICE_LEVEL", default.service_level, f"a number from {low} to {high}",
            lambda value: low <= value <= high),
        ordering_cost=number(
            "DEMANDIQ_ORDERING_COST", default.ordering_cost, "a number above 0",
            lambda value: value > 0),
        holding_rate=number(
            "DEMANDIQ_HOLDING_RATE", default.holding_rate, "a number above 0, such as 0.25",
            lambda value: value > 0),
        unit_cost_share=number(
            "DEMANDIQ_UNIT_COST_SHARE", default.unit_cost_share, "a number above 0 and up to 1",
            lambda value: 0 < value <= 1),
        pack_size=_whole(values, "DEMANDIQ_PACK_SIZE", default.pack_size, 1, 10_000),
        minimum_order=_whole(values, "DEMANDIQ_MINIMUM_ORDER", default.minimum_order, 1, 100_000),
        cover_limit_days=_whole(
            values, "DEMANDIQ_COVER_LIMIT_DAYS", default.cover_limit_days, 1, 3_650),
        cover_limit_days_food=_whole(
            values, "DEMANDIQ_COVER_LIMIT_DAYS_FOOD", default.cover_limit_days_food, 1, 3_650),
        order_budget=number(
            "DEMANDIQ_ORDER_BUDGET", 0, "a number, 0 or more, or blank for no limit",
            lambda value: value >= 0) if (values.get("DEMANDIQ_ORDER_BUDGET") or "").strip() else None,
        salvage_share=number(
            "DEMANDIQ_SALVAGE_SHARE", default.salvage_share, "a number from 0 to below 1",
            lambda value: 0 <= value < 1),
        selling_period_days=_whole(
            values, "DEMANDIQ_SELLING_PERIOD_DAYS", default.selling_period_days, 1, MAX_HORIZON),
        fixed_cover_weeks=number(
            "DEMANDIQ_FIXED_COVER_WEEKS", default.fixed_cover_weeks, "a number above 0",
            lambda value: value > 0),
    )
    if assumptions.protection_days < 1:
        raise ConfigurationError(
            "DEMANDIQ_LEAD_TIME_DAYS and DEMANDIQ_REVIEW_PERIOD_DAYS must add up to at least 1 day")
    return assumptions


def _model(values: dict, name: str, default: str) -> str:
    model = (values.get(name) or default).strip().lower()
    if model not in FORECAST_MODELS:
        raise ConfigurationError(
            f"{name} must be one of {', '.join(FORECAST_MODELS)}; got {model!r}")
    return model
