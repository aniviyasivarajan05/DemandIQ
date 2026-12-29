import logging

import pytest


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Isolate tests from the developer's environment and from each other's logging."""
    for name in ("DATA_DIR", "LOG_LEVEL", "DATASET", "DATASET_PATH", "M5_STORES",
                 "FORECAST_HORIZON", "TRAINING_DAYS", "LEAD_TIME_DAYS", "REVIEW_PERIOD_DAYS",
                 "SERVICE_LEVEL", "ORDERING_COST", "HOLDING_RATE", "UNIT_COST_SHARE", "STOCK_PATH",
                 "PACK_SIZE", "MINIMUM_ORDER", "COVER_LIMIT_DAYS", "COVER_LIMIT_DAYS_FOOD",
                 "ORDER_BUDGET", "SALVAGE_SHARE", "SELLING_PERIOD_DAYS", "FIXED_COVER_WEEKS",
                 "SIMULATION_RUNS", "SIMULATION_DAYS", "CORS_ORIGINS", "API_URL",
                 "SIMULATIONS_PER_MINUTE"):
        monkeypatch.delenv(f"DEMANDIQ_{name}", raising=False)
    # Blank wins over .env, so no test can reach the real database.
    monkeypatch.setenv("DEMANDIQ_DATABASE_URL", "")
    logger = logging.getLogger("demandiq")
    logger.handlers.clear()
    yield
    logger.handlers.clear()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
