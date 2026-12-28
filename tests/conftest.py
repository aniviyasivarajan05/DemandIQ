import logging

import pytest


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Isolate tests from the developer's environment and from each other's logging."""
    for name in ("DATA_DIR", "LOG_LEVEL", "DATASET", "DATASET_PATH", "M5_STORES",
                 "FORECAST_HORIZON", "TRAINING_DAYS"):
        monkeypatch.delenv(f"DEMANDIQ_{name}", raising=False)
    logger = logging.getLogger("demandiq")
    logger.handlers.clear()
    yield
    logger.handlers.clear()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
