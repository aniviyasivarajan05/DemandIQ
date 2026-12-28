"""Run models over many series, with fallbacks and clipping recorded."""

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

from demandiq.errors import DataValidationError
from demandiq.forecasting.models import SEASON, Model, ModelError, Naive, SeasonalNaive

KEY = ["store_id", "product_id"]
FORECAST_COLUMNS = [*KEY, "date", "model", "forecast", "forecast_origin"]
# Starting worker processes takes seconds, so small jobs run in this process.
MIN_PARALLEL_FITS = 40
MAX_WORKERS = 6


@dataclass(frozen=True)
class Series:
    """Daily sales of one product, or of a total, up to and including the forecast origin."""

    store_id: str
    product_id: str
    history: np.ndarray


def make_series(sales: pd.DataFrame, origin: pd.Timestamp) -> list[Series]:
    """Split sales up to `origin` into one history per product, starting when it was listed."""
    past = sales[sales["is_listed"] & (sales["date"] <= origin)].sort_values([*KEY, "date"])
    series = []
    for (store, product), rows in past.groupby(KEY, observed=True, sort=True):
        dates = rows["date"]
        if dates.iloc[-1] != origin or (dates.diff().iloc[1:] != pd.Timedelta(days=1)).any():
            raise DataValidationError(
                f"{store} {product} needs one row for every day up to {origin:%Y-%m-%d}"
            )
        series.append(Series(store, product, rows["units_sold"].to_numpy("float64")))
    return series


def run_models(
    series: Sequence[Series], models: Sequence[Model], origin: pd.Timestamp, horizon: int,
    parallel: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast every series with every model.

    Returns forecasts in the common format, and diagnostics with one row per series and model:
    the number of clipped days and, where a model failed, the reason and its replacement.
    """
    work = partial(_forecast_series, models=models, horizon=horizon)
    if parallel and len(series) * len(models) >= MIN_PARALLEL_FITS:
        workers = min(MAX_WORKERS, max(1, (os.cpu_count() or 2) // 2))
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(work, series, chunksize=4))
    else:
        results = [work(item) for item in series]

    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon)
    forecasts, diagnostics = [], []
    for item, outcomes in zip(series, results):
        for name, values, clipped, fallback, reason in outcomes:
            forecasts.append((item.store_id, item.product_id, name, values))
            diagnostics.append((item.store_id, item.product_id, name, clipped, fallback, reason))
    stores, products, names, values = zip(*forecasts)
    frame = pd.DataFrame({
        "store_id": np.repeat(stores, horizon), "product_id": np.repeat(products, horizon),
        "date": np.tile(dates, len(forecasts)), "model": np.repeat(names, horizon),
        "forecast": np.concatenate(values), "forecast_origin": origin,
    })
    return frame[FORECAST_COLUMNS], pd.DataFrame(
        diagnostics, columns=[*KEY, "model", "clipped_days", "fallback", "reason"]
    )


def _forecast_series(series: Series, models: Sequence[Model], horizon: int) -> list[tuple]:
    return [(model.name, *forecast_one(model, series.history, horizon)) for model in models]


def forecast_one(
    model: Model, history: np.ndarray, horizon: int
) -> tuple[np.ndarray, int, str | None, str | None]:
    """Return non-negative forecasts, the clipped day count, and any fallback and its reason."""
    fallback = reason = None
    try:
        values = _checked(model, history, horizon)
    except Exception as exc:  # Libraries raise many error types; one series must not stop a run.
        reason = str(exc) if isinstance(exc, ModelError) else f"{type(exc).__name__}: {exc}"
        # Histories under a week are too short even for seasonal naive.
        replacement = SeasonalNaive() if len(history) >= SEASON else Naive()
        values, fallback = _checked(replacement, history, horizon), replacement.name
    return np.maximum(values, 0), int((values < 0).sum()), fallback, reason


def _checked(model: Model, history: np.ndarray, horizon: int) -> np.ndarray:
    values = np.asarray(model.forecast(history, horizon), dtype="float64")
    if values.shape != (horizon,) or not np.isfinite(values).all():
        raise ModelError("returned an incomplete or non-finite forecast")
    return values
