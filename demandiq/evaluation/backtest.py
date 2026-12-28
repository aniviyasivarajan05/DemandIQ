"""Rolling-origin backtest: refit every model before each of several past periods.

Every finished window is saved with a fingerprint of the data, settings, code and library
versions behind it. A later run reuses a window only if its fingerprint is unchanged, so an
interrupted run can continue and results from different settings or data are never combined.
"""

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError
from demandiq.evaluation.backtest_report import summarize_backtest, write_report
from demandiq.features import build
from demandiq.forecasting import ml_models, models, run
from demandiq.forecasting.ml_models import CANDIDATES
from demandiq.forecasting.ml_pipeline import forecast_rows, load_features, load_statistical
from demandiq.forecasting.models import FITTED_MODELS, SIMPLE_MODELS
from demandiq.forecasting.pipeline import error_scales, product_groups, split_dates
from demandiq.forecasting.run import KEY, make_series, run_models
from demandiq.storage import load_processed, processed_path, replacing

logger = logging.getLogger(__name__)

WINDOWS = 5
LIBRARIES = ("numpy", "pandas", "statsmodels", "scikit-learn", "xgboost", "lightgbm")


@dataclass(frozen=True)
class Window:
    """Models learn from sales up to `origin` and forecast `start` to `end`."""

    origin: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def name(self) -> str:
        return f"{self.start:%Y-%m-%d}"


def make_windows(last_date: pd.Timestamp, horizon: int, count: int = WINDOWS) -> list[Window]:
    """Consecutive periods of one horizon, ending just before the final test period."""
    origin = split_dates(last_date, horizon).origin
    windows = []
    for back in reversed(range(count)):
        cutoff = origin - pd.Timedelta(days=back * horizon)
        windows.append(Window(
            cutoff, cutoff + pd.Timedelta(days=1), cutoff + pd.Timedelta(days=horizon)))
    return windows


def backtest_store(settings: Settings, store: str) -> tuple[Path, str]:
    """Run or resume the backtest; return the result directory and a text summary."""
    name, horizon = f"m5_{store}", settings.forecast_horizon
    sales = load_processed(settings, name)[
        ["date", *KEY, "units_sold", "is_listed", "category"]]
    last_date = sales["date"].max()
    split = split_dates(last_date, horizon)
    # The final test period is removed here, so nothing below can use it.
    sales = sales[sales["date"] <= split.validation_end]
    windows = make_windows(last_date, horizon)
    chosen, tuning_start = load_settings_used(settings, name)
    _, sample = load_statistical(settings, name, split)

    inputs = {
        "horizon": horizon, "training_days": settings.training_days, "settings": chosen,
        "sample": sorted(sample),
        "data": [file_hash(processed_path(settings, name)),
                 file_hash(settings.features_dir / f"{name}.parquet")],
        "code": [file_hash(Path(module.__file__)) for module in (build, ml_models, models, run)]
                + [file_hash(Path(__file__))],
        "versions": {library: version(library) for library in LIBRARIES},
    }
    directory = settings.backtests_dir / name
    features = None
    for number, window in enumerate(windows, start=1):
        folder = directory / "windows" / window.name
        fingerprint = make_fingerprint(inputs, window)
        if is_finished(folder, fingerprint):
            logger.info("Window %d of %d (%s): already finished", number, len(windows), window.name)
            continue
        if features is None:
            features = load_features(settings, name, last_date, split.validation_end)
        started = time.perf_counter()
        record = run_window(window, sales, features, sample, chosen, settings, folder)
        # Written last: a window without this file is unfinished.
        record |= {"fingerprint": fingerprint, "files": {
            file: file_hash(folder / file) for file in ("forecasts.parquet", "products.parquet")}}
        with replacing(folder / "window.json") as partial:
            partial.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        logger.info("Window %d of %d (%s): finished in %.0f seconds",
                    number, len(windows), window.name, time.perf_counter() - started)

    actuals = sales[sales["date"] > windows[0].origin].astype(
        {"store_id": str, "product_id": str})[[*KEY, "date", "units_sold"]]
    results = [load_window(directory / "windows" / window.name) for window in windows]
    tables = summarize_backtest(results, actuals, sample, tuning_start)
    summary = write_report(directory, store, tables, results, tuning_start)
    return directory, summary


def load_settings_used(settings: Settings, name: str) -> tuple[dict[str, dict], str]:
    """Return the saved settings of each machine learning model and the tuning start date."""
    path = settings.models_dir / name / "run.json"
    advice = "Run `python -m demandiq train-models` first"
    if not path.is_file():
        raise DatasetError(f"Model settings not found: {path}. {advice}")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["horizon"] != settings.forecast_horizon:
        raise DatasetError(f"{path} was made for another forecast horizon. {advice}")
    return {item["model"]: item["settings"] for item in saved["models"]}, saved["tuning"]["start"]


def run_window(
    window: Window, sales: pd.DataFrame, features: pd.DataFrame, sample: set[str],
    chosen: dict[str, dict], settings: Settings, folder: Path,
) -> dict:
    """Refit every model on sales up to the origin and save its forecasts of the window."""
    horizon = settings.forecast_horizon
    products = make_series(sales, window.origin)
    sampled = [item for item in products if item.product_id in sample]
    forecasts, log = [], []

    for model in (*SIMPLE_MODELS, *FITTED_MODELS):
        fitted = model in FITTED_MODELS
        started = time.perf_counter()
        frame, diagnostics = run_models(
            sampled if fitted else products, [model], window.origin, horizon, parallel=fitted)
        seconds = time.perf_counter() - started
        failed = diagnostics.dropna(subset=["fallback"])
        forecasts.append(frame)
        log.append({
            "model": model.name, "series": len(diagnostics), "seconds": round(seconds, 2),
            "clipped_days": int(diagnostics["clipped_days"].sum()), "fallbacks": len(failed),
            "reasons": failed.groupby("reason").size().to_dict(),
        })

    # Only products with sales history before the origin can be compared across models.
    known = features["product_id"].isin([item.product_id for item in products])
    target = features[known & features["date"].between(window.start, window.end)]
    history = features[features["date"] <= window.origin]
    if settings.training_days is not None:
        first = window.origin - pd.Timedelta(days=settings.training_days - 1)
        history = history[history["date"] >= first]
    for kind, _ in CANDIDATES:
        if kind.name not in chosen:
            continue
        started = time.perf_counter()
        model = kind(dict(chosen[kind.name]), horizon).fit(history)
        frame, clipped = forecast_rows(model, target, window.origin)
        forecasts.append(frame)
        log.append({
            "model": kind.name, "series": frame["product_id"].nunique(),
            "seconds": round(time.perf_counter() - started, 2), "clipped_days": clipped,
            "fallbacks": 0, "reasons": {}, "rows_used": model.rows_used,
        })

    groups = product_groups(sales, products).merge(error_scales(products), on=KEY)
    for file, table in (("forecasts.parquet", pd.concat(forecasts, ignore_index=True)),
                        ("products.parquet", groups)):
        with replacing(folder / file) as partial:
            table.to_parquet(partial, index=False, compression="zstd")
    return {
        "window": window.name, "origin": f"{window.origin:%Y-%m-%d}", "end": f"{window.end:%Y-%m-%d}",
        "training_start": f"{history['date'].min():%Y-%m-%d}",
        "training_end": f"{history['date'].max():%Y-%m-%d}", "training_rows": len(history),
        "products": len(products), "sample_products": len(sampled), "models": log,
    }


def make_fingerprint(inputs: dict, window: Window) -> str:
    content = json.dumps(
        {**inputs, "window": [str(window.origin), str(window.start), str(window.end)]},
        sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def file_hash(path: Path) -> str:
    if not path.is_file():
        return "missing"
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def is_finished(folder: Path, fingerprint: str) -> bool:
    """Whether the window was completed with these inputs and its files are unchanged."""
    try:
        record = json.loads((folder / "window.json").read_text(encoding="utf-8"))
        return record["fingerprint"] == fingerprint and all(
            file_hash(folder / file) == expected for file, expected in record["files"].items())
    except (OSError, ValueError, KeyError):
        return False


def load_window(folder: Path) -> dict:
    record = json.loads((folder / "window.json").read_text(encoding="utf-8"))
    return {**record, "forecasts": pd.read_parquet(folder / "forecasts.parquet"),
            "groups": pd.read_parquet(folder / "products.parquet")}
