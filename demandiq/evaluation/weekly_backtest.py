"""Backtest LightGBM with one model per forecast week, next to the existing models.

A single model for the whole horizon can only use sales that are a full horizon old. Here the
model of week 1 may use sales from 7 days before the target date, week 2 from 14 days, and so
on, so nearer weeks see newer sales and no week sees a sale after the forecast origin.

The existing models are not run again: `backtest_store` supplies their saved windows. Every
result saved here has a fingerprint that includes the fingerprint of the window it is compared
with, so a change of data, settings or library versions invalidates both.
"""

import hashlib
import json
import logging
import time
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.evaluation.backtest import (
    Window, backtest_store, file_hash, is_finished, load_settings_used, load_window, make_windows,
)
from demandiq.evaluation.backtest_report import BASELINE, summarize_backtest, write_report
from demandiq.features.build import EVENTS, GROUPS, build_features
from demandiq.forecasting import ml_pipeline
from demandiq.forecasting.ml_models import LightGbm
from demandiq.forecasting.ml_pipeline import forecast_rows, load_statistical, tune
from demandiq.forecasting.pipeline import error_scales, split_dates
from demandiq.forecasting.run import KEY, make_series
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)

BLEND = "blend_50_50"
REVENUE_DAYS = 28


class WeeklyLightGbm(LightGbm):
    name = "lightgbm_weekly"


def forecast_weeks(horizon: int) -> range:
    return range(1, -(-horizon // 7) + 1)


def week_dates(window: Window, week: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last target date of a forecast week, within the window."""
    first = window.start + pd.Timedelta(days=7 * (week - 1))
    return first, min(first + pd.Timedelta(days=6), window.end)


def backtest_weekly(settings: Settings, store: str) -> tuple[Path, str]:
    """Run or resume the weekly models; return the result directory and a text summary."""
    base_directory, _ = backtest_store(settings, store)
    name, horizon = f"m5_{store}", settings.forecast_horizon
    sales = load_processed(settings, name)[
        ["date", *KEY, "units_sold", "price", "snap", "is_listed", *GROUPS, *EVENTS]]
    last_date = sales["date"].max()
    split = split_dates(last_date, horizon)
    # The final test period is removed here, so nothing below can use it.
    sales = sales[sales["date"] <= split.validation_end]
    windows = make_windows(last_date, horizon)
    chosen, tuning_start = load_settings_used(settings, name)
    _, sample = load_statistical(settings, name, split)
    base = {window.name: load_window(base_directory / "windows" / window.name)
            for window in windows}
    tuning_window = next(window for window in windows if window.name == tuning_start)

    directory = base_directory / "weekly"
    code = [file_hash(Path(__file__)), file_hash(Path(ml_pipeline.__file__))]
    rounds, parts = {}, {window.name: [] for window in windows}
    for week in forecast_weeks(horizon):
        features = None

        folder = directory / "rounds" / f"week_{week}"
        fingerprint = make_fingerprint(base[tuning_start]["fingerprint"], code, week)
        if not is_finished(folder, fingerprint):
            features = build_features(sales, 7 * week)
            save(folder, fingerprint, choose_rounds(
                features, sales, tuning_window, week, chosen["lightgbm"], settings.training_days))
        week_settings = load_record(folder)["settings"]
        rounds[week] = week_settings["rounds"]

        for window in windows:
            folder = directory / "windows" / window.name / f"week_{week}"
            fingerprint = make_fingerprint(
                base[window.name]["fingerprint"], code, week, week_settings)
            if is_finished(folder, fingerprint):
                logger.info("Week %d, window %s: already finished", week, window.name)
            else:
                if features is None:
                    features = build_features(sales, 7 * week)
                products = base[window.name]["groups"]["product_id"]
                frame, record = run_week(
                    features, window, week, products, week_settings, settings.training_days)
                save(folder, fingerprint, record, frame)
                logger.info("Week %d, window %s: finished in %.0f seconds",
                            week, window.name, record["seconds"])
            parts[window.name].append(folder)

    results = [
        add_models(base[window.name], parts[window.name], recent_revenue(sales, window.origin))
        for window in windows
    ]
    actuals = sales[sales["date"] > windows[0].origin].astype(
        {"store_id": str, "product_id": str})[[*KEY, "date", "units_sold"]]
    tables = summarize_backtest(results, actuals, sample, tuning_start)
    note = (
        f"{WeeklyLightGbm.name} has one model per forecast week and keeps the LightGBM settings. "
        "Boosting rounds were chosen on the tuning window: "
        + ", ".join(f"week {week} {count}" for week, count in rounds.items())
        + f". {BLEND} is the plain average of {WeeklyLightGbm.name} and {BASELINE}."
    )
    return directory, write_report(directory, store, tables, results, tuning_start, note)


def choose_rounds(
    features: pd.DataFrame, sales: pd.DataFrame, window: Window, week: int, chosen: dict,
    training_days: int | None,
) -> dict:
    """Pick the boosting rounds of one week's model on that week of the tuning window."""
    first, last = week_dates(window, week)
    history = training_rows(features, window, training_days)
    target = features[features["date"].between(first, last)]
    option = {key: value for key, value in chosen.items() if key != "rounds"}
    settings, records = tune(
        WeeklyLightGbm, [option], history, target,
        error_scales(make_series(sales, window.origin)), 7 * week)
    return {"week": week, "settings": settings, "tuning_start": f"{first:%Y-%m-%d}",
            "tuning_end": f"{last:%Y-%m-%d}", "training_end": f"{history['date'].max():%Y-%m-%d}",
            "tuning_rmsse": float(records[0]["rmsse"])}


def run_week(
    features: pd.DataFrame, window: Window, week: int, products: pd.Series, chosen: dict,
    training_days: int | None,
) -> tuple[pd.DataFrame, dict]:
    """Train one week's model on rows up to the origin and forecast that week.

    `features` must have been built for a horizon of 7 * `week` days.
    """
    first, last = week_dates(window, week)
    history = training_rows(features, window, training_days)
    target = features[
        features["date"].between(first, last) & features["product_id"].isin(products)]
    started = time.perf_counter()
    model = WeeklyLightGbm(dict(chosen), 7 * week).fit(history)
    frame, clipped = forecast_rows(model, target, window.origin)
    return frame, {
        "week": week, "start": f"{first:%Y-%m-%d}", "end": f"{last:%Y-%m-%d}",
        "training_end": f"{history['date'].max():%Y-%m-%d}", "training_rows": len(history),
        "settings": chosen, "clipped_days": clipped,
        "seconds": round(time.perf_counter() - started, 2),
    }


def training_rows(
    features: pd.DataFrame, window: Window, training_days: int | None
) -> pd.DataFrame:
    history = features[features["date"] <= window.origin]
    if training_days is not None:
        first = window.origin - pd.Timedelta(days=training_days - 1)
        history = history[history["date"] >= first]
    return history


def recent_revenue(sales: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Revenue of each product in the 28 days up to the forecast origin."""
    first = origin - pd.Timedelta(days=REVENUE_DAYS - 1)
    recent = sales[sales["date"].between(first, origin) & sales["is_listed"]]
    revenue = (recent["units_sold"] * recent["price"]).rename("revenue")
    table = revenue.groupby([recent[key].astype(str) for key in KEY]).sum().reset_index()
    return table


def add_models(base: dict, folders: list[Path], revenue: pd.DataFrame) -> dict:
    """Add the weekly model, the blend and the revenue weights to a saved window."""
    weekly = pd.concat(
        [pd.read_parquet(folder / "forecasts.parquet") for folder in folders], ignore_index=True)
    records = [load_record(folder) for folder in folders]
    average = base["forecasts"][base["forecasts"]["model"] == BASELINE]
    blend = weekly.merge(
        average[[*KEY, "date", "forecast"]], on=[*KEY, "date"], suffixes=("", "_average"),
        validate="1:1")
    blend["forecast"] = (blend["forecast"] + blend.pop("forecast_average")) / 2
    log = {entry["model"]: entry for entry in base["models"]}
    seconds = sum(record["seconds"] for record in records)
    count = weekly["product_id"].nunique()
    added = [
        {"model": WeeklyLightGbm.name, "series": count, "seconds": seconds, "fallbacks": 0,
         "reasons": {}, "clipped_days": sum(record["clipped_days"] for record in records)},
        {"model": BLEND, "series": count, "seconds": seconds + log[BASELINE]["seconds"],
         "fallbacks": 0, "reasons": {}, "clipped_days": 0},
    ]
    return {
        **base, "models": [*base["models"], *added],
        "forecasts": pd.concat(
            [base["forecasts"], weekly, blend.assign(model=BLEND)], ignore_index=True),
        "groups": base["groups"].merge(revenue, on=KEY, how="left", validate="1:1"),
    }


def make_fingerprint(*inputs) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def save(folder: Path, fingerprint: str, record: dict, forecasts: pd.DataFrame | None = None):
    """Save a result, writing the record that marks it as finished last."""
    files = {}
    if forecasts is not None:
        with replacing(folder / "forecasts.parquet") as partial:
            forecasts.to_parquet(partial, index=False, compression="zstd")
        files["forecasts.parquet"] = file_hash(folder / "forecasts.parquet")
    with replacing(folder / "window.json") as partial:
        partial.write_text(json.dumps(
            {**record, "fingerprint": fingerprint, "files": files}, indent=2) + "\n",
            encoding="utf-8")


def load_record(folder: Path) -> dict:
    return json.loads((folder / "window.json").read_text(encoding="utf-8"))
