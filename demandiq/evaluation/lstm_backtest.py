"""Backtest the LSTM on the same windows as the existing models.

The settings and the number of epochs are chosen once, on the tuning window that the other machine
learning models also used. The model is then trained again before every window. Trials and windows
are saved as they finish, with a fingerprint of their inputs, so an interrupted run can continue.
"""

import json
import logging
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.evaluation.backtest import (
    Window, file_hash, is_finished, load_settings_used, make_windows,
)
from demandiq.evaluation.backtest_report import summarize_backtest, write_report
from demandiq.evaluation.metrics import score
from demandiq.evaluation.quantile_backtest import load_results
from demandiq.evaluation.weekly_backtest import backtest_weekly, load_record, make_fingerprint
from demandiq.features.build import EVENTS, GROUPS
from demandiq.forecasting import lstm
from demandiq.forecasting.lstm import LstmModel, Panel, make_panel
from demandiq.forecasting.ml_pipeline import load_statistical
from demandiq.forecasting.pipeline import split_dates
from demandiq.forecasting.run import KEY
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)

MAX_EPOCHS = 10
COMMON = {
    "dropout": 0.1, "learning_rate": 2e-3, "decay": 0.8, "power": 1.5, "batch_size": 512,
    "samples": 100_000, "training_days": 730,
}
OPTIONS = (
    {**COMMON, "hidden": 48, "lookback": 56},
    {**COMMON, "hidden": 96, "lookback": 56},
    {**COMMON, "hidden": 48, "lookback": 112},
)


def backtest_lstm(settings: Settings, store: str) -> tuple[Path, str]:
    """Run or resume the LSTM backtest; return the result directory and a text summary."""
    weekly_directory, _ = backtest_weekly(settings, store)  # Reuses finished windows.
    results, _ = load_results(settings, store, weekly_directory)
    name, horizon = f"m5_{store}", settings.forecast_horizon
    sales = load_processed(settings, name)[
        ["date", *KEY, "units_sold", "price", "snap", "is_listed", *GROUPS, *EVENTS]]
    last_date = sales["date"].max()
    split = split_dates(last_date, horizon)
    # The final test period is removed here, so nothing below can use it.
    sales = sales[sales["date"] <= split.validation_end]
    windows = {window.name: window for window in make_windows(last_date, horizon)}
    base = {result["window"]: result for result in results}
    _, tuning_start = load_settings_used(settings, name)
    _, sample = load_statistical(settings, name, split)
    panel = make_panel(sales)
    actuals = sales[sales["date"] > min(window.origin for window in windows.values())].astype(
        {"store_id": str, "product_id": str})[[*KEY, "date", "units_sold"]]

    directory = weekly_directory.parent / "lstm"
    device = str(lstm.choose_device())
    code = [file_hash(Path(__file__)), file_hash(Path(lstm.__file__)), version("torch"), device]
    logger.info("Training the LSTM on the %s", device)

    trials = []
    for number, option in enumerate(limited(OPTIONS, settings.training_days), start=1):
        folder = directory / "tuning" / f"trial_{number}"
        fingerprint = make_fingerprint(
            base[tuning_start]["fingerprint"], code, option, MAX_EPOCHS)
        if not is_finished(folder, fingerprint):
            record = run_trial(
                panel, windows[tuning_start], option, actuals, base[tuning_start]["groups"])
            save(folder, fingerprint, record)
        trials.append(load_record(folder))
        logger.info("Trial %d: lowest RMSSE %.4f after %d epochs, %.0f seconds", number,
                    trials[-1]["rmsse"], trials[-1]["epochs"], trials[-1]["seconds"])
    chosen = min(trials, key=lambda trial: trial["rmsse"])

    for window_name, window in windows.items():
        folder = directory / "windows" / window_name
        fingerprint = make_fingerprint(
            base[window_name]["fingerprint"], code, chosen["settings"], chosen["epochs"])
        if is_finished(folder, fingerprint):
            logger.info("Window %s: already finished", window_name)
        else:
            model, frame, record = run_window(panel, window, chosen["settings"], chosen["epochs"])
            save(folder, fingerprint, record, model, frame)
            logger.info("Window %s: finished in %.0f seconds", window_name, record["seconds"])
        base[window_name] = add_lstm(base[window_name], folder)

    tables = summarize_backtest(list(base.values()), actuals, sample, tuning_start)
    tables["trials"] = pd.DataFrame([
        {"trial": number, "chosen": trial is chosen, "epoch": epoch, "rmsse": value,
         **trial["settings"]}
        for number, trial in enumerate(trials, start=1)
        for epoch, value in enumerate(trial["rmsse_by_epoch"], start=1)])
    note = (
        f"{LstmModel.name} is one network for all products, trained on the {device}. Its settings "
        f"(hidden size {chosen['settings']['hidden']}, {chosen['settings']['lookback']} days of "
        f"input) and {chosen['epochs']} epochs were chosen from {len(trials)} trials on the tuning "
        f"window, which took {sum(trial['seconds'] for trial in trials):.0f} seconds in total."
    )
    return directory, write_report(
        directory, store, tables, list(base.values()), tuning_start, note)


def limited(options, training_days: int | None) -> list[dict]:
    """Apply the configured limit on training history."""
    if training_days is None:
        return list(options)
    return [{**option, "training_days": min(option["training_days"], training_days)}
            for option in options]


def run_trial(
    panel: Panel, window: Window, option: dict, actuals: pd.DataFrame, groups: pd.DataFrame
) -> dict:
    """Train before the tuning window and score its forecast after every epoch."""
    started, errors = time.perf_counter(), []
    model = LstmModel(dict(option), days_ahead(window))

    def measure(epoch: int) -> None:
        frame = model.predict(panel, window.origin)
        errors.append(float(score(frame, actuals, groups)["rmsse"].iloc[0]))
        logger.info("Epoch %d: tuning RMSSE %.4f", epoch, errors[-1])

    model.fit(panel, window.origin, MAX_EPOCHS, measure)
    best = min(errors)
    return {"settings": option, "epochs": errors.index(best) + 1, "rmsse": best,
            "rmsse_by_epoch": errors, "training_end": f"{window.origin:%Y-%m-%d}",
            "tuning_start": window.name, "tuning_end": f"{window.end:%Y-%m-%d}",
            "seconds": round(time.perf_counter() - started, 2)}


def days_ahead(window: Window) -> int:
    return (window.end - window.origin).days


def run_window(
    panel: Panel, window: Window, chosen: dict, epochs: int
) -> tuple[LstmModel, pd.DataFrame, dict]:
    """Train on sales up to the origin and forecast the window."""
    started = time.perf_counter()
    model = LstmModel(dict(chosen), days_ahead(window)).fit(panel, window.origin, epochs)
    frame = model.predict(panel, window.origin)
    return model, frame, {
        "window": window.name, "training_end": f"{window.origin:%Y-%m-%d}",
        "end": f"{window.end:%Y-%m-%d}", "settings": chosen, "epochs": epochs,
        "device": str(model.device), "products": int(frame["product_id"].nunique()),
        "without_training_samples": int(
            (~model.learned["trained"][panel.listed[:, panel.position(window.origin)]]).sum()),
        "seconds": round(time.perf_counter() - started, 2),
    }


def save(folder: Path, fingerprint: str, record: dict, model: LstmModel | None = None,
         forecasts: pd.DataFrame | None = None) -> None:
    """Save a trial or window, writing the record that marks it as finished last."""
    files = {}
    if model is not None:
        with replacing(folder / "model.pt") as partial:
            model.save(partial)
        with replacing(folder / "forecasts.parquet") as partial:
            forecasts.to_parquet(partial, index=False, compression="zstd")
        files = {name: file_hash(folder / name) for name in ("model.pt", "forecasts.parquet")}
    with replacing(folder / "window.json") as partial:
        partial.write_text(json.dumps(
            {**record, "fingerprint": fingerprint, "files": files}, indent=2) + "\n",
            encoding="utf-8")


def add_lstm(result: dict, folder: Path) -> dict:
    """Add the saved LSTM forecasts to a window that has the other models."""
    record, frame = load_record(folder), pd.read_parquet(folder / "forecasts.parquet")
    entry = {"model": LstmModel.name, "series": record["products"], "seconds": record["seconds"],
             "fallbacks": 0, "reasons": {}, "clipped_days": 0}
    return {**result, "models": [*result["models"], entry],
            "forecasts": pd.concat([result["forecasts"], frame], ignore_index=True)}
