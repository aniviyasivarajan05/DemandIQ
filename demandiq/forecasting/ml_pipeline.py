"""Tune, train and compare the machine learning models of one store.

Settings are chosen on the horizon before the forecast origin. The chosen models are then
trained again on everything up to the origin and forecast the validation period once.
"""

import json
import logging
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError, DataValidationError
from demandiq.evaluation.metrics import score
from demandiq.features.build import IDENTIFIERS, TARGET, feature_columns
from demandiq.forecasting.ml_models import CANDIDATES, SEED, GlobalModel
from demandiq.forecasting.models import SIMPLE_MODELS
from demandiq.forecasting.pipeline import (
    Split, error_scales, format_metrics, product_groups, split_dates,
)
from demandiq.forecasting.run import FORECAST_COLUMNS, KEY, make_series
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)

TOP_FEATURES = 15
SCOPES = {"all_products": "All products", "sample": "Product sample"}


@dataclass(frozen=True)
class Periods:
    """Row dates of each step. Training always ends the day before the period it is judged on."""

    train_start: pd.Timestamp
    tuning_start: pd.Timestamp
    split: Split


def make_periods(
    first_date: pd.Timestamp, last_date: pd.Timestamp, horizon: int, training_days: int | None
) -> Periods:
    split = split_dates(last_date, horizon)
    tuning_start = split.origin - pd.Timedelta(days=horizon - 1)
    start = first_date
    if training_days is not None:
        start = max(first_date, split.origin - pd.Timedelta(days=training_days - 1))
    if start >= tuning_start:
        raise DataValidationError(
            f"No training rows before the tuning period, which starts on {tuning_start:%Y-%m-%d}. "
            "Use more history or a higher DEMANDIQ_TRAINING_DAYS"
        )
    return Periods(start, tuning_start, split)


def train_store(settings: Settings, store: str, candidates=CANDIDATES) -> tuple[Path, str]:
    """Save models, forecasts, trials and metrics; return their directory and a summary."""
    name, horizon = f"m5_{store}", settings.forecast_horizon
    sales = load_processed(settings, name)[
        ["date", *KEY, "units_sold", "is_listed", "category"]]
    last_date = sales["date"].max()
    split = split_dates(last_date, horizon)
    # The final test period is removed here, so nothing below can use it.
    sales = sales[sales["date"] <= split.validation_end]
    features = load_features(settings, name, last_date, split.validation_end)
    periods = make_periods(features["date"].min(), last_date, horizon, settings.training_days)
    statistical, sample = load_statistical(settings, name, split)

    products = make_series(sales, split.origin)
    groups = product_groups(sales, products)
    scales = error_scales(products)
    tuning_scales = error_scales(
        make_series(sales, periods.tuning_start - pd.Timedelta(days=1)))
    past_peak = pd.Series(
        {item.product_id: item.history.max() for item in products}, name="past_peak")
    actuals = sales[sales["date"] > split.origin].astype({"store_id": str, "product_id": str})
    del sales

    history = features[
        (features["date"] >= periods.train_start) & (features["date"] <= split.origin)]
    early = history[history["date"] < periods.tuning_start]
    tuning = history[history["date"] >= periods.tuning_start]
    target_rows = features[features["date"] > split.origin]
    # Products first sold during the validation period have no history to compare against.
    target_rows = target_rows[target_rows["product_id"].isin(scales["product_id"])]
    del features

    directory = settings.models_dir / name
    trials, forecasts, details, importance = [], [], [], []
    for kind, options in candidates:
        chosen, records = tune(kind, options, early, tuning, tuning_scales, horizon)
        trials += records
        started = time.perf_counter()
        model = kind(chosen, horizon).fit(history)
        seconds = time.perf_counter() - started
        frame, clipped = forecast_rows(model, target_rows, split.origin)
        logger.info("%s trained on %d rows in %.1f seconds", kind.name, model.rows_used, seconds)
        with replacing(directory / f"{kind.name}.joblib") as partial:
            model.save(partial)
        forecasts.append(frame)
        details.append({"model": kind.name, "settings": chosen, "rows_available": len(history),
                        "rows_used": model.rows_used, "training_seconds": round(seconds, 1),
                        "clipped_days": clipped})
        top = model.importance()
        importance.append(pd.DataFrame(
            {"model": kind.name, "rank": range(1, len(top) + 1), "feature": top.index,
             "share": top.to_numpy()}))

    with replacing(directory / "forecasts.parquet") as partial:
        pd.concat(forecasts, ignore_index=True).to_parquet(
            partial, index=False, compression="zstd")
    saved = pd.read_parquet(directory / "forecasts.parquet")
    metrics, by_group = compare(saved, statistical, sample, groups, actuals, scales)
    run = {
        "store": store, "seed": SEED, "horizon": horizon,
        "tuning_training": _period(early), "tuning": _period(tuning),
        "final_training": _period(history), "validation": _period(target_rows),
        "versions": {name: version(name) for name in ("scikit-learn", "xgboost", "lightgbm")},
        "models": details, "plausibility": plausibility(saved, actuals, past_peak),
    }
    tables = {"trials": pd.DataFrame(trials), "metrics": metrics, "metrics_by_group": by_group,
              "feature_importance": pd.concat(importance, ignore_index=True)}
    summary = summarize(run, tables)
    try:
        for table_name, table in tables.items():
            table.to_csv(directory / f"{table_name}.csv", index=False)
        (directory / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        (directory / "summary.txt").write_text(summary, encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot write results to {directory}: {exc}") from exc
    return directory, summary


def load_features(
    settings: Settings, name: str, last_date: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Read feature rows up to `end`, checking that they fit the data and the horizon."""
    path = settings.features_dir / f"{name}.parquet"
    advice = "Run `python -m demandiq build-features` first"
    if not path.is_file():
        raise DatasetError(f"Features not found: {path}. {advice}")
    dates = pd.read_parquet(path, columns=["date"])
    if dates.attrs.get("horizon") != settings.forecast_horizon or dates["date"].max() != last_date:
        raise DatasetError(
            f"{path} was built for another forecast horizon or older data. {advice}")
    columns = [*IDENTIFIERS, TARGET, *feature_columns(settings.forecast_horizon)]
    return pd.read_parquet(path, columns=columns, filters=[("date", "<=", end)])


def load_statistical(
    settings: Settings, name: str, split: Split
) -> tuple[pd.DataFrame, set[str]]:
    """Return the saved statistical product forecasts and the sampled product names."""
    directory = settings.forecasts_dir / name
    advice = "Run `python -m demandiq forecast` first"
    try:
        forecasts = pd.read_parquet(directory / "product_forecasts.parquet")
        sample = pd.read_csv(directory / "sample.csv", dtype={"product_id": str})
    except FileNotFoundError as exc:
        raise DatasetError(f"Statistical forecasts not found in {directory}. {advice}") from exc
    if (forecasts["forecast_origin"] != split.origin).any():
        raise DatasetError(f"The forecasts in {directory} have another origin. {advice}")
    return forecasts, set(sample["product_id"])


def tune(
    kind: type[GlobalModel], options, early: pd.DataFrame, tuning: pd.DataFrame,
    scales: pd.DataFrame, horizon: int,
) -> tuple[dict, list[dict]]:
    """Try each setting; return the one with the lowest tuning RMSSE and a record of all."""
    actuals = tuning[[*IDENTIFIERS, TARGET]].astype({"store_id": str, "product_id": str})
    known = tuning["product_id"].isin(scales["product_id"])
    records, fitted_settings = [], []
    for number, option in enumerate(options, start=1):
        started = time.perf_counter()
        model = kind(option, horizon).fit(early, stop_on=tuning)
        frame, _ = forecast_rows(model, tuning[known], tuning["date"].min() - pd.Timedelta(days=1))
        seconds = time.perf_counter() - started
        result = score(frame, actuals, scales).iloc[0]
        fitted_settings.append(model.settings)
        records.append({
            "model": kind.name, "trial": number, "settings": json.dumps(model.settings),
            "rows_used": model.rows_used, "seconds": round(seconds, 1), "chosen": False,
            **{name: result[name] for name in ("mae", "rmse", "wape", "rmsse", "bias")},
        })
        logger.info("%s trial %d: RMSSE %.4f, WAPE %.4f in %.1f seconds",
                    kind.name, number, result["rmsse"], result["wape"], seconds)
    best = min(range(len(records)), key=lambda position: records[position]["rmsse"])
    records[best]["chosen"] = True
    return fitted_settings[best], records


def forecast_rows(
    model: GlobalModel, rows: pd.DataFrame, origin: pd.Timestamp
) -> tuple[pd.DataFrame, int]:
    """Return non-negative forecasts in the common format and how many were clipped."""
    values = model.predict(rows)
    if not np.isfinite(values).all():
        raise DataValidationError(f"{model.name} returned forecasts that are not finite numbers")
    frame = rows[IDENTIFIERS].astype({"store_id": str, "product_id": str}).assign(
        model=model.name, forecast=np.maximum(values, 0), forecast_origin=origin)
    return frame[FORECAST_COLUMNS].reset_index(drop=True), int((values < 0).sum())


def compare(forecasts, statistical, sample, groups, actuals, scales):
    """Score all models on the same rows: overall, on the sample and by product group."""
    simple = statistical[statistical["model"].isin([model.name for model in SIMPLE_MODELS])]
    everything = pd.concat([simple, forecasts], ignore_index=True)
    in_sample = pd.concat([statistical, forecasts], ignore_index=True)
    in_sample = in_sample[in_sample["product_id"].isin(sample)]
    metrics = pd.concat([
        score(rows, actuals, scales).assign(scope=scope)
        for scope, rows in (("all_products", everything), ("sample", in_sample))
    ], ignore_index=True)

    by_group = []
    for grouping in ("category", "volume"):
        for value, members in groups.groupby(grouping):
            rows = everything[everything["product_id"].isin(members["product_id"])]
            by_group.append(
                score(rows, actuals, scales).assign(grouping=grouping, group=value))
    return metrics, pd.concat(by_group, ignore_index=True)


def plausibility(forecasts: pd.DataFrame, actuals: pd.DataFrame, past_peak: pd.Series) -> list[dict]:
    """Figures that would reveal implausible forecasts."""
    rows = forecasts.merge(actuals, on=[*KEY, "date"]).join(past_peak, on="product_id")
    return [
        {
            "model": model, "total_forecast": round(float(group["forecast"].sum())),
            "total_actual": round(float(group["units_sold"].sum())),
            "largest_forecast": round(float(group["forecast"].max()), 1),
            "largest_actual": float(group["units_sold"].max()),
            "above_past_peak": int((group["forecast"] > group["past_peak"]).sum()),
            "correlation": round(float(group["forecast"].corr(group["units_sold"])), 3),
        }
        for model, group in rows.groupby("model", sort=False)
    ]


def _period(rows: pd.DataFrame) -> dict:
    return {"start": f"{rows['date'].min():%Y-%m-%d}", "end": f"{rows['date'].max():%Y-%m-%d}",
            "rows": len(rows)}


def summarize(run: dict, tables: dict[str, pd.DataFrame]) -> str:
    lines = [f"Machine learning forecasts: {run['store']}"]
    for title, key in (("Tuning, training rows", "tuning_training"), ("Tuning, scored rows", "tuning"),
                       ("Final training rows", "final_training"), ("Validation rows", "validation")):
        period = run[key]
        lines.append(f"{title}: {period['start']} to {period['end']}, {period['rows']:,}")
    lines += ["The final test period after that was not used.", "", "Chosen settings:"]
    for item in run["models"]:
        options = ", ".join(f"{key}={value}" for key, value in item["settings"].items())
        lines.append(f"  {item['model']}: {options}")
        lines.append(f"    trained on {item['rows_used']:,} rows in {item['training_seconds']} seconds; "
                     f"{item['clipped_days']} forecasts clipped to zero")

    learned = [item["model"] for item in run["models"]]
    for scope, table in tables["metrics"].groupby("scope", sort=False):
        table = table.sort_values("rmsse")
        lines += ["", f"{SCOPES[scope]}: {table['series'].iloc[0]:,} products, "
                      f"{table['rows'].iloc[0]:,} rows per model",
                  format_metrics(table).to_string(index=False)]
        baselines = table[~table["model"].isin(learned)]
        for metric in ("rmsse", "wape"):
            best = baselines.loc[baselines[metric].idxmin()]
            beaten = table[table["model"].isin(learned) & (table[metric] >= best[metric])]["model"]
            verdict = ("beaten by every machine learning model" if beaten.empty
                       else f"not beaten by {', '.join(beaten)}")
            lines.append(f"Best statistical model on {metric.upper()}: {best['model']}, {verdict}.")

    for metric, pattern in (("rmsse", "{:.3f}"), ("wape", "{:.1%}")):
        pivot = tables["metrics_by_group"].pivot(
            index="model", columns=["grouping", "group"], values=metric)
        pivot.columns = [f"{group}" for _, group in pivot.columns]
        lines += ["", f"{metric.upper()} by category and sales volume, all products",
                  pivot.map(pattern.format).rename_axis(None).to_string()]

    lines += ["", f"Top {TOP_FEATURES} features by share of training improvement"]
    top = tables["feature_importance"]
    top = top[top["rank"] <= TOP_FEATURES]
    shown = top.assign(text=top["feature"] + " " + top["share"].map("{:.1%}".format))
    lines.append(shown.pivot(index="rank", columns="model", values="text")
                 .rename_axis(None).rename_axis(None, axis=1).fillna("").to_string())
    lines += ["", "Plausibility", pd.DataFrame(run["plausibility"]).to_string(index=False)]
    return "\n".join(lines) + "\n"
