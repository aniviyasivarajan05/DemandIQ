"""Final evaluation on the reserved test period, with everything fixed beforehand.

The models keep the settings saved by the backtests and are trained once more on all sales before
the period. Nothing is chosen here. The settings are written to `frozen.json` before training
starts, and a later run with other settings, data or model code is refused, so that the test
period cannot be used to compare variants.

Sales of the test period are removed from the data given to the models. They are used only to
score finished forecasts.
"""

import json
import logging
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError
from demandiq.evaluation import lstm_backtest, quantile_backtest, weekly_backtest
from demandiq.evaluation.backtest import Window, file_hash, is_finished, make_windows
from demandiq.evaluation.backtest_report import BASELINE, UNTUNED
from demandiq.evaluation.lstm_backtest import add_lstm, run_window
from demandiq.evaluation.metrics import score
from demandiq.evaluation.quantile_backtest import (
    ERRORS, daily_rows, evaluate, load_results, select_past, total_rows,
)
from demandiq.evaluation.weekly_backtest import (
    BLEND, WeeklyLightGbm, add_models, forecast_weeks, load_record, make_fingerprint,
    recent_revenue, run_week,
)
from demandiq.features import build
from demandiq.features.build import EVENTS, GROUPS, build_features
from demandiq.forecasting import lstm, ml_models, models, quantiles, run
from demandiq.forecasting.lstm import LstmModel, make_panel
from demandiq.forecasting.models import MovingAverage, SeasonalNaive
from demandiq.forecasting.pipeline import error_scales, product_groups, split_dates
from demandiq.forecasting.quantiles import DAILY_POOLS, LEVELS, MIN_ERRORS, TOTAL_POOLS, from_errors
from demandiq.forecasting.run import KEY, make_series, run_models
from demandiq.storage import load_processed, processed_path, replacing

logger = logging.getLogger(__name__)

MODELS = (BLEND, WeeklyLightGbm.name, LstmModel.name, BASELINE, SeasonalNaive.name)
METRICS = ("rmsse", "weighted_rmsse", "wape", "mae", "rmse", "bias", "bias_share")
COVERAGE = ("coverage_50", "coverage_80", "coverage_90", "at_or_below_q95", "at_or_below_q99",
            "pinball")
CODE = (build, lstm, lstm_backtest, ml_models, models, quantile_backtest, quantiles, run,
        weekly_backtest)
LIBRARIES = ("numpy", "pandas", "lightgbm", "torch")


def evaluate_holdout(settings: Settings, store: str) -> tuple[Path, str]:
    """Run or resume the final evaluation; return the result directory and a text summary."""
    name = f"m5_{store}"
    if settings.default_model not in MODELS:
        raise DatasetError(
            f"The final evaluation covers {', '.join(MODELS)}, not {settings.default_model}")
    backtests = settings.backtests_dir / name
    frozen = freeze(settings, name, backtests)
    directory = backtests / "holdout"
    fingerprint = keep_frozen(directory / "frozen.json", frozen)

    sales = load_processed(settings, name)[
        ["date", *KEY, "units_sold", "price", "snap", "is_listed", *GROUPS, *EVENTS]]
    window = holdout_window(sales["date"].max(), settings.forecast_horizon)
    actuals = sales.loc[sales["date"] >= window.start, [*KEY, "date", "units_sold"]].astype(
        {"store_id": str, "product_id": str})
    result = forecast_holdout(
        hide_sales(sales, window), window, frozen, settings.training_days, directory, fingerprint)
    tables = make_quantiles(settings, store, backtests / "weekly", window, result, actuals)

    chosen = result["forecasts"]["model"].isin(MODELS)
    metrics, by_group = score_models(result["forecasts"][chosen], actuals, result["groups"])
    seconds = {entry["model"]: entry["seconds"] for entry in result["models"]}
    metrics["seconds"] = metrics["model"].map(seconds)
    intervals = evaluate(tables)["metrics"]
    comparison = compare_models(metrics, backtests)
    coverage = compare_coverage(intervals, backtests)
    summary = describe(store, window, frozen, metrics, comparison, by_group, coverage, tables)
    try:
        for kind in ("daily", "total"):
            with replacing(directory / f"{kind}_quantiles.parquet") as partial:
                tables[kind].to_parquet(partial, index=False, compression="zstd")
        with replacing(directory / "forecasts.parquet") as partial:
            result["forecasts"][chosen].to_parquet(partial, index=False, compression="zstd")
        for file, table in (
            ("metrics", metrics), ("metrics_by_group", by_group), ("comparison", comparison),
            ("interval_metrics", intervals), ("interval_comparison", coverage),
            ("error_groups", tables["error_groups"]),
        ):
            table.to_csv(directory / f"{file}.csv", index=False)
        (directory / "summary.txt").write_text(summary, encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot write the final evaluation to {directory}: {exc}") from exc
    return directory, summary


def holdout_window(last_date: pd.Timestamp, horizon: int) -> Window:
    """The last horizon of the data, forecast from the day before it."""
    origin = split_dates(last_date, horizon).validation_end
    return Window(origin, origin + pd.Timedelta(days=1), last_date)


def hide_sales(sales: pd.DataFrame, window: Window) -> pd.DataFrame:
    """Remove the units sold in the test period. Its prices and events count as known."""
    return sales.assign(units_sold=sales["units_sold"].where(sales["date"] <= window.origin))


def freeze(settings: Settings, name: str, backtests: Path) -> dict:
    """Collect the settings chosen in the backtests, checking that the results are complete."""
    advice = "Run `python -m demandiq backtest-lstm` first"
    weeks = forecast_weeks(settings.forecast_horizon)
    folders = {week: backtests / "weekly" / "rounds" / f"week_{week}" for week in weeks}
    trained = sorted((backtests / "lstm" / "windows").glob("*"))
    try:
        for folder in (*folders.values(), *trained):
            if not is_finished(folder, load_record(folder)["fingerprint"]):
                raise DatasetError(f"{folder} is damaged. {advice}")
        weekly = {str(week): load_record(folder)["settings"] for week, folder in folders.items()}
        network = load_record(trained[-1])
    except (OSError, IndexError) as exc:
        raise DatasetError(f"Backtest results not found in {backtests}. {advice}") from exc
    return {
        "horizon": settings.forecast_horizon, "training_days": settings.training_days,
        "default_model": settings.default_model, "models": list(MODELS),
        WeeklyLightGbm.name: weekly,
        LstmModel.name: {"settings": network["settings"], "epochs": network["epochs"]},
        "intervals": {"method": ERRORS, "levels": list(LEVELS), "min_errors": MIN_ERRORS,
                      "daily_groups": list(DAILY_POOLS), "total_groups": list(TOTAL_POOLS)},
        "data": file_hash(processed_path(settings, name)),
        "code": {module.__name__: file_hash(Path(module.__file__)) for module in CODE},
        "versions": {library: version(library) for library in LIBRARIES},
    }


def keep_frozen(path: Path, frozen: dict) -> str:
    """Save the frozen settings, or check that they equal the saved ones. Return a fingerprint."""
    frozen = json.loads(json.dumps(frozen))
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = [key for key in {**frozen, **saved} if frozen.get(key) != saved.get(key)]
        if changed:
            raise DatasetError(
                f"The final evaluation was already started with other values of "
                f"{', '.join(changed)}, and the test period must not be used to compare variants. "
                f"The frozen values are in {path}")
    else:
        with replacing(path) as partial:
            partial.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return make_fingerprint(frozen)


def forecast_holdout(
    sales: pd.DataFrame, window: Window, frozen: dict, training_days: int | None,
    directory: Path, fingerprint: str,
) -> dict:
    """Train every model on sales up to the origin and forecast the window.

    `sales` must not contain the units sold in the window.
    """
    result = forecast_default(sales, window, frozen, training_days, directory, fingerprint)
    folder = directory / "lstm"
    if not is_finished(folder, fingerprint):
        chosen = frozen[LstmModel.name]
        model, frame, record = run_window(
            make_panel(sales), window, chosen["settings"], chosen["epochs"])
        lstm_backtest.save(folder, fingerprint, record, model, frame)
        logger.info("LSTM: %.0f seconds", record["seconds"])
    return add_lstm(result, folder)


def forecast_default(
    sales: pd.DataFrame, window: Window, frozen: dict, training_days: int | None,
    directory: Path, fingerprint: str,
) -> dict:
    """Forecast the window with the weekly LightGBM models, the simple models and the blend."""
    if sales.loc[sales["date"] > window.origin, "units_sold"].notna().any():
        raise ValueError("Sales of the test period must be removed before forecasting")
    products = make_series(sales, window.origin)
    known = sales[sales["date"] <= window.origin]
    result = {
        "window": window.name, "origin": f"{window.origin:%Y-%m-%d}", "models": [],
        "forecasts": [], "groups": product_groups(known, products).merge(error_scales(products), on=KEY)}
    for model in (SeasonalNaive(), MovingAverage()):
        started = time.perf_counter()
        frame, log = run_models(products, [model], window.origin, frozen["horizon"])
        result["forecasts"].append(frame)
        result["models"].append({
            "model": model.name, "fallbacks": int(log["fallback"].notna().sum()),
            "seconds": round(time.perf_counter() - started, 2)})
    result["forecasts"] = pd.concat(result["forecasts"], ignore_index=True)

    folders = []
    for week, chosen in frozen[WeeklyLightGbm.name].items():
        folder = directory / "weekly" / f"week_{week}"
        if not is_finished(folder, fingerprint):
            frame, record = run_week(
                build_features(sales, 7 * int(week)), window, int(week),
                result["groups"]["product_id"], chosen, training_days)
            weekly_backtest.save(folder, fingerprint, record, frame)
            logger.info("Weekly LightGBM, week %s: %.0f seconds", week, record["seconds"])
        folders.append(folder)
    return add_models(result, folders, recent_revenue(known, window.origin))


def make_quantiles(
    settings: Settings, store: str, weekly: Path, window: Window, result: dict,
    actuals: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Quantiles of the default model from its errors in the five backtest windows."""
    results, sales = load_results(settings, store, weekly)
    past_sales = sales.astype({"store_id": str, "product_id": str})[[*KEY, "date", "units_sold"]]
    past_daily = [daily_rows(item, past_sales, settings.default_model) for item in results]
    daily = daily_rows(result, actuals, settings.default_model)
    zero_share = pd.Series({
        item.product_id: float((item.history[-quantiles.RECENT_DAYS:] == 0).mean())
        for item in make_series(sales, window.origin)})
    tables, groups = {}, []
    for kind, past, target, pools in (
        ("daily", past_daily, daily, DAILY_POOLS),
        ("total", [total_rows(rows) for rows in past_daily], total_rows(daily), TOTAL_POOLS),
    ):
        errors = select_past(past, len(past), window.origin)
        values, used, _ = from_errors(target.drop(columns="units_sold"), errors, pools)
        tables[kind] = pd.concat([target, values], axis=1).assign(
            method=ERRORS, zero_share=target["product_id"].map(zero_share))
        groups.append(used.assign(kind=kind, error_windows=errors["window"].nunique(),
                                  errors_until=errors["last_date"].max()))
    return {**tables, "error_groups": pd.concat(groups, ignore_index=True)}


def score_models(
    forecasts: pd.DataFrame, actuals: pd.DataFrame, groups: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = score(forecasts, actuals, groups).sort_values("rmsse", ignore_index=True)
    week = "week " + ((forecasts["date"] - forecasts["date"].min()).dt.days // 7 + 1).astype(str)
    parts = [("week", name, forecasts[week == name]) for name in sorted(week.unique())]
    for grouping in ("category", "volume"):
        parts += [(grouping, value, forecasts[forecasts["product_id"].isin(members["product_id"])])
                  for value, members in groups.groupby(grouping)]
    return metrics, pd.concat([
        score(rows, actuals, groups).assign(grouping=grouping, group=value)
        for grouping, value, rows in parts], ignore_index=True)


def compare_models(metrics: pd.DataFrame, backtests: Path) -> pd.DataFrame:
    """Set each result next to the backtest: the mean without the tuning window, and the range."""
    summary = pd.read_csv(backtests / "lstm" / "summary.csv")
    summary = summary[(summary["scope"] == "all_products") & (summary["windows"] == UNTUNED)]
    summary = summary.set_index("model")
    windows = pd.read_csv(backtests / "lstm" / "metrics_by_window.csv")
    windows = windows[windows["scope"] == "all_products"].groupby("model")
    return pd.DataFrame([
        {"metric": metric, "model": row["model"], "holdout": row[metric],
         "backtest_mean": summary.loc[row["model"], f"{metric}_mean"],
         "backtest_lowest": windows[metric].min()[row["model"]],
         "backtest_highest": windows[metric].max()[row["model"]]}
        for metric in METRICS for row in metrics.to_dict("records")])


def compare_coverage(intervals: pd.DataFrame, backtests: Path) -> pd.DataFrame:
    """Set the coverage of each group next to its mean over the evaluated backtest windows."""
    keys = ["kind", "grouping", "group"]
    past = pd.read_csv(backtests / "quantiles" / "metrics.csv")
    past = past[past["method"] == ERRORS]
    groupings = ("overall", "days", "volume", "category", "zero_days", "days_volume",
                 "days_category")
    table = intervals[intervals["grouping"].isin(groupings)]
    return table[[*keys, "rows", *COVERAGE]].merge(
        past[[*keys, *COVERAGE]], on=keys, how="left", suffixes=("", "_backtest"))


def describe(store, window, frozen, metrics, comparison, by_group, coverage, tables) -> str:
    errors = tables["error_groups"]
    network = frozen[LstmModel.name]
    lines = [
        f"Final evaluation on the reserved test period: {store}", "",
        f"Forecast period: {window.start:%Y-%m-%d} to {window.end:%Y-%m-%d}. Models were trained on "
        f"sales up to {window.origin:%Y-%m-%d}.",
        f"Settings come from the backtests: LightGBM rounds "
        f"{', '.join(str(item['rounds']) for item in frozen[WeeklyLightGbm.name].values())}, "
        f"LSTM hidden size {network['settings']['hidden']} and {network['epochs']} epochs.",
        f"Default model: {frozen['default_model']}. Its intervals use errors from "
        f"{errors['error_windows'].max()} backtest windows, up to {errors['errors_until'].max():%Y-%m-%d}.",
        "", f"{int(metrics['series'].iloc[0]):,} products, {int(metrics['rows'].iloc[0]):,} rows per "
        "model", format_table(metrics[["model", *METRICS, "seconds"]]).to_string(index=False)]
    for metric in METRICS:
        part = comparison[comparison["metric"] == metric].drop(columns="metric")
        lines += ["", f"{metric} against the backtest (mean without the tuning window, range of all)",
                  format_table(part).to_string(index=False)]
    for metric in ("rmsse", "wape"):
        lines += ["", f"{metric} by group", by_group.pivot(
            index="model", columns="group", values=metric).round(3).rename_axis(None).to_string()]
    lines += ["", "Interval coverage of the default model, with the backtest in the second columns"]
    shown = coverage[["kind", "grouping", "group"]].copy()
    for name in COVERAGE:
        shown[name] = [
            f"{new:.4f} / {old:.4f}" if name == "pinball" else f"{new:.1%} / {old:.1%}"
            for new, old in zip(coverage[name], coverage[f"{name}_backtest"])]
    return "\n".join([*lines, shown.to_string(index=False)]) + "\n"


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(**{
        name: table[name].map("{:.4f}".format) for name in table.select_dtypes(np.number)})
