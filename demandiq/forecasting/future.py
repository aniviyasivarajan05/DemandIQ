"""Forecast the days after the data with the default model and its frozen settings.

Nothing is chosen here. The settings are the ones that the final evaluation froze, and the model is
trained once more on all sales. Quantiles come from the errors of all earlier forecast periods:
the five backtest windows and the final test period, whose sales are now known.
"""

import json
import logging
import time
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError, ReconciliationError
from demandiq.evaluation.backtest import Window, file_hash, is_finished
from demandiq.evaluation.holdout import forecast_default, freeze, keep_frozen
from demandiq.evaluation.quantile_backtest import daily_rows, load_results, select_past
from demandiq.evaluation.weekly_backtest import make_fingerprint
from demandiq.features.build import EVENTS, GROUPS
from demandiq.forecasting.quantiles import DAILY_POOLS, TOTAL_POOLS, from_errors
from demandiq.forecasting.run import KEY
from demandiq.ingestion.m5 import CALENDAR_FILE, PRICES_FILE, M5Adapter
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)

TABLES = ("daily_quantiles", "total_quantiles", "past_totals")
TOTAL_COLUMNS = [*KEY, "window", "category", "volume", "days", "forecast", "units_sold", "last_date"]


def forecast_future(settings: Settings, store: str) -> dict:
    """Return the saved forecast, making it first if data, settings or code have changed.

    The result has a `record` with dates and counts and three tables: `daily_quantiles`,
    `total_quantiles` for the first 1, 2, 3 ... days together, and `past_totals`, the forecast and
    actual totals of the earlier periods.
    """
    name = f"m5_{store}"
    backtests = settings.backtests_dir / name
    frozen_path = backtests / "holdout" / "frozen.json"
    evaluated = backtests / "holdout" / "daily_quantiles.parquet"
    if not frozen_path.is_file() or not evaluated.is_file():
        raise DatasetError(
            f"The final evaluation was not found in {backtests / 'holdout'}. "
            "Run `python -m demandiq evaluate-holdout` first")
    frozen = freeze(settings, name, backtests)
    keep_frozen(frozen_path, frozen)
    raw = [settings.m5_dir / file for file in (CALENDAR_FILE, PRICES_FILE)]
    for path in raw:
        if not path.is_file():
            raise DatasetError(f"M5 file not found: {path}")
    fingerprint = make_fingerprint(
        frozen, [file_hash(path) for path in (*raw, evaluated, Path(__file__))])
    directory = settings.forecasts_dir / name / "future"
    if is_finished(directory, fingerprint):
        logger.info("Forecast after the data: already finished")
    else:
        started = time.perf_counter()
        make_forecast(settings, store, frozen, evaluated, directory, fingerprint)
        logger.info("Forecast after the data: finished in %.0f seconds", time.perf_counter() - started)
    return {
        "record": json.loads((directory / "window.json").read_text(encoding="utf-8")),
        **{table: pd.read_parquet(directory / f"{table}.parquet") for table in TABLES}}


def make_forecast(
    settings: Settings, store: str, frozen: dict, evaluated: Path, directory: Path, fingerprint: str
) -> None:
    sales = load_processed(settings, f"m5_{store}")
    extended, filled = extend_sales(
        sales, M5Adapter(settings.m5_dir, store).read_future(sales, settings.forecast_horizon))
    origin = sales["date"].max()
    del sales
    window = Window(origin, origin + pd.Timedelta(days=1), extended["date"].max())
    result = forecast_default(
        extended, window, frozen, settings.training_days, directory, fingerprint)
    del extended

    model = settings.default_model
    results, known = load_results(settings, store, evaluated.parent.parent / "weekly")
    known = known.astype({"store_id": str, "product_id": str})[[*KEY, "date", "units_sold"]]
    past = [daily_rows(item, known, model) for item in results]
    past.append(pd.read_parquet(evaluated, columns=list(past[0].columns)))
    # daily_rows refuses missing sales, and those of the future are not known.
    target = result["forecasts"][result["forecasts"]["model"] == model]
    target = daily_rows(result, target[[*KEY, "date"]].assign(units_sold=0.0), model)
    past_totals = select_past([running_totals(rows) for rows in past], len(past), origin)
    tables = {"past_totals": past_totals}
    for kind, rows, errors, pools in (
        ("daily", target, select_past(past, len(past), origin), DAILY_POOLS),
        ("total", running_totals(target), past_totals, TOTAL_POOLS),
    ):
        rows = rows.drop(columns="units_sold").reset_index(drop=True)
        values, _, _ = from_errors(rows, errors, pools)
        tables[f"{kind}_quantiles"] = pd.concat([rows, values], axis=1)

    for table, rows in tables.items():
        with replacing(directory / f"{table}.parquet") as partial:
            rows.to_parquet(partial, index=False, compression="zstd")
    record = {
        "model": model, "origin": f"{window.origin:%Y-%m-%d}", "start": f"{window.start:%Y-%m-%d}",
        "end": f"{window.end:%Y-%m-%d}", "horizon": settings.forecast_horizon,
        "products": int(target["product_id"].nunique()), "prices_carried_forward": filled,
        "error_windows": [rows["window"].iloc[0] for rows in past], "fingerprint": fingerprint,
        "files": {f"{table}.parquet": file_hash(directory / f"{table}.parquet") for table in TABLES}}
    # Written last: a forecast without this file is unfinished.
    with replacing(directory / "window.json") as partial:
        partial.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def extend_sales(sales: pd.DataFrame, future: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Append the future days; return the rows and how many products lacked a future price.

    A missing future price is replaced by the product's latest price.
    """
    columns = ["date", *KEY, "units_sold", "price", "snap", "is_listed", *GROUPS, *EVENTS]
    sales, future = sales[columns], future[columns].copy()
    missing = future["price"].isna()
    latest = future["price"].groupby(future["product_id"]).ffill()
    last = sales[sales["date"] == sales["date"].max()].set_index("product_id")["price"]
    future["price"] = latest.fillna(future["product_id"].map(last))
    for name in sales.select_dtypes("category"):
        # One set of categories keeps the coding of the features the same as in the backtests.
        known = sales[name].cat.categories
        added = pd.Index(future[name].dropna().astype(str).unique()).difference(known)
        kind = pd.CategoricalDtype([*known, *added])
        sales = sales.assign(**{name: sales[name].astype(kind)})
        future[name] = future[name].astype(kind)
    future = future.astype({name: sales[name].dtype for name in columns})
    extended = pd.concat([sales, future], ignore_index=True)
    if len(extended) != len(sales) + len(future) or extended.duplicated(["product_id", "date"]).any():
        raise ReconciliationError("The future days overlap the sales history")
    return extended, int(future.loc[missing, "product_id"].nunique())


def running_totals(daily: pd.DataFrame) -> pd.DataFrame:
    """Turn daily rows into totals over the first 1, 2, 3 ... days of the period."""
    rows = daily.sort_values([*KEY, "window", "day"], ignore_index=True)
    totals = rows.groupby([*KEY, "window"], sort=False)[["forecast", "units_sold"]].cumsum()
    return rows.assign(
        forecast=totals["forecast"], units_sold=totals["units_sold"], days=rows["day"]
    )[TOTAL_COLUMNS]
