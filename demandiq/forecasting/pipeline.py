"""Forecast the validation period of one store and compare the statistical models."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError, DataValidationError
from demandiq.evaluation.metrics import mase_scale, rmsse_scale, score
from demandiq.forecasting.models import FITTED_MODELS, SIMPLE_MODELS
from demandiq.forecasting.run import KEY, Series, make_series, run_models
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)

SAMPLE_SIZE = 200
SAMPLE_SEED = 42
VOLUME_GROUPS = ["low", "medium", "high"]
TITLES = {
    "all_products": "All products",
    "sample": "Product sample",
    "departments": "Department totals",
}


@dataclass(frozen=True)
class Split:
    """Validation is the horizon before the test period; the test period ends the data."""

    origin: pd.Timestamp  # Last day whose sales may be used.
    validation_end: pd.Timestamp


def split_dates(last_date: pd.Timestamp, horizon: int) -> Split:
    period = pd.Timedelta(days=horizon)
    return Split(origin=last_date - 2 * period, validation_end=last_date - period)


def forecast_store(settings: Settings, store: str) -> tuple[Path, str]:
    """Save forecasts, diagnostics and metrics; return their directory and a text summary."""
    name, horizon = f"m5_{store}", settings.forecast_horizon
    sales = load_processed(settings, name)[
        ["date", *KEY, "units_sold", "is_listed", "category", "department"]
    ]
    split = split_dates(sales["date"].max(), horizon)
    # The final test period is removed here, so nothing below can use it.
    sales = sales[sales["date"] <= split.validation_end]
    products = make_series(sales, split.origin)
    if not products:
        raise DataValidationError(f"{store} has no sales history up to {split.origin:%Y-%m-%d}")
    departments = department_totals(sales)
    totals = make_series(departments, split.origin)

    sample = choose_sample(sales, products)
    chosen = set(sample["product_id"])
    sampled = [item for item in products if item.product_id in chosen]
    logger.info("Fitting ETS and ARIMA to %d products and %d departments", len(sampled), len(totals))
    simple = run_models(products, SIMPLE_MODELS, split.origin, horizon)
    fitted = run_models([*sampled, *totals], FITTED_MODELS, split.origin, horizon, parallel=True)
    simple_totals = run_models(totals, SIMPLE_MODELS, split.origin, horizon)

    # Department totals carry the department name in product_id, to keep one format.
    names = {item.product_id for item in totals}
    outputs = {}
    for kind, position in (("forecasts", 0), ("diagnostics", 1)):
        is_total = fitted[position]["product_id"].isin(names)
        outputs[f"product_{kind}"] = pd.concat(
            [simple[position], fitted[position][~is_total]], ignore_index=True)
        outputs[f"department_{kind}"] = pd.concat(
            [simple_totals[position], fitted[position][is_total]], ignore_index=True)

    directory = settings.forecasts_dir / name
    for kind in ("product_forecasts", "department_forecasts"):
        with replacing(directory / f"{kind}.parquet") as partial:
            outputs[kind].to_parquet(partial, index=False, compression="zstd")
    metrics = evaluate(directory, sales, departments, products, totals, chosen, outputs)
    late = sales.loc[sales["is_listed"], "product_id"].nunique() - len(products)
    summary = summarize(store, split, metrics, outputs, late)
    try:
        metrics.to_csv(directory / "metrics.csv", index=False)
        sample.to_csv(directory / "sample.csv", index=False)
        for kind in ("product_diagnostics", "department_diagnostics"):
            outputs[kind].to_csv(directory / f"{kind}.csv", index=False)
        (directory / "summary.txt").write_text(summary, encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot write forecasts to {directory}: {exc}") from exc
    return directory, summary


def department_totals(sales: pd.DataFrame) -> pd.DataFrame:
    """Daily units of each department, in the same layout as product sales."""
    listed = sales[sales["is_listed"]]
    totals = listed.groupby(["store_id", "department", "date"], observed=True)["units_sold"].sum()
    totals = totals.reset_index().rename(columns={"department": "product_id"})
    return totals.assign(product_id=totals["product_id"].astype(str), is_listed=True)


def choose_sample(
    sales: pd.DataFrame, products: list[Series], size: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED
) -> pd.DataFrame:
    """Choose products in proportion to the size of each category and sales volume group.

    The choice depends only on the products, their history and the seed.
    """
    table = product_groups(sales, products)
    if len(table) <= size:
        return table

    groups = table.groupby(["category", "volume"], sort=True)
    share = groups.size() * size / len(table)
    counts = np.floor(share).astype(int)
    # Largest remainders take the places lost to rounding.
    remainder = (share - counts).sort_values(ascending=False, kind="stable")
    counts[remainder.index[: size - counts.sum()]] += 1
    random = np.random.default_rng(seed)
    chosen = [random.choice(rows.index, counts[key], replace=False) for key, rows in groups]
    return table.loc[np.sort(np.concatenate(chosen))].reset_index(drop=True)


def product_groups(sales: pd.DataFrame, products: list[Series]) -> pd.DataFrame:
    """Return the category and sales volume group of each product.

    Volume is the mean daily sales up to the forecast origin, split into thirds within each
    category.
    """
    category = sales.drop_duplicates("product_id").set_index("product_id")["category"].astype(str)
    table = pd.DataFrame({
        "store_id": [item.store_id for item in products],
        "product_id": [item.product_id for item in products],
        "mean_units": [item.history.mean() for item in products],
    }).sort_values("product_id", ignore_index=True)
    table["category"] = table["product_id"].map(category)
    rank = table.groupby("category")["mean_units"].rank(method="first", pct=True)
    table["volume"] = pd.cut(rank, [0, 1 / 3, 2 / 3, 1], labels=VOLUME_GROUPS).astype(str)
    return table


def error_scales(series: list[Series]) -> pd.DataFrame:
    """The RMSSE and MASE denominators of each series."""
    return pd.DataFrame({
        "store_id": [item.store_id for item in series],
        "product_id": [item.product_id for item in series],
        "scale": [rmsse_scale(item.history) for item in series],
        "absolute_scale": [mase_scale(item.history) for item in series],
    })


def evaluate(directory, sales, departments, products, totals, sample, outputs) -> pd.DataFrame:
    """Score the saved forecasts on all products, the sample and department totals."""
    saved = pd.read_parquet(directory / "product_forecasts.parquet")
    saved_totals = pd.read_parquet(directory / "department_forecasts.parquet")
    simple_names = [model.name for model in SIMPLE_MODELS]
    product_log, total_log = outputs["product_diagnostics"], outputs["department_diagnostics"]
    in_sample = saved["product_id"].isin(sample)
    comparisons = {
        "all_products": (saved[saved["model"].isin(simple_names)], sales, products,
                         product_log[product_log["model"].isin(simple_names)]),
        "sample": (saved[in_sample], sales, products,
                   product_log[product_log["product_id"].isin(sample)]),
        "departments": (saved_totals, departments, totals, total_log),
    }
    tables = []
    for scope, (forecasts, actuals, series, log) in comparisons.items():
        actuals = actuals[actuals["date"] >= forecasts["date"].min()]
        actuals = actuals.astype({"store_id": str, "product_id": str})
        counts = log.groupby("model").agg(
            fallbacks=("fallback", "count"), clipped_days=("clipped_days", "sum")
        ).reset_index()
        table = score(forecasts, actuals, error_scales(series)).merge(counts, on="model")
        table.insert(0, "scope", scope)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def format_metrics(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "model": table["model"],
        **{name.upper(): table[name].map("{:.3f}".format) for name in ("mae", "rmse")},
        "WAPE": table["wape"].map("{:.1%}".format),
        "MASE": table["mase"].map("{:.3f}".format),
        "RMSSE": table["rmsse"].map("{:.3f}".format),
        "bias": table["bias"].map("{:+.3f}".format),
        "bias %": table["bias_share"].map("{:+.1%}".format),
    })


def summarize(store, split, metrics, outputs, late) -> str:
    first = split.origin + pd.Timedelta(days=1)
    lines = [
        f"Statistical forecasts: {store}",
        f"Trained on sales up to {split.origin:%Y-%m-%d}; "
        f"validated on {first:%Y-%m-%d} to {split.validation_end:%Y-%m-%d}.",
        "The final test period after that was not used.",
    ]
    if late:
        lines.append(f"{late} product(s) first went on sale after the origin and are not included.")
    for scope, table in metrics.groupby("scope", sort=False):
        table = table.sort_values("wape")
        shown = format_metrics(table).assign(**{
            "fallbacks": table["fallbacks"], "clipped days": table["clipped_days"],
        })
        lines += ["", f"{TITLES[scope]}: {table['series'].iloc[0]:,} series, "
                      f"{table['rows'].iloc[0]:,} rows per model", shown.to_string(index=False)]
        excluded = int(table["rmsse_excluded"].iloc[0])
        if excluded:
            lines.append(f"RMSSE leaves out {excluded} series whose history never changes.")
    logs = pd.concat([outputs["product_diagnostics"], outputs["department_diagnostics"]])
    failed = logs.dropna(subset=["fallback"])
    lines += ["", f"Fallbacks: {len(failed)}"]
    for (model, fallback, reason), count in failed.groupby(["model", "fallback", "reason"]).size().items():
        lines.append(f"  {count} x {model} replaced by {fallback}: {reason}")
    return "\n".join(lines) + "\n"
