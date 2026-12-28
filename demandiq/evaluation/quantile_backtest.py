"""Quantile forecasts of the default model, evaluated in time order on the backtest windows.

The point forecasts are the saved ones; no model is trained. Each window uses forecast errors
from earlier windows only, so the first window supplies errors but cannot be evaluated.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.charts import multi_line_chart, render_page
from demandiq.config import Settings
from demandiq.errors import DatasetError, DataValidationError
from demandiq.evaluation.backtest import load_window, make_windows
from demandiq.evaluation.metrics import score_quantiles
from demandiq.evaluation.weekly_backtest import (
    add_models, backtest_weekly, forecast_weeks, recent_revenue,
)
from demandiq.forecasting.pipeline import split_dates
from demandiq.forecasting.quantiles import (
    DAILY_POOLS, INTERVALS, LEVELS, NAMES, RECENT_DAYS, TOTAL_POOLS, correct, from_errors,
    from_history,
)
from demandiq.forecasting.run import KEY, Series, make_series
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)

TOTAL_DAYS = (7, 14, 28)
ERRORS, HISTORY = "past_errors", "recent_sales"
COLORS = {ERRORS: "#257de0", HISTORY: "#f47230", "target": "#191919"}
KINDS = {"daily": "Daily sales", "total": "Total demand"}
ZERO_BINS = {"under 25% zero days": 0.25, "25-50%": 0.5, "50-75%": 0.75, "75% or more": np.inf}

# Fixed before the results were known: the lower mean pinball loss wins. Within 1%, the method
# whose interval coverage is closer to its targets wins.
CLOSE = 0.01


def backtest_quantiles(settings: Settings, store: str) -> tuple[Path, str]:
    """Create and evaluate the quantiles; return the result directory and a text summary."""
    directory, _ = backtest_weekly(settings, store)  # Reuses finished windows.
    results, sales = load_results(settings, store, directory)
    tables, corrections = run_windows(results, sales, settings.default_model)
    tables["corrections"] = corrections
    output = directory.parent / "quantiles"
    metrics = evaluate(tables)
    summary = describe(store, settings.default_model, results, tables, metrics)
    try:
        output.mkdir(parents=True, exist_ok=True)
        for kind in KINDS:
            with replacing(output / f"{kind}_quantiles.parquet") as partial:
                tables[kind].to_parquet(partial, index=False, compression="zstd")
        for name in ("error_groups", "corrections"):
            tables[name].to_csv(output / f"{name}.csv", index=False)
        for name, table in metrics.items():
            table.to_csv(output / f"{name}.csv", index=False)
        (output / "summary.txt").write_text(summary, encoding="utf-8")
        page = render_page(
            f"Quantile forecasts: {store}",
            [f"{title}: {recommend(metrics['metrics'], kind)[1]}" for kind, title in KINDS.items()],
            explain(tables, metrics), make_charts(metrics))
        (output / "report.html").write_text(page, encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot write the quantiles to {output}: {exc}") from exc
    return output, summary


def load_results(
    settings: Settings, store: str, directory: Path
) -> tuple[list[dict], pd.DataFrame]:
    """Return the saved windows with every model, and the sales before the final test period."""
    sales = load_processed(settings, f"m5_{store}")[
        ["date", *KEY, "units_sold", "price", "is_listed"]]
    last_date = sales["date"].max()
    sales = sales[sales["date"] <= split_dates(last_date, settings.forecast_horizon).validation_end]
    results = []
    for window in make_windows(last_date, settings.forecast_horizon):
        folders = [directory / "windows" / window.name / f"week_{week}"
                   for week in forecast_weeks(settings.forecast_horizon)]
        results.append(add_models(
            load_window(directory.parent / "windows" / window.name), folders,
            recent_revenue(sales, window.origin)))
    return results, sales


def run_windows(
    results: list[dict], sales: pd.DataFrame, model: str
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return daily and total quantiles of every window that has earlier windows.

    `results` are backtest windows in time order.
    """
    actuals = sales.astype({"store_id": str, "product_id": str})[[*KEY, "date", "units_sold"]]
    daily = [daily_rows(result, actuals, model) for result in results]
    total = [total_rows(rows) for rows in daily]
    output, groups, corrections = {"daily": [], "total": []}, [], []
    for number, result in enumerate(results):
        if number == 0:
            continue
        origin = pd.Timestamp(result["origin"])
        history = make_series(sales, origin)
        zero_share = pd.Series({
            item.product_id: float((item.history[-RECENT_DAYS:] == 0).mean()) for item in history})
        for kind, frames, pools in (("daily", daily, DAILY_POOLS), ("total", total, TOTAL_POOLS)):
            past = select_past(frames, number, origin)
            target = frames[number].copy()
            target["zero_share"] = target["product_id"].map(zero_share)
            quantiles, used, fixed = from_errors(target, past, pools)
            baseline, baseline_fixed = baseline_quantiles(target, history)
            for method, values, counts in (
                (ERRORS, quantiles, fixed), (HISTORY, baseline, baseline_fixed)):
                output[kind].append(pd.concat([target, values], axis=1).assign(method=method))
                corrections.append(
                    {"kind": kind, "window": result["window"], "method": method, **counts})
            groups.append(used.assign(
                kind=kind, window=result["window"], errors_until=past["last_date"].max()))
    tables = {kind: pd.concat(frames, ignore_index=True) for kind, frames in output.items()}
    tables["error_groups"] = pd.concat(groups, ignore_index=True)
    return tables, pd.DataFrame(corrections)


def select_past(frames: list[pd.DataFrame], number: int, origin: pd.Timestamp) -> pd.DataFrame:
    """The rows of earlier windows, all of whose sales were known at the forecast origin."""
    past = pd.concat(frames[:number], ignore_index=True)
    if (past["last_date"] > origin).any():
        raise DataValidationError("Forecast errors from after the forecast origin were selected")
    return past


def daily_rows(result: dict, actuals: pd.DataFrame, model: str) -> pd.DataFrame:
    """One row per product and day, with the forecast, the sales and the product's groups."""
    rows = result["forecasts"]
    rows = rows.loc[rows["model"] == model, [*KEY, "date", "forecast"]]
    rows = rows.merge(actuals, on=[*KEY, "date"], how="left", validate="1:1")
    rows = rows.merge(
        result["groups"][[*KEY, "category", "volume"]], on=KEY, how="left", validate="m:1")
    if rows.empty or rows.isna().any(axis=None):
        raise DataValidationError(f"Window {result['window']} has incomplete rows for {model}")
    day = (rows["date"] - pd.Timestamp(result["origin"])).dt.days
    return rows.assign(
        window=result["window"], day=day, days=1, week="week " + ((day + 6) // 7).astype(str),
        last_date=rows["date"])


def total_rows(daily: pd.DataFrame) -> pd.DataFrame:
    """Forecast and actual totals of each product over the first 7, 14 and 28 days."""
    totals = []
    for days in TOTAL_DAYS:
        if days > daily["day"].max():
            continue
        chosen = daily[daily["day"] <= days]
        totals.append(chosen.groupby([*KEY, "window", "category", "volume"], as_index=False).agg(
            forecast=("forecast", "sum"), units_sold=("units_sold", "sum"),
            last_date=("date", "max")).assign(days=days))
    if not totals:
        raise DataValidationError(
            f"Total demand needs a forecast horizon of at least {min(TOTAL_DAYS)} days")
    return pd.concat(totals, ignore_index=True)


def baseline_quantiles(
    target: pd.DataFrame, history: list[Series]
) -> tuple[pd.DataFrame, dict[str, int]]:
    tables = [from_history(history, days).assign(days=days) for days in target["days"].unique()]
    values = target[[*KEY, "days"]].merge(
        pd.concat(tables), on=[*KEY, "days"], how="left", validate="m:1")[NAMES]
    fixed, corrections = correct(values.to_numpy())
    return pd.DataFrame(fixed, columns=NAMES, index=target.index), corrections


def evaluate(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Score both methods overall and by group, and once more with whole-number quantiles."""
    levels = dict(zip(NAMES, LEVELS))
    scores = []
    for kind in KINDS:
        rows = tables[kind]
        rows = rows.assign(overall="all", zero_days=pd.cut(
            rows["zero_share"], [-np.inf, *ZERO_BINS.values()], right=False,
            labels=list(ZERO_BINS)))
        groupings = ["overall", "window", "volume", "category", "zero_days"]
        groupings.append("week" if kind == "daily" else "days")
        for grouping in groupings:
            for (group, method), part in rows.groupby([grouping, "method"], observed=True):
                scores.append({"kind": kind, "grouping": grouping, "group": str(group),
                               "method": method, **score_quantiles(part, levels, INTERVALS)})
        if kind == "total":  # Each number of days by group, because their totals differ in size.
            for grouping in ("window", "volume", "category"):
                for (days, group, method), part in rows.groupby(["days", grouping, "method"]):
                    scores.append({
                        "kind": kind, "grouping": f"days_{grouping}", "group": f"{days} {group}",
                        "method": method, **score_quantiles(part, levels, INTERVALS)})
        whole = rows.assign(**{name: np.floor(rows[name] + 0.5) for name in NAMES})
        for method, part in whole.groupby("method"):
            scores.append({"kind": kind, "grouping": "whole_units", "group": "all",
                           "method": method, **score_quantiles(part, levels, INTERVALS)})
    metrics = pd.DataFrame(scores)
    calibration = []
    overall = metrics[metrics["grouping"].isin(["overall", "days"])]
    for row in overall.to_dict("records"):
        for name, level in levels.items():
            calibration.append({
                "kind": row["kind"], "group": row["group"], "method": row["method"],
                "quantile": level, "below": row[f"below_{name}"],
                "at_or_below": row[f"at_or_below_{name}"], "pinball": row[f"pinball_{name}"]})
    return {"metrics": metrics, "calibration": pd.DataFrame(calibration)}


def coverage_gap(row: pd.Series) -> float:
    """Average distance between the coverage of the intervals and their targets."""
    return float(np.mean([abs(row[f"coverage_{percent}"] - percent / 100) for percent in INTERVALS]))


def recommend(metrics: pd.DataFrame, kind: str) -> tuple[str, str]:
    """Apply the fixed rule. Returns the method and the reasoning."""
    table = metrics[(metrics["kind"] == kind) & (metrics["grouping"] == "overall")]
    table = table.set_index("method").sort_values("pinball")
    best, other = table.index
    lead = table.loc[other, "pinball"] / table.loc[best, "pinball"] - 1
    gaps = {method: coverage_gap(table.loc[method]) for method in table.index}
    text = (f"{best} has the lower mean pinball loss ({table.loc[best, 'pinball']:.4f} against "
            f"{table.loc[other, 'pinball']:.4f}, {lead:.1%} apart). Average distance from target "
            f"coverage: {best} {gaps[best]:.1%}, {other} {gaps[other]:.1%}.")
    chosen = best
    if lead <= CLOSE:
        chosen = min(gaps, key=gaps.get)
        text += " The losses are within 1%, so coverage decides."
    return chosen, f"{text} Recommended: {chosen}."


def explain(tables: dict[str, pd.DataFrame], metrics: dict[str, pd.DataFrame]) -> str:
    """How whole-number and zero-heavy sales affect the coverage, with the measured figures."""
    rows = tables["daily"][tables["daily"]["method"] == ERRORS]
    zero, floor = (rows["units_sold"] == 0).mean(), (rows["q05"] == 0).mean()
    between = ((rows["q25"] > 0) & (rows["q25"] < 1)).mean()
    table = metrics["metrics"].set_index(["kind", "grouping", "method"])
    real = table.loc[("daily", "overall", ERRORS)]
    whole = table.loc[("daily", "whole_units", ERRORS)]
    return (
        f"{zero:.0%} of the evaluated product days have no sales, and {floor:.0%} of the daily "
        "0.05 quantiles are zero. Sales cannot fall below zero, so those intervals can only miss at "
        "the top. The opposite happens when the lower end is a fraction above zero, as for the "
        f"0.25 quantile in {between:.0%} of rows: the interval then misses every day without sales. "
        "These effects partly cancel out, so coverage near its target overall can hide groups that "
        "are covered too often or too rarely. Sales are also whole numbers, so coverage moves in "
        "steps and cannot match every target even for a perfect forecast. Quantiles are kept as "
        "decimals. Rounding them to whole units would change the coverage of the 50%, 80% and 90% daily "
        "intervals from "
        + ", ".join(f"{real[f'coverage_{p}']:.1%}" for p in INTERVALS) + " to "
        + ", ".join(f"{whole[f'coverage_{p}']:.1%}" for p in INTERVALS)
        + ". Totals over more days are larger and less often zero, so this matters less for them."
    )


def describe(store, model, results, tables, metrics) -> str:
    table = metrics["metrics"]
    lines = [
        f"Quantile forecasts: {store}, {model}", "",
        f"Evaluated windows: {', '.join(result['window'] for result in results[1:])}. Each uses "
        f"forecast errors from earlier windows only. {results[0]['window']} only supplies errors.",
        f"Methods: {ERRORS} adds scaled past errors to the forecast; {HISTORY} uses quantiles of "
        f"each product's last {RECENT_DAYS} days.",
        "The final test period was not used.", "", explain(tables, metrics)]
    for kind, title in KINDS.items():
        groupings = [("overall", "overall"), ("window", "by window"), ("volume", "by sales volume"),
                     ("category", "by category"), ("zero_days", "by share of recent zero days"),
                     ("whole_units", "with whole-number quantiles")]
        if kind == "daily":
            groupings.insert(2, ("week", "by forecast week"))
        else:
            groupings[1:4] = [
                ("days", "by days"), ("days_window", "by days and window"),
                ("days_volume", "by days and sales volume"), ("days_category", "by days and category")]
        for grouping, label in groupings:
            part = table[(table["kind"] == kind) & (table["grouping"] == grouping)]
            lines += ["", f"{title} {label}", format_scores(part).to_string(index=False)]
        calibration = metrics["calibration"]
        part = calibration[calibration["kind"] == kind]
        if kind == "total":
            part = part[part["group"] != "all"]
        lines += ["", f"{title}: share of sales below, and at or below, each quantile",
                  format_calibration(part).to_string(index=False)]
        lines += ["", f"{title}, recommendation: {recommend(table, kind)[1]}"]
    groups = tables["error_groups"]
    pooled = groups.groupby(["kind", "pooled_by"])["errors"].agg(["size", "min"]).reset_index()
    pooled.columns = ["kind", "errors pooled by", "groups", "smallest group"]
    totals = tables["corrections"].groupby(["kind", "method"])[
        ["rows", "rows_raised_to_zero", "rows_with_crossing"]].sum().reset_index()
    lines += ["", "Error groups used", pooled.to_string(index=False),
              "", "Corrections", totals.to_string(index=False)]
    return "\n".join(lines) + "\n"


def format_scores(table: pd.DataFrame) -> pd.DataFrame:
    shown = table[["group", "method", "rows"]].copy()
    shown["pinball"] = table["pinball"].map("{:.4f}".format)
    for percent in INTERVALS:
        shown[f"cover {percent}%"] = table[f"coverage_{percent}"].map("{:.1%}".format)
    for percent in INTERVALS:
        shown[f"width {percent}%"] = table[f"width_{percent}"].map("{:.2f}".format)
    for name in ("q95", "q99"):
        shown[f"<= {name}"] = table[f"at_or_below_{name}"].map("{:.1%}".format)
    return shown


def format_calibration(table: pd.DataFrame) -> pd.DataFrame:
    shares = table["below"].map("{:.1%}".format) + " - " + table["at_or_below"].map("{:.1%}".format)
    wide = table.assign(share=shares).pivot(
        index=["group", "method"], columns="quantile", values="share")
    return wide.reset_index().rename_axis(None, axis=1)


def make_charts(metrics: dict[str, pd.DataFrame]) -> list[tuple]:
    table, calibration = metrics["metrics"], metrics["calibration"]
    charts = []
    for kind, group, title in (
        ("daily", "all", "Daily sales"),
        *(("total", str(days), f"Total demand over {days} days") for days in TOTAL_DAYS),
    ):
        part = calibration[(calibration["kind"] == kind) & (calibration["group"] == group)]
        if part.empty:
            continue
        lines = pd.concat([
            part[["quantile", "method", "at_or_below"]],
            pd.DataFrame({"quantile": LEVELS, "method": "target", "at_or_below": LEVELS})])
        charts.append((
            f"{title}: calibration", "Share of sales at or below each quantile. The closer to the "
            "target, the better, except where zero sales make it impossible",
            multi_line_chart(lines, "quantile", "at_or_below", "method", COLORS, ".0%"),
            part[["quantile", "method", "below", "at_or_below", "pinball"]]))
    for kind, grouping, title in (
        ("daily", "window", "Daily sales: coverage of the 90% interval by window"),
        ("daily", "week", "Daily sales: coverage of the 90% interval by forecast week"),
        ("daily", "volume", "Daily sales: coverage of the 90% interval by sales volume"),
        ("daily", "category", "Daily sales: coverage of the 90% interval by category"),
        ("daily", "zero_days", "Daily sales: coverage of the 90% interval by share of zero days"),
        ("total", "days", "Total demand: coverage of the 90% interval by number of days"),
        ("total", "category", "Total demand: coverage of the 90% interval by category"),
        ("total", "window", "Total demand: coverage of the 90% interval by window"),
    ):
        part = table[(table["kind"] == kind) & (table["grouping"] == grouping)]
        target = part.drop_duplicates("group").assign(method="target", coverage_90=0.9)
        charts.append((
            title, "Below the target means that the interval is too narrow",
            multi_line_chart(pd.concat([part, target]), "group", "coverage_90", "method", COLORS, ".0%"),
            part[["group", "method", "coverage_90", "width_90", "pinball"]]))
    return charts
