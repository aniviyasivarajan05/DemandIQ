"""Compare models across backtest windows and recommend one."""

from pathlib import Path

import pandas as pd

from demandiq.charts import bar_chart, multi_line_chart, render_page
from demandiq.errors import DatasetError
from demandiq.evaluation.metrics import score

# Weighted RMSSE is reported only where revenue is known.
METRICS = ["mae", "rmse", "wape", "mase", "rmsse", "weighted_rmsse", "bias", "bias_share"]
SCOPES = {"all_products": "All products", "sample": "Product sample"}
BASELINE = "moving_average_28"
LABELS = {"weighted_rmsse": "REVENUE RMSSE", "bias_share": "BIAS %"}
ALL_WINDOWS, UNTUNED = "all windows", "without tuning window"

# The recommendation rule, fixed before the results were known.
CLOSE = 0.01  # Models within 1% of the lowest mean RMSSE count as equally accurate.
MAX_BIAS = 0.05  # Average over- or under-forecast allowed, as a share of units sold.

# Models drawn as lines. The naive models are left out because they are far worse.
COLORS = {
    "moving_average_28": "#257de0", "lightgbm": "#f47230", "xgboost": "#00b894",
    "random_forest": "#f2a600", "arima": "#ee7fac", "ets": "#008a17",
    "lightgbm_weekly": "#6a4ce2", "blend_50_50": "#ec4647",
    "lstm": "#7a7a7a",
}


def summarize_backtest(
    results: list[dict], actuals: pd.DataFrame, sample: set[str], tuning_start: str
) -> dict[str, pd.DataFrame]:
    """Score every window and average over windows.

    `scope` is all products, covered by the models that ran on all of them, or the product
    sample, covered by every model. Each comparison uses identical products and dates.
    """
    by_window, by_group = [], []
    for result in results:
        forecasts, groups = result["forecasts"], result["groups"]
        log = pd.DataFrame(result["models"])[["model", "seconds", "fallbacks", "clipped_days"]]
        coverage = forecasts.groupby("model")["product_id"].nunique()
        complete = coverage.index[coverage == len(groups)]
        first = forecasts["date"].min()
        week = "week " + ((forecasts["date"] - first).dt.days // 7 + 1).astype(str)
        scopes = {
            "all_products": forecasts["model"].isin(complete),
            "sample": forecasts["product_id"].isin(sample),
        }
        for scope, chosen in scopes.items():
            rows = forecasts[chosen]
            labels = {"scope": scope, "window": result["window"]}
            by_window.append(score(rows, actuals, groups).assign(**labels).merge(log, on="model"))
            slices = [("week", name, rows[week[chosen] == name]) for name in sorted(week.unique())]
            for grouping in ("category", "volume"):
                for value, members in groups.groupby(grouping):
                    slices.append(
                        (grouping, value, rows[rows["product_id"].isin(members["product_id"])]))
            by_group += [
                score(part, actuals, groups).assign(**labels, grouping=grouping, group=value)
                for grouping, value, part in slices if len(part)
            ]
    windows = pd.concat(by_window, ignore_index=True)
    grouped = pd.concat(by_group, ignore_index=True)
    return {
        "metrics_by_window": windows,
        "summary": pd.concat([
            average(windows).assign(windows=ALL_WINDOWS),
            average(windows[windows["window"] != tuning_start]).assign(windows=UNTUNED),
        ], ignore_index=True),
        "metrics_by_group": grouped.groupby(
            ["scope", "grouping", "group", "model"], sort=False)[known_metrics(grouped)].mean().reset_index(),
    }


def known_metrics(table: pd.DataFrame) -> list[str]:
    return [metric for metric in METRICS if metric in table]


def average(windows: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over windows, and the number of windows each model wins."""
    best = windows.groupby(["scope", "window"])["rmsse"].transform("min")
    windows = windows.assign(win=windows["rmsse"] == best)
    grouped = windows.groupby(["scope", "model"], sort=False)
    table = grouped[known_metrics(windows)].agg(["mean", "std"])
    table.columns = [f"{metric}_{statistic}" for metric, statistic in table.columns]
    table["wins"] = grouped["win"].sum()
    table["window_count"] = grouped.size()
    table["seconds_mean"] = grouped["seconds"].mean()
    return table.reset_index().sort_values(["scope", "rmsse_mean"], ignore_index=True)


def recommend(summary: pd.DataFrame, windows: pd.DataFrame, scope: str) -> tuple[str, str]:
    """Apply the fixed rule to the windows that were not used for tuning.

    Of the models whose accuracy is close to the best, take the fastest one with an acceptable
    bias. Returns the model and the reasoning.
    """
    table = summary[(summary["scope"] == scope) & (summary["windows"] == UNTUNED)]
    table = table.set_index("model").sort_values("rmsse_mean")
    leader = table.index[0]
    close = table[table["rmsse_mean"] <= table["rmsse_mean"].iloc[0] * (1 + CLOSE)]
    acceptable = close[close["bias_share_mean"].abs() <= MAX_BIAS]
    pool = acceptable if len(acceptable) else close
    model = pool["seconds_mean"].idxmin()
    row = table.loc[model]
    text = [
        f"{leader} has the lowest mean RMSSE ({table['rmsse_mean'].iloc[0]:.3f}).",
        f"Within {CLOSE:.0%} of it: {', '.join(close.index[1:])}. The difference is small."
        if len(close) > 1 else f"No other model is within {CLOSE:.0%} of it.",
    ]
    if len(table) > 1:
        second = table.index[1]
        scores = windows[(windows["scope"] == scope)].pivot(
            index="window", columns="model", values="rmsse")
        gap = scores[second] - scores[leader]
        text.append(f"Against {second}, it is better in {int((gap > 0).sum())} of {len(gap)} windows "
                    f"(all windows).")
    if len(acceptable) < len(close):
        excluded = [name for name in close.index if name not in acceptable.index]
        text.append(f"Average bias above {MAX_BIAS:.0%}: {', '.join(excluded)}.")
    text.append(
        f"Recommended: {model}, the fastest of these. RMSSE {row['rmsse_mean']:.3f} with a standard "
        f"deviation of {row['rmsse_std']:.3f} between windows, bias {row['bias_share_mean']:+.1%}, "
        f"{row['seconds_mean']:.1f} seconds per window.")
    return model, " ".join(text)


def write_report(directory: Path, store: str, tables: dict[str, pd.DataFrame],
                 results: list[dict], tuning_start: str, note: str = "") -> str:
    """Save the tables, text summary and charts. `note` is added to the limitations."""
    summary, windows = tables["summary"], tables["metrics_by_window"]
    advice = {scope: recommend(summary, windows, scope)[1] for scope in SCOPES}
    limits = (
        f"Settings were chosen on the window starting {tuning_start}, so results that include it "
        "favor the machine learning models. Other windows used the same settings without tuning. "
        "The windows before it are also earlier than the data used for that choice."
    )
    limits = f"{limits} {note}".strip()
    text = describe(store, tables, results, advice, limits)
    charts = make_charts(tables)
    points = [f"{SCOPES[scope]}: {advice[scope]}" for scope in SCOPES]
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(directory / f"{name}.csv", index=False)
        (directory / "summary.txt").write_text(text, encoding="utf-8")
        (directory / "report.html").write_text(
            render_page(f"Backtest report: {store}", points, limits, charts), encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot write the backtest to {directory}: {exc}") from exc
    return text


def describe(store, tables, results, advice, limits) -> str:
    lines = [f"Rolling backtest: {store}", "", "Windows"]
    for item in results:
        lines.append(
            f"  {item['window']} to {item['end']}: trained on {item['training_start']} to "
            f"{item['training_end']} ({item['training_rows']:,} rows), {item['products']:,} products, "
            f"{item['sample_products']} in the sample")
    lines += ["The final test period after that was not used.", "", limits]

    summary, windows = tables["summary"], tables["metrics_by_window"]
    for scope, title in SCOPES.items():
        for part in (ALL_WINDOWS, UNTUNED):
            table = summary[(summary["scope"] == scope) & (summary["windows"] == part)]
            shown = pd.DataFrame({"model": table["model"]})
            for metric, form in (("rmsse", "{:.3f}"), ("weighted_rmsse", "{:.3f}"),
                                 ("mase", "{:.3f}"), ("wape", "{:.1%}"), ("mae", "{:.3f}"),
                                 ("rmse", "{:.3f}"), ("bias_share", "{:+.1%}")):
                if f"{metric}_mean" not in table:
                    continue
                spread = form.replace("+", "")
                shown[LABELS.get(metric, metric.upper())] = [
                    f"{form.format(mean)} +/- {spread.format(std)}"
                    for mean, std in zip(table[f"{metric}_mean"], table[f"{metric}_std"])]
            shown["wins"] = table["wins"].astype(int)
            shown["seconds"] = table["seconds_mean"].map("{:.1f}".format)
            lines += ["", f"{title}, {part} ({int(table['window_count'].iloc[0])}): "
                          "mean +/- standard deviation", shown.to_string(index=False)]
        for metric, form in (("rmsse", "{:.3f}"), ("weighted_rmsse", "{:.3f}"), ("wape", "{:.1%}"),
                             ("bias_share", "{:+.1%}")):
            if metric not in windows:
                continue
            pivot = windows[windows["scope"] == scope].pivot(
                index="model", columns="window", values=metric)
            lines += ["", f"{title}, {LABELS.get(metric, metric.upper())} by window",
                      pivot.map(form.format).rename_axis(None).rename_axis(None, axis=1).to_string()]
        groups = tables["metrics_by_group"]
        for metric, form in (("rmsse", "{:.3f}"), ("weighted_rmsse", "{:.3f}"), ("wape", "{:.1%}")):
            if metric not in groups:
                continue
            pivot = groups[groups["scope"] == scope].pivot(
                index="model", columns="group", values=metric)
            lines += ["", f"{title}, {LABELS.get(metric, metric.upper())} by group, mean of all windows",
                      pivot.map(form.format).rename_axis(None).rename_axis(None, axis=1).to_string()]
        lines += ["", f"{title}, recommendation: {advice[scope]}"]

    totals = windows[windows["scope"] == "sample"].groupby("model", sort=False)[
        ["fallbacks", "clipped_days", "seconds"]].sum()
    excluded = int(windows["rmsse_excluded"].sum())
    lines += ["", "Totals over all windows, on every product each model ran on", totals.to_string(),
              "", f"Series left out of RMSSE and MASE because their history never changed: {excluded}"]
    reasons = {}
    for item in results:
        for entry in item["models"]:
            for reason, count in entry["reasons"].items():
                key = (entry["model"], reason)
                reasons[key] = reasons.get(key, 0) + count
    lines += [f"  {count} x {model} replaced by a simpler model: {reason}"
              for (model, reason), count in reasons.items()]
    return "\n".join(lines) + "\n"


def make_charts(tables: dict[str, pd.DataFrame]) -> list[tuple]:
    summary, windows, groups = (
        tables[name] for name in ("summary", "metrics_by_window", "metrics_by_group"))
    charts = []
    for scope, title in SCOPES.items():
        average_rows = summary[(summary["scope"] == scope) & (summary["windows"] == UNTUNED)]
        charts.append((
            f"{title}: mean RMSSE", "Lower is better. Windows not used for tuning",
            bar_chart(average_rows, "model", "rmsse_mean", ".3f", horizontal=True), average_rows))
        rows = windows[windows["scope"] == scope]
        baseline = rows[rows["model"] == BASELINE].set_index("window")["rmsse"]
        relative = rows.assign(difference=rows["rmsse"] / rows["window"].map(baseline) - 1)
        relative = relative[relative["model"].isin(COLORS)]
        charts.append((
            f"{title}: RMSSE against the 28-day average", "Difference by window start. Below zero is "
            "better. The naive models are left out",
            multi_line_chart(relative, "window", "difference", "model", COLORS, "+.1%"),
            relative[["window", "model", "rmsse", "difference"]]))
        weeks = groups[(groups["scope"] == scope) & (groups["grouping"] == "week")]
        weeks = weeks[weeks["model"].isin(COLORS)]
        charts.append((
            f"{title}: RMSSE by forecast week", "Mean of all windows. The naive models are left out",
            multi_line_chart(weeks, "group", "rmsse", "model", COLORS, ".3f"),
            weeks[["group", "model", "rmsse", "wape"]]))
        charts.append((
            f"{title}: bias", "Mean over- or under-forecast as a share of units sold. Windows not "
            "used for tuning",
            bar_chart(average_rows, "model", "bias_share_mean", "+.1%", horizontal=True),
            average_rows[["model", "bias_share_mean", "bias_share_std"]]))
    timing = summary[(summary["scope"] == "sample") & (summary["windows"] == ALL_WINDOWS)]
    timing = timing.sort_values("seconds_mean")
    charts.append((
        "Run time", "Mean seconds per window to train and forecast. ETS and ARIMA ran only on the "
        "product sample; the others on all products",
        bar_chart(timing, "model", "seconds_mean", ".1f", horizontal=True),
        timing[["model", "seconds_mean"]]))
    return charts
