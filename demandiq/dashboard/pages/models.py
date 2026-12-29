"""Errors of the forecasting models."""

import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import get

MEASURES = {
    "RMSSE": ("rmsse", 3, "Every product counts equally. Below 1 is a smaller error than predicting each day "
                          "from the day before in past sales."),
    "Weighted RMSSE": ("weighted_rmsse", 3, "Products with more revenue count more."),
    "WAPE": ("wape", 1, "Total error as a share of total sales. High for daily sales of single products, "
                        "because many products sell only a few units a day.")}
GROUPS = {"Category": "category", "Sales volume": "volume", "Forecast week": "week"}

ui.header("Model Comparison", "How far the forecasts were from recorded sales. All measures are errors: lower is better.")

backtest, test = get("/models/comparison"), get("/models/final-test")
default = backtest.data["default_model"]
choice = st.segmented_control("Error measure", list(MEASURES), default="RMSSE", required=True, key="measure")
measure, digits, meaning = MEASURES[choice]
st.caption(meaning)


def shown(value) -> str:
    return ui.percent(value, digits) if measure == "wape" else ui.number(value, digits)


def ranking(rows: list[dict], field: str):
    rows = sorted(rows, key=lambda row: row[field])
    return ui.bars([ui.model_name(row["model"]) for row in rows], [row[field] for row in rows],
                   [shown(row[field]) for row in rows], highlight=[ui.model_name(default)])


number = "%" if measure == "wape" else "3"
tuned = "without tuning window"
summary = sorted((row for row in backtest.data["summary"] if row["windows"] == tuned),
                 key=lambda row: row[f"{measure}_mean"])
overall = sorted((row for row in test.data["results"] if row["grouping"] == "overall"), key=lambda row: row[measure])
left, right = st.columns(2)
with left, ui.card("Backtest", backtest.kind(f"summary.{measure}_mean"), height="stretch",
                   help="Periods of 28 days that were not used to choose settings. The dark bar is the model in use."):
    if summary:
        st.caption(f"Mean {choice} of {summary[0]['window_count']} past periods, lower is better")
        ui.plot(ranking(summary, f"{measure}_mean"), f"Mean {choice} of each model in the backtest")
    else:
        ui.empty("There are no backtest results.")
with right, ui.card("Final test", test.kind(f"results.{measure}"), height="stretch",
                    help="A period that was used once, after all choices were made. The dark bar is the model in use."):
    if overall:
        st.caption(f"{choice} from {ui.day(overall[0]['start_date'])} to {ui.day(overall[0]['end_date'])}, "
                   "lower is better")
        ui.plot(ranking(overall, measure), f"{choice} of each model in the final test")
    else:
        ui.empty("There are no final test results.")
st.caption(f"Model in use: {ui.model_name(default)}. Blend is the mean of Weekly LightGBM and the 28-day average.")

with ui.card("Backtest by period", backtest.kind(f"windows.{measure}"),
             text=f"{choice} of 28 days from the day shown. Darker is a larger error.",
             help="Shows whether a model is good every time, or only on average."):
    periods = sorted({(row["start_date"], row["used_for_tuning"]) for row in backtest.data["windows"]})
    found = {(row["model"], row["start_date"]): row[measure] for row in backtest.data["windows"]}
    models = [row["model"] for row in summary]
    if periods and models:
        labels = [f"{ui.day(start, year=False)}<br>{start[:4]}{'*' if used else ''}" for start, used in periods]
        values = [[found.get((model, start)) for start, _ in periods] for model in models]
        ui.plot(ui.heatmap(
            values, labels, [ui.model_name(model) for model in models],
            [[shown(value) for value in line] for line in values],
            [[f"{ui.model_name(model)}, 28 days from {ui.day(start)}: {shown(value)}"
              for value, (start, _) in zip(line, periods)] for model, line in zip(models, values)],
            70 + 38 * len(models)), f"{choice} of each model in each period")
        st.caption("\\* Settings were chosen on this period, so its errors are too low.")
    else:
        ui.empty("There are no results by period.")

left, right = st.columns([1, 1])
with left, ui.card("Final test by group", test.kind(f"results.{measure}", "results.group_name"), height="stretch"):
    group = st.segmented_control("Group", list(GROUPS), default="Category", required=True, key="group")
    rows = [row for row in test.data["results"] if row["grouping"] == GROUPS[group] and row["model"] == default]
    ui.plot(ui.bars([ui.words(row["group_name"]) for row in rows], [row[measure] for row in rows],
                    [shown(row[measure]) for row in rows]), f"{choice} of the model in use by {group.lower()}")
    st.caption(f"{choice} of {ui.model_name(default)}, lower is better")
with right, ui.card("Do the ranges hold?", test.kind("coverage.coverage_90"), height="stretch",
                    text="Share of results inside the range, by target",
                    help="In the final test. The share should be close to the target."):
    coverage = [row for row in test.data["coverage"] if row["grouping"] == "overall"]
    lines = [{"kind": "One day" if row["kind"] == "daily" else "Total of days",
              "range": f"{level}%", "found": row[f"coverage_{level}"] * 100,
              "backtest": row[f"coverage_{level}_backtest"] * 100}
             for row in coverage for level in (50, 80, 90)]
    st.dataframe(lines, hide_index=True, column_config={
        "kind": "Forecast of", "range": st.column_config.TextColumn("Target"),
        "found": st.column_config.ProgressColumn("Final test", format="%.1f%%", min_value=0, max_value=100),
        "backtest": st.column_config.NumberColumn("Backtest", format="%.1f%%")})

with ui.card("All final test errors", key="final_table") as box:
    ui.table(box, [{**row, "model": ui.model_name(row["model"])} for row in overall], {
        "model": ("Model", "text"), "rmsse": ("RMSSE", "3"), "weighted_rmsse": ("Weighted RMSSE", "3"),
        "mase": ("MASE", "3"), "wape": ("WAPE", "%"), "mae": ("MAE", "3", "Mean error in units a day"),
        "rmse": ("RMSE", "3", "Error in units a day, with large errors counting more"),
        "bias_share": ("Bias", "%", "Above zero means forecasts too high, as a share of sales")}, test, "results.")

ui.notes(backtest, test)
