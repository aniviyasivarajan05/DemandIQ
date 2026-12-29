"""Forecasts of single products."""

import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import forecast_path, get, product_path

ORDERS = {"Highest forecast": ("forecast", "desc"), "Lowest forecast": ("forecast", "asc"),
          "Product ID": ("product_id", "asc")}

ui.header("Product Forecasts", "Expected sales of each product, with ranges that show how sure the forecast is.")


def sorting(column) -> dict:
    sort, order = ORDERS[column.selectbox("Sort by", list(ORDERS), key="forecasts_sort")]
    return {"sort": sort, "order": order}


filters = ui.product_filters("forecasts", sorting)
rows, buttons = ui.paged("/forecasts", "forecasts", days=28, **filters)
if not rows.data:
    ui.empty("No product matches the search and filters.")
    st.stop()

with ui.card("Sales and forecast", key="product",
             help="A 90% range should contain about 9 of 10 results.") as box:
    left, right = st.columns([1.4, 1], vertical_alignment="bottom")
    chosen = left.selectbox("Product to show", [row["product_id"] for row in rows.data],
                            help="The products of the list below. Search above to find another.")
    weeks = right.segmented_control("Past sales shown", [4, 12, 25], default=12, required=True, key="history",
                                    format_func=lambda count: f"{count} weeks")
    detail = get(product_path(chosen))
    forecast = get(forecast_path(chosen))
    sales = get(product_path(chosen, "sales"), days=weeks * 7)
    facts = detail.data
    box.add(detail.kind("price", "abc", "units_52_weeks"), sales.kind("units"),
            forecast.kind("daily.forecast", "daily.q95"))
    st.caption(
        f"{ui.plain(facts['department'])}, class "
        f"{facts['abc']}{facts['xyz'] if len(facts['xyz']) == 1 else ', ' + facts['xyz'].lower()}, price "
        f"{ui.number(facts['price'], 2)}, {ui.number(facts['units_52_weeks'])} units sold in 52 weeks")
    ui.plot(ui.sales_and_forecast(sales.data, forecast.data["daily"], 320),
            f"Daily sales of {chosen}, then the forecast with its prediction ranges")
    st.caption(f"Model: {ui.model_name(forecast.data['model'])}, made with sales up to "
               f"{ui.day(forecast.data['origin'])}")

totals = [row for row in forecast.data["totals"] if row["days"] in (7, 14, 28)]
for column, row in zip(st.columns(3), totals):
    with column:
        ui.metric(f"Total of {row['days']} days", f"{ui.number(row['forecast'])} units",
                  forecast.kind("totals.forecast", "totals.q05", "totals.q95"),
                  f"90% range {ui.number(row['q05'])} to {ui.number(row['q95'])}", key=f"total_{row['days']}")

with ui.card("Products", text="Expected total of 28 days, with its range") as box:
    ui.table(box, rows.data, {
        "product_id": ("Product", "text"), "department": ("Department", "text"), "abc": ("ABC", "text"),
        "xyz": ("XYZ", "text"), "forecast": ("Forecast units", "1", "Expected total of 28 days"),
        "q05": ("Low", "1", "5% of results are lower"), "q50": ("Middle", "1", "Half of the results are lower"),
        "q95": ("High", "1", "5% of results are higher")}, rows)
    buttons()

ui.notes(forecast, sales, detail)
