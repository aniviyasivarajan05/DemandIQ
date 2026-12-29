"""The most important figures of the store."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import forecast_path, get, product_path

SALES_DAYS = 84
YEAR_DAYS = 364  # Whole weeks, so every weekday counts equally often.

ui.header("Overview", "Demand, forecast quality and stock of one store at a glance.")

overview = get("/overview")
forecast = get("/forecasts/totals")
test = get("/models/final-test")
facts = overview.data
last = date.fromisoformat(facts["last_date"])
sales = get("/sales", group_by="category", interval="day", start=str(last - timedelta(days=YEAR_DAYS - 1)))
orders = get("/recommendations", decision="order", sort="avoided_lost_sales", order="desc", page_size=8)

if not sales.data or not forecast.data:
    ui.empty("There are no sales or forecasts to show.")
    st.stop()

# Headline cards
first, second, third, fourth = st.columns([1.15, 1.2, 1.2, 1])
with first:
    change = facts["forecast_units"] / facts["units_last_28_days"] - 1 if facts["units_last_28_days"] else None
    ui.hero(
        f"{len(forecast.data)}-day forecast demand", ui.number(facts["forecast_units"]),
        overview.kind("forecast_units"),
        f"units, {ui.day(facts['forecast_start'], year=False)} to {ui.day(facts['forecast_end'])}",
        f"{ui.percent(change, 1, sign=True)} on the 28 days before",
        pd.DataFrame({"date": [row["date"] for row in forecast.data],
                      "value": [row["forecast"] for row in forecast.data]}))
with second:
    overall = {row["model"]: row["rmsse"] for row in test.data["results"] if row["grouping"] == "overall"}
    baseline = overall.get("seasonal_naive")
    better = 1 - facts["test_rmsse"] / baseline if baseline else None
    ui.metric(
        "Forecast improvement",
        "–" if better is None else f"{ui.percent(abs(better))} {'less' if better >= 0 else 'more'} error",
        test.kind("results.rmsse"), "than repeating last week",
        f"RMSSE {ui.number(facts['test_rmsse'], 2)}, lower is better",
        help="Measured on a final test period that was used once. RMSSE is the size of the forecast error: "
             f"{ui.number(facts['test_rmsse'], 3)} for the model in use and {ui.number(baseline, 3)} for repeating "
             "the sales of the same weekday one week earlier.")
with third:
    ui.metric(
        "Out of stock", ui.number(facts["out_of_stock"]), overview.kind("out_of_stock"),
        f"of {ui.number(facts['products'])} products",
        f"**{ui.number(facts['at_or_below_reorder_point'])}** more at or below reorder point",
        help="Products with no stock on hand. The others still have stock, but it is time to order. The stock is made "
             "up and a single snapshot, so there is no trend.", icon=":red[:material/error:]",
        meter=facts["out_of_stock"] / facts["products"], color=ui.RED)
with fourth:
    ui.metric(
        "Overstock", ui.number(facts["overstock"]), overview.kind("overstock"),
        f"of {ui.number(facts['products'])} products", "above the planned maximum",
        help="Products with more stock than the order rules would ever build up. The stock is made up and a single "
             "snapshot, so there is no trend.", icon=":orange[:material/warning:]",
        meter=facts["overstock"] / facts["products"], color=ui.AMBER)

# Sales and forecast
start = str(last - timedelta(days=SALES_DAYS - 1))
daily = pd.DataFrame(sales.data).groupby("period", as_index=False)["units"].sum()
recent = daily[daily["period"] >= start].rename(columns={"period": "date"}).to_dict("records")
left, right = st.columns([1.2, 1])
with left, ui.card(
        "Whole store", sales.kind("units"), forecast.kind("forecast"), height="stretch",
        text="Sales, then expected units a day",
        help="There is no prediction range for the whole store, because ranges of single products cannot be added up."):
    ui.plot(ui.sales_and_forecast(recent, forecast.data, 300), "Daily sales of the store, then the forecast")
with right:
    best = get("/forecasts", days=28, sort="forecast", order="desc", page_size=10)
    kinds = (sales.kind("units"), best.kind("forecast", "q95"))
    with ui.card("One product", *kinds, height="stretch",
                 help="The products with the highest forecast. All others are in Product Forecasts."):
        if best.data:
            chosen = st.selectbox("Product", [row["product_id"] for row in best.data], key="overview_product",
                                  label_visibility="collapsed")
            product = get(forecast_path(chosen))
            history = get(product_path(chosen, "sales"), days=SALES_DAYS)
            ui.plot(ui.sales_and_forecast(history.data, product.data["daily"], 284),
                    f"Daily sales of {chosen}, then the forecast with its prediction range")
        else:
            ui.empty("There are no product forecasts.")

# Orders
with ui.card("Top products to reorder", text="Orders that avoid the most lost sales") as box:
    if orders.data:
        ui.table(box, orders.data, {
            "product_id": ("Product", "text"), "department": ("Department", "text"),
            "stock_position": ("Stock", "0", "Units on hand and on order"),
            "reorder_point_units": ("Reorder point", "0", "Order when stock falls to this many units"),
            "order_units": ("Order units", "0"), "order_cost": ("Order cost", "0", "In the currency of the prices"),
            "avoided_lost_sales": ("Avoided lost sales", "0", "In the currency of the prices")}, orders)
    else:
        ui.empty("No product needs an order.")
    st.page_link("demandiq/dashboard/pages/recommendations.py", label="All recommendations",
                 icon=":material/arrow_forward:")

# Categories and weekdays
frame = pd.DataFrame(sales.data)
since = f"{ui.day(sales.data[0]['period'])} to {ui.day(facts['last_date'])}"
left, right = st.columns(2)
with left, ui.card("Sales by category", sales.kind("units", "group"), text=f"Units, {since}", height="stretch"):
    units = frame.groupby("group")["units"].sum().sort_values(ascending=False)
    ui.plot(ui.columns([ui.words(name) for name in units.index], units.tolist(),
                       [ui.number(value) for value in units], "Units"), "Units sold by category")
with right, ui.card("Sales by weekday", sales.kind("units", "period"), text=f"Mean units a day, {since}",
                    height="stretch"):
    weekday = daily.assign(day=pd.to_datetime(daily["period"]).dt.day_of_week).groupby("day")["units"].mean()
    ui.plot(ui.columns([("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")[index] for index in weekday.index],
                       weekday.tolist(), [ui.number(value) for value in weekday], "Units a day"),
            "Mean units sold by weekday")

ui.notes(overview, sales, forecast, test, orders)
