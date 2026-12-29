"""Inventory figures of one M5 store, from the forecast after the data and a stock file."""

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.analytics.output import save_analysis
from demandiq.charts import bar_chart, heatmap, multi_line_chart
from demandiq.config import Assumptions, Settings
from demandiq.errors import ConfigurationError, ReconciliationError
from demandiq.forecasting.pipeline import VOLUME_GROUPS
from demandiq.forecasting.quantiles import LEVELS, NAMES, RECENT_DAYS
from demandiq.inventory import classes
from demandiq.inventory.classes import ABC, DAYS, XYZ, classify, combine
from demandiq.inventory.policy import (
    Demand, days_of_cover, normal_safety_stock, order_quantity, safety_stock, whole_units,
)
from demandiq.inventory.stock import (
    SIMULATED, load_stock, simulate_stock, stock_path, write_sample,
)
from demandiq.storage import load_processed

logger = logging.getLogger(__name__)

NO_RECORD = "no stock record"
STATUSES = {
    "out of stock": "no units on hand",
    "at or below reorder point": "on hand and on order together do not exceed the reorder point",
    "overstock": "more than the demand of the whole forecast period, at the chosen service level",
    "within range": "none of the above",
    NO_RECORD: "the stock file has no row for the product",
}
QUANTILE, NORMAL, TARGET = "forecast errors", "z-score formula", "target"
COLORS = {QUANTILE: "#257de0", NORMAL: "#f47230", TARGET: "#191919"}
NOTE = (
    "Sales are not demand. When a product was out of stock, nobody could buy it, and M5 does not record "
    "when that happened. Forecasts, reorder points and safety stock may therefore be too low. These are "
    "calculations for a review by a person, not orders to place.")


def check_period(settings: Settings) -> None:
    days, horizon = settings.assumptions.protection_days, settings.forecast_horizon
    if not 1 <= days <= horizon:
        raise ConfigurationError(
            f"Lead time ({settings.assumptions.lead_time_days} days) and review period "
            f"({settings.assumptions.review_period_days} days) cover {days} days, but demand is forecast "
            f"for {horizon}. Lower DEMANDIQ_LEAD_TIME_DAYS or DEMANDIQ_REVIEW_PERIOD_DAYS so that they add "
            f"up to 1 to {horizon} days")


def load_recent(settings: Settings, store: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Return the last year of sales, and the last date."""
    name = f"m5_{store}"
    last_date = load_processed(settings, name, ["date"])["date"].max()
    sales = load_processed(
        settings, name, ["date", "product_id", "department", "units_sold", "price", "is_listed"],
        [("date", ">", last_date - pd.Timedelta(days=DAYS))])
    return sales.astype({"product_id": str, "department": str}), last_date


def write_samples(settings: Settings) -> list[Path]:
    """Write simulated stock for every configured store; return the files."""
    parts = {}
    for store in settings.m5_stores:
        sales, last_date = load_recent(settings, store)
        recent = sales[
            sales["is_listed"] & (sales["date"] > last_date - pd.Timedelta(days=RECENT_DAYS))]
        parts.setdefault(stock_path(settings, store), []).append(simulate_stock(
            recent.groupby("product_id")["units_sold"].mean(), store, last_date))
    for path, tables in parts.items():
        write_sample(path, pd.concat(tables))
    return list(parts)


def prepare(settings: Settings, store: str) -> dict:
    """Load stock, sales and forecast, and calculate the figures of every product.

    `products` is the calculated table and `inputs` the one it was calculated from, so that a
    scenario can calculate it again with other assumptions.
    """
    # Imported here because loading PyTorch takes seconds that the calculations do not need.
    from demandiq.forecasting.future import forecast_future

    # Everything that a user may have to fix is checked before a model is trained.
    check_period(settings)
    assumptions = settings.assumptions
    sales, last_date = load_recent(settings, store)
    current = sales[(sales["date"] == last_date) & sales["is_listed"]].set_index("product_id")
    source = stock_path(settings, store)
    stock = load_stock(source, store, current.index, last_date)

    forecast = forecast_future(settings, store)
    demand = Demand(forecast["total_quantiles"], forecast["past_totals"])
    check_distribution(demand, forecast["total_quantiles"], assumptions.protection_days)
    groups = forecast["total_quantiles"].drop_duplicates("product_id").set_index("product_id")
    products = groups[["category", "volume"]].join(current[["department", "price"]])
    products = products.join(classify(sales, last_date)).join(daily_deviation(sales, last_date))
    inputs = products.loc[demand.products]
    return {
        "products": calculate(inputs, demand, stock, assumptions), "inputs": inputs, "stock": stock,
        "demand": demand, "forecast": forecast, "sales": sales, "source": source}


def analyze_inventory(settings: Settings, store: str) -> tuple[Path, str]:
    """Calculate and save the inventory figures; return their directory and a text summary."""
    data, assumptions = prepare(settings, store), settings.assumptions
    coverage = compare_coverage(data["forecast"], data["sales"], assumptions)
    return write_inventory(
        settings, store, assumptions, data["forecast"]["record"], data["source"], data["products"],
        coverage)


def daily_deviation(sales: pd.DataFrame, last_date: pd.Timestamp) -> pd.Series:
    """Standard deviation of each product's daily sales over the last 56 days."""
    recent = sales[
        sales["is_listed"] & (sales["date"] <= last_date)
        & (sales["date"] > last_date - pd.Timedelta(days=RECENT_DAYS))]
    return recent.groupby("product_id")["units_sold"].std().rename("daily_std")


def check_distribution(demand: Demand, saved: pd.DataFrame, days: int) -> None:
    """The errors used here must give the same quantiles as the saved forecast."""
    rows = saved[saved["days"] == days].set_index("product_id").loc[demand.products]
    # The saved values also have crossings removed, which this order repeats.
    values = np.maximum.accumulate(
        np.column_stack([demand.single_quantile(days, level) for level in LEVELS]), axis=1)
    if not np.allclose(values, rows[NAMES].to_numpy(), rtol=1e-9, atol=1e-9):
        raise ReconciliationError("The demand distribution does not match the saved quantiles")


def calculate(
    products: pd.DataFrame, demand: Demand, stock: pd.DataFrame, assumptions: Assumptions
) -> pd.DataFrame:
    """Add every inventory figure to a table indexed like `demand.products`."""
    lead, days = assumptions.lead_time_days, assumptions.protection_days
    level, horizon = assumptions.service_level, demand.horizon
    table = products.copy()
    table["daily_demand"] = demand.expected(horizon) / horizon
    table["lead_time_demand"] = demand.expected(lead)
    table["protection_demand"] = demand.expected(days)
    table["reorder_point"] = demand.quantile(days, level)
    table["reorder_point_units"] = whole_units(table["reorder_point"])
    table["safety_stock"] = safety_stock(table["reorder_point"], table["protection_demand"])
    table["normal_safety_stock"] = normal_safety_stock(table["daily_std"], days, level)
    table["safety_stock_difference"] = table["safety_stock"] - table["normal_safety_stock"]

    table["assumed_unit_cost"] = table["price"].where(table["price"] > 0) * assumptions.unit_cost_share
    table["order_quantity"] = order_quantity(
        table["daily_demand"], table["assumed_unit_cost"], assumptions.ordering_cost,
        assumptions.holding_rate)
    # An order of a product with demand has at least one unit.
    table["order_quantity_units"] = np.maximum(
        np.floor(table["order_quantity"] + 0.5), (table["daily_demand"] > 0).astype(float)
    ).where(table["order_quantity"].notna())
    table["order_quantity_days"] = days_of_cover(table["order_quantity"], table["daily_demand"])
    table["order_quantity_note"] = np.select(
        [table["daily_demand"] <= 0, table["order_quantity"].isna()], ["no demand", "no price"], "")

    table = table.join(stock)
    table["stock_position"] = table["on_hand"] + table["on_order"]
    table["stockout_risk_lead_time"] = demand.risk(lead, table["on_hand"])
    table["stockout_risk_protection"] = demand.risk(days, table["stock_position"])
    table["days_of_cover_on_hand"] = days_of_cover(table["on_hand"], table["daily_demand"])
    table["days_of_cover_position"] = days_of_cover(table["stock_position"], table["daily_demand"])
    table["horizon_demand_limit"] = whole_units(demand.quantile(horizon, level))
    table["overstock_units"] = (table["stock_position"] - table["horizon_demand_limit"]).clip(lower=0)
    table["overstock_value"] = table["overstock_units"] * table["assumed_unit_cost"]
    table["status"] = np.select([
        table["on_hand"].isna(), table["on_hand"] == 0,
        table["stock_position"] <= table["reorder_point_units"], table["overstock_units"] > 0,
    ], [NO_RECORD, *list(STATUSES)[:3]], "within range")
    figures = table.select_dtypes("number")
    if (figures < 0).drop(columns=["revenue", "safety_stock_difference"], errors="ignore").any(axis=None):
        raise ReconciliationError("An inventory figure is negative")
    return table.reset_index()


def compare_coverage(
    forecast: dict, sales: pd.DataFrame, assumptions: Assumptions
) -> pd.DataFrame:
    """How often past demand stayed within the reorder point of each method, by sales volume.

    Each backtest window uses errors and sales from before it only, so the first one is left out. The
    final test period is left out as well, so that it cannot influence the choice of a method.
    """
    past, days = forecast["past_totals"], assumptions.protection_days
    names = forecast["record"]["error_windows"][:-1]
    parts = []
    for number, name in enumerate(names[1:], start=1):
        window = past[past["window"] == name]
        demand = Demand(window, past[past["window"].isin(names[:number])])
        rows = window[window["days"] == days].set_index("product_id").loc[demand.products]
        deviation = daily_deviation(sales, pd.Timestamp(name) - pd.Timedelta(days=1))
        points = {
            QUANTILE: demand.quantile(days, assumptions.service_level),
            NORMAL: rows["forecast"].to_numpy() + normal_safety_stock(
                deviation.reindex(demand.products), days, assumptions.service_level)}
        for method, point in points.items():
            parts.append(pd.DataFrame({
                "volume": rows["volume"].to_numpy(), "method": method,
                "covered": rows["units_sold"].to_numpy() <= point,
                "safety_stock": safety_stock(point, rows["forecast"])}))
    if not parts:
        return pd.DataFrame(columns=["volume", "method", "periods", "covered", "mean_safety_stock"])
    rows = pd.concat(parts)
    rows = pd.concat([rows, rows.assign(volume="all")])
    table = rows.groupby(["volume", "method"]).agg(
        periods=("covered", "size"), covered=("covered", "mean"),
        mean_safety_stock=("safety_stock", "mean"))
    order = pd.MultiIndex.from_product([[*VOLUME_GROUPS, "all"], [QUANTILE, NORMAL]])
    return table.reindex(order).rename_axis(["volume", "method"]).dropna().reset_index()


def assumption_table(assumptions: Assumptions) -> pd.DataFrame:
    return pd.DataFrame([
        ("Lead time", assumptions.lead_time_days, "days from order to delivery, always the same"),
        ("Review period", assumptions.review_period_days, "days between two looks at the stock"),
        ("Service level", assumptions.service_level,
         "chance of no stockout during lead time and review period"),
        ("Ordering cost", assumptions.ordering_cost,
         "per order of one product, in the currency of the prices"),
        ("Holding rate", assumptions.holding_rate, "per year, as a share of unit cost"),
        ("Unit cost", assumptions.unit_cost_share, "share of the current price"),
        ("Pack size", assumptions.pack_size, "units; orders are whole packs"),
        ("Minimum order", assumptions.minimum_order, "units per order of one product"),
        ("Cover limit", assumptions.cover_limit_days, "days of demand that stock may reach by an order"),
        ("Cover limit, food", assumptions.cover_limit_days_food, "the same, for food"),
        ("Order budget", assumptions.order_budget, "for all orders of one review; empty means no limit"),
        ("Salvage value", assumptions.salvage_share, "of an unsold unit, as a share of unit cost"),
        ("Selling period", assumptions.selling_period_days, "days, for the single-period calculation"),
        ("Fixed cover", assumptions.fixed_cover_weeks, "weeks of recent sales, for the simple policy"),
    ], columns=["assumption", "value", "meaning"]).assign(source="assumed, not in the M5 data")


def write_inventory(
    settings, store, assumptions, record, source, products, coverage
) -> tuple[Path, str]:
    combined = combine(products.set_index("product_id"))
    simulated = (products["source"] == SIMULATED).any()
    label = "SIMULATED stock" if simulated else "stock file"
    comparison = products.groupby("volume").agg(
        products=("product_id", "size"), daily_demand=("daily_demand", "median"),
        safety_stock=("safety_stock", "median"), normal_safety_stock=("normal_safety_stock", "median"),
        normal_is_zero=("normal_safety_stock", lambda values: float((values == 0).mean())),
        normal_is_lower=("safety_stock_difference", lambda values: float((values > 0).mean())),
    ).reindex(VOLUME_GROUPS).dropna().reset_index()
    status = products["status"].value_counts().reindex(STATUSES, fill_value=0)
    status = status.rename_axis("status").reset_index(name="products")
    status["meaning"] = status["status"].map(STATUSES)
    status["stock_source"] = SIMULATED if simulated else "actual"

    known = products[products["on_hand"].notna()]
    limits = [-np.inf, 0, 7, 14, 28, 56, np.inf]
    cover = pd.cut(known["days_of_cover_on_hand"], limits, labels=[
        "None", "Up to 7", "7-14", "14-28", "28-56", "Over 56"])
    cover = cover.value_counts(sort=False).rename_axis("days_of_cover").reset_index(name="products")
    risk = pd.cut(known["stockout_risk_protection"], [-np.inf, 0.05, 0.2, 0.5, 0.8, np.inf], labels=[
        "Up to 5%", "5-20%", "20-50%", "50-80%", "Over 80%"])
    risk = risk.value_counts(sort=False).rename_axis("stockout_risk").reset_index(name="products")

    assumed = {f"assumed_{name}": value for name, value in asdict(assumptions).items()}
    tables = {
        "assumptions": assumption_table(assumptions),
        "products": products.rename(columns={"source": "stock_source"}).assign(**assumed),
        "abc_xyz": combined,
        **{name: table.assign(**assumed) for name, table in (
            ("safety_stock_comparison", comparison), ("safety_stock_coverage", coverage),
            ("stock_status", status))},
    }
    days, level = assumptions.protection_days, assumptions.service_level
    long_orders = (products["order_quantity_days"] > 90).sum()
    top = combined[combined["abc"] == "A"]
    new, unsold = ((products["xyz"] == name).sum() for name in (classes.NEW, classes.NO_SALES))
    quiet = products["normal_safety_stock"] == 0
    points = [
        "ASSUMPTIONS, not in the M5 data: "
        f"lead time {assumptions.lead_time_days} days, review period {assumptions.review_period_days} "
        f"days, service level {level:.0%}, ordering cost {assumptions.ordering_cost:.2f} per order and "
        f"product, holding cost {assumptions.holding_rate:.0%} of unit cost a year, unit cost "
        f"{assumptions.unit_cost_share:.0%} of price.",
        (f"SIMULATED STOCK, not real: on-hand and on-order units come from {source.name} and were made up. "
         "Stockout risk, days of cover and overstock only show how the calculation works."
         if simulated else f"Current stock comes from {source.name}."),
        f"Demand forecast for {record['start']} to {record['end']} by {record['model']} with its frozen "
        f"settings, trained on sales up to {record['origin']}. {len(products):,} products.",
        f"ABC uses revenue of the last 52 weeks: {top['products'].sum():,} A products "
        f"({top['share_of_products'].sum():.0%}) have {top['share_of_revenue'].sum():.0%} of revenue. XYZ "
        f"uses the variation of weekly sales. New products: {new}; without sales: {unsold}.",
        f"Reorder point: units that demand over {days} days (lead time and review period) stays within in "
        f"{level:.0%} of cases. Safety stock is the part above expected demand: "
        f"{products['safety_stock'].sum():,.0f} units in total, against "
        f"{products['normal_safety_stock'].sum():,.0f} with the z-score formula.",
        f"The z-score formula gives no safety stock at all to {int(quiet.sum())} products, because they sold "
        f"nothing, or the same every day, in the last {RECENT_DAYS} days.",
    ]
    if len(coverage):
        share = coverage.set_index(["volume", "method"])["covered"]
        points.append(
            f"In past periods of {days} days, demand stayed within the reorder point in "
            f"{share['all', QUANTILE]:.1%} of cases with forecast errors and in {share['all', NORMAL]:.1%} with "
            f"the z-score formula (target {level:.0%}). For slow sellers: {share['low', QUANTILE]:.1%} and "
            f"{share['low', NORMAL]:.1%}." if "low" in share.index else
            f"Past coverage: {share['all', QUANTILE]:.1%} and {share['all', NORMAL]:.1%}.")
        points.append(
            "Why they differ: the formula treats every day as independent, but a forecast that is too low "
            "today is often too low tomorrow, so errors over several days grow faster than it assumes. For "
            "slow sellers, a normal curve also misses the rare large sales between many zeros, and a quiet "
            "period makes the formula ask for no safety stock at all.")
    points += [
        "Order quantity (EOQ) balances ordering and holding cost only. For "
        f"{long_orders:,} products it is more than 90 days of demand, which ignores shelf life and space.",
        f"With the {label}: " + ", ".join(
            f"{row.products:,} {row.status}" for row in status.itertuples() if row.products) + ".",
    ]

    def grid(column):
        table = combined.pivot(index="abc", columns="xyz", values=column)
        return table.reindex(index=ABC, columns=XYZ).rename_axis(None, axis=1)

    charts = [
        ("ABC-XYZ: products", "Number of products. A has the most revenue, X the steadiest weekly sales",
         heatmap(grid("products"), ",.0f"), combined),
        ("ABC-XYZ: revenue", "Share of revenue of the last 52 weeks",
         heatmap(grid("share_of_revenue"), ".1%"), combined)]
    if len(coverage):
        target = coverage.drop_duplicates("volume").assign(method=TARGET, covered=level)
        charts.append((
            "Did past demand stay within the reorder point?",
            f"Share of past {days}-day periods without a stockout, by sales volume. Assumed service level: "
            f"{level:.0%}", multi_line_chart(
                pd.concat([coverage, target]), "volume", "covered", "method", COLORS, ".1%"), coverage))
    charts += [
        (f"Stock status, {label}", "Number of products; the table explains each status",
         bar_chart(status, "status", "products", ",.0f"), status),
        (f"Stockout risk, {label}", f"Products by the chance that demand over {days} days (assumed) is more "
         "than the stock on hand and on order", bar_chart(risk, "stockout_risk", "products", ",.0f"), risk),
        (f"Days of cover, {label}", "Products by the days that the stock on hand lasts at the mean forecast",
         bar_chart(cover, "days_of_cover", "products", ",.0f"), cover)]
    title = f"Inventory: M5 store {store}" + (" (simulated stock)" if simulated else "")
    return save_analysis(
        settings.inventory_dir / f"m5_{store}", title, points, NOTE, tables, charts)
