"""Inventory formulas against examples worked out by hand, stock files, and the whole command."""

import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import Assumptions, load_settings
from demandiq.errors import (
    ConfigurationError, DatasetError, DataValidationError, ReconciliationError,
)
from demandiq.evaluation import holdout
from demandiq.forecasting import future
from demandiq.forecasting.future import forecast_future, running_totals
from demandiq.forecasting.quantiles import LEVELS, NAMES, TOTAL_POOLS, from_errors
from demandiq.inventory.classes import abc_classes, classify, combine
from demandiq.inventory.pipeline import analyze_inventory, calculate, compare_coverage
from demandiq.inventory.policy import (
    Demand, days_of_cover, normal_safety_stock, order_quantity, safety_stock, whole_units,
)
from demandiq.inventory.stock import load_stock, simulate_stock, write_sample
from tests.test_backtest import SALES, configure
from tests.test_holdout import finished, prepared  # noqa: F401  (fixtures)

LAST = SALES["date"].max()


def make_totals(forecasts, horizon=28, **columns):
    """Totals over 1 to `horizon` days for products with a constant daily forecast."""
    rows = [
        {"product_id": name, "category": "C", "volume": "low", "days": days,
         "forecast": daily * days, **columns}
        for name, daily in forecasts.items() for days in range(1, horizon + 1)]
    return pd.DataFrame(rows)


def make_past(errors, horizon=28, daily=1.0):
    """Past totals of a one-unit forecast whose scaled errors are the given ones on every day."""
    return pd.concat([pd.DataFrame({
        "category": "C", "volume": "low", "days": days, "forecast": daily * days,
        "units_sold": daily * days + np.sqrt(daily * days) * np.asarray(errors, dtype=float)})
        for days in range(1, horizon + 1)], ignore_index=True)


# 401 evenly spaced errors from -1 to 3: the 0.95 quantile is 2.8 and the 0.5 quantile is 1.
ERRORS = np.linspace(-1, 3, 401)


@pytest.fixture
def demand():
    return Demand(make_totals({"FAST": 9.0, "SLOW": 0.25, "NONE": 0.0}), make_past(ERRORS))


# Reorder point and safety stock


def test_reorder_point_by_hand(demand):
    # Products are in alphabetical order: FAST, NONE, SLOW.
    assert demand.products.tolist() == ["FAST", "NONE", "SLOW"]
    assert demand.expected(4).tolist() == [36, 0, 1]
    # FAST over 4 days: 36 + sqrt(36) x 2.8. SLOW: 1 + sqrt(1) x 2.8.
    # NONE: errors are scaled as for a tenth of a unit a day, so sqrt(0.4) x 2.8.
    point = demand.quantile(4, 0.95)
    assert point == pytest.approx([52.8, 2.8 * math.sqrt(0.4), 3.8])
    assert safety_stock(point, demand.expected(4)) == pytest.approx(
        [16.8, 2.8 * math.sqrt(0.4), 2.8])
    assert whole_units(point).tolist() == [53, 2, 4]
    assert whole_units([3.0000000001, 0, 2.1]).tolist() == [3, 0, 3]


def test_reorder_point_is_not_the_sum_of_daily_quantiles(demand):
    fast = 0
    daily = 4 * demand.quantile(1, 0.95)[fast]
    assert daily == pytest.approx(4 * (9 + 3 * 2.8))
    assert demand.quantile(4, 0.95)[fast] < 0.8 * daily


def test_safety_stock_is_never_negative():
    # Skewed errors: the median lies below the forecast.
    errors = np.r_[np.full(300, -0.5), np.full(100, 1.5)]
    demand = Demand(make_totals({"A": 1.0}), make_past(errors))
    point = demand.quantile(4, 0.5)
    assert point[0] == pytest.approx(4 - 2 * 0.5) and point[0] < demand.expected(4)[0]
    assert safety_stock(point, demand.expected(4)).tolist() == [0]
    # A quantile below zero units becomes zero.
    low = Demand(make_totals({"A": 0.1}), make_past(np.full(400, -3.0)))
    assert low.quantile(5, 0.95).tolist() == [0]


def test_higher_service_and_longer_periods_never_lower_the_reorder_point():
    random = np.random.default_rng(0)
    past = pd.concat([make_past(random.gamma(1, 1, 250) - 1, 1).assign(
        days=days, forecast=days, units_sold=lambda rows, days=days: np.maximum(
            days + np.sqrt(days) * (random.gamma(1, 1, len(rows)) - 1), 0))
        for days in range(1, 29)])
    demand = Demand(make_totals({"A": 0.05, "B": 1.0, "C": 12.0}), past)
    single = np.array([demand.single_quantile(days, 0.95) for days in range(1, 29)])
    assert (np.diff(single, axis=0) < 0).any()  # Chance alone would make some shorter.
    levels = [demand.quantile(14, level) for level in np.linspace(0.5, 0.99, 50)]
    assert (np.diff(levels, axis=0) >= 0).all()
    periods = np.array([demand.quantile(days, 0.95) for days in range(1, 29)])
    assert (np.diff(periods, axis=0) >= 0).all() and (periods >= 0).all()
    assert (np.diff([demand.expected(days) for days in range(29)], axis=0) >= 0).all()
    stock = np.array([1.0, 10.0, 100.0])
    risks = np.array([demand.risk(days, stock) for days in range(29)])
    assert (np.diff(risks, axis=0) >= 0).all() and (risks[0] == 0).all()


def test_periods_beyond_the_forecast_are_refused(demand):
    assert len(demand.quantile(28, 0.95)) == 3
    for days in (29, -1):
        with pytest.raises(DataValidationError, match="from 1 to 28 days"):
            demand.quantile(days, 0.95)


def test_distribution_equals_the_forecast_quantiles():
    """The same errors must give the quantiles that the frozen method gives, with its fallbacks."""
    random = np.random.default_rng(4)
    count = 900
    past = pd.concat([pd.DataFrame({
        "category": random.choice(["C", "D"], count, p=[0.8, 0.2]),
        "volume": random.choice(["low", "high"], count), "days": days,
        "forecast": random.gamma(2, days, count), "units_sold": random.poisson(2 * days, count)})
        for days in (1, 2, 3)], ignore_index=True)
    totals = pd.concat([make_totals({"A": 2.0, "B": 0.01}, 3),
                        make_totals({"E": 5.0}, 3).assign(category="D", volume="high")])
    demand = Demand(totals, past)
    rows = totals[totals["days"] == 3].set_index("product_id").loc[demand.products].reset_index()
    expected, groups, _ = from_errors(rows, past, TOTAL_POOLS)
    assert groups["pooled_by"].nunique() == 2  # D has too few errors of its own.
    found = np.column_stack([demand.single_quantile(3, level) for level in LEVELS])
    np.testing.assert_allclose(found, expected[NAMES].to_numpy())


def test_normal_formula_by_hand():
    # 1.644854 x 2 x sqrt(9)
    assert normal_safety_stock([2.0, 0.0], 9, 0.95) == pytest.approx([9.869122, 0], abs=1e-5)
    assert normal_safety_stock([2.0], 9, 0.5) == pytest.approx([0], abs=1e-12)


# Order quantity, cover and risk


def test_order_quantity_by_hand():
    # 10 a day is 3,650 a year. sqrt(2 x 3650 x 4 / (0.2 x 7.3)) = sqrt(20000).
    quantity = order_quantity([10, 0, 0, 10, 10], [7.3, 7.3, np.nan, np.nan, 0], 4, 0.2)
    assert quantity[0] == pytest.approx(141.421356)
    assert quantity[1] == quantity[2] == 0
    assert np.isnan(quantity[3:]).all()
    # At this quantity, a year's ordering cost equals a year's holding cost.
    assert 3650 / quantity[0] * 4 == pytest.approx(quantity[0] / 2 * 0.2 * 7.3)
    for other in (quantity[0] * 0.9, quantity[0] * 1.1):
        assert 3650 / other * 4 + other / 2 * 1.46 > 2 * quantity[0] / 2 * 1.46


def test_days_of_cover_by_hand():
    cover = days_of_cover([10, 0, 5, 0], [2.5, 2.5, 0, 0])
    assert cover[:2].tolist() == [4, 0]
    assert np.isnan(cover[2:]).all()


def test_stockout_risk_by_hand(demand):
    # FAST over 4 days with 42 units: demand is above 42 when the scaled error is above
    # (42 - 36) / 6 = 1, the middle of the errors: 200 of 401.
    risk = demand.risk(4, [42.005, 0, 1000])
    assert risk[0] == pytest.approx(200 / 401)
    # No expected demand and no stock: any error above zero means demand, 300 of 401.
    assert risk[1] == pytest.approx(300 / 401)
    assert risk[2] == 0
    assert np.isnan(demand.risk(4, [np.nan, 1, 1])[0])
    assert demand.risk(0, [0, 0, 0]).tolist() == [0, 0, 0]


def test_risk_at_the_reorder_point_matches_the_service_level(demand):
    for level in (0.5, 0.8, 0.95, 0.99):
        risk = demand.risk(14, demand.quantile(14, level))
        assert (risk <= 1 - level + 0.005).all() and (risk >= 1 - level - 0.005).all()


# All figures of a product together


def product_table(**changes):
    table = pd.DataFrame({
        "category": "C", "volume": "low", "department": "D", "price": [10.0, np.nan, 2.0],
        "daily_std": [3.0, 0.0, 0.5], "revenue": [1.0, 0.0, 1.0],
    }, index=pd.Index(["FAST", "NONE", "SLOW"], name="product_id"))
    return table.assign(**changes)


def make_stock(**units):
    return pd.DataFrame.from_dict(
        units, orient="index", columns=["on_hand", "on_order"]).assign(source="actual")


def test_product_figures_by_hand(demand):
    assumptions = Assumptions(lead_time_days=1, review_period_days=3, service_level=0.95,
                              ordering_cost=5, holding_rate=0.25, unit_cost_share=0.7)
    stock = make_stock(FAST=(40, 10), SLOW=(20, 0))
    table = calculate(product_table(), demand, stock, assumptions).set_index("product_id")
    fast = table.loc["FAST"]
    assert fast["lead_time_demand"] == 9 and fast["protection_demand"] == 36
    assert fast["reorder_point_units"] == 53
    assert fast["safety_stock"] == pytest.approx(16.8)
    assert fast["normal_safety_stock"] == pytest.approx(1.644854 * 3 * 2, abs=1e-4)
    assert fast["assumed_unit_cost"] == 7
    # sqrt(2 x 9 x 365 x 5 / (0.25 x 7)) = 137.0088
    assert fast["order_quantity"] == pytest.approx(137.0088, abs=1e-4)
    assert fast["order_quantity_units"] == 137
    assert fast["stock_position"] == 50
    assert fast["status"] == "at or below reorder point"
    assert fast["days_of_cover_on_hand"] == pytest.approx(40 / 9)
    # One day with 40 on hand: (40 - 9) / 3 is above every error. Four days with 50:
    # errors above 14 / 6 = 2.333, the largest 67 of 401.
    assert fast["stockout_risk_lead_time"] == 0
    assert fast["stockout_risk_protection"] == pytest.approx(67 / 401)

    slow = table.loc["SLOW"]
    # 28 days: 7 + sqrt(7) x 2.8 = 14.4, so 15 units; 20 in stock leave 5 too many.
    assert slow["horizon_demand_limit"] == 15 and slow["overstock_units"] == 5
    assert slow["overstock_value"] == pytest.approx(5 * 1.4)
    assert slow["status"] == "overstock"

    none = table.loc["NONE"]
    assert none["order_quantity"] == 0 and none["order_quantity_note"] == "no demand"
    assert none["status"] == "no stock record"
    assert np.isnan(none["stockout_risk_protection"]) and np.isnan(none["overstock_units"])


def test_missing_price_and_empty_shelf(demand):
    table = calculate(
        product_table(price=[np.nan, 1.0, 0.0]), demand,
        make_stock(FAST=(0, 500), SLOW=(4, 1), NONE=(0, 0)), Assumptions()).set_index("product_id")
    assert table.loc[["FAST", "SLOW"], "order_quantity"].isna().all()
    assert table.loc[["FAST", "SLOW"], "order_quantity_units"].isna().all()
    assert table.loc["FAST", "order_quantity_note"] == "no price"
    assert table.loc["FAST", "status"] == "out of stock"  # Whatever is on order.
    assert np.isnan(table.loc["NONE", "days_of_cover_on_hand"])


def test_a_negative_figure_is_an_error(demand):
    with pytest.raises(ReconciliationError, match="negative"):
        calculate(product_table(), demand, make_stock(FAST=(-1, 0)), Assumptions())


# ABC and XYZ


def test_abc_by_hand():
    # Shares 50, 30, 15, 5 and 0%. What lies above decides: 0, 50, 80, 95 and 100%.
    revenue = pd.Series({"e": 0.0, "c": 15.0, "a": 50.0, "d": 5.0, "b": 30.0})
    assert abc_classes(revenue).to_dict() == {"a": "A", "b": "A", "c": "B", "d": "C", "e": "C"}
    # One dominant product is A, although it alone exceeds 80%.
    assert abc_classes(pd.Series({"a": 99.0, "b": 1.0})).tolist() == ["A", "C"]
    assert abc_classes(pd.Series({"a": 0.0, "b": 0.0})).tolist() == ["C", "C"]


def make_sales(**weeks):
    """Daily rows of products whose weekly units are given, ending on 2030-12-29."""
    end = pd.Timestamp("2030-12-29")
    frames = []
    for name, units in weeks.items():
        days = np.repeat(np.asarray(units, dtype=float) / 7, 7)
        frames.append(pd.DataFrame({
            "date": pd.date_range(end=end, periods=len(days)), "product_id": name,
            "units_sold": days, "price": 2.0, "is_listed": True}))
    return pd.concat(frames, ignore_index=True), end


def test_xyz_new_and_unsold_products():
    sales, end = make_sales(
        steady=[70] * 52, swinging=[35, 105] * 10, rare=[0, 0, 0, 280] * 5, new=[7] * 12,
        unsold=[0] * 52, old=[700] * 30 + [7] * 52)
    # Not yet on sale: these zeros are not demand.
    before = pd.DataFrame({
        "date": pd.date_range(end=end - pd.Timedelta(days=84), periods=100), "product_id": "new",
        "units_sold": 0.0, "price": np.nan, "is_listed": False})
    table = classify(pd.concat([sales, before]), end)
    assert table["xyz"].to_dict() == {
        "steady": "X", "swinging": "Y", "rare": "Z", "new": "New", "unsold": "No sales", "old": "X"}
    # 35 and 105, ten times each: mean 70, sample deviation 35 x sqrt(20 / 19).
    assert table.loc["swinging", "variation"] == pytest.approx(0.5 * math.sqrt(20 / 19))
    assert table.loc["old", "weeks"] == 52 and table.loc["old", "units"] == pytest.approx(364)
    assert table.loc["new", "weeks"] == 12
    assert table.loc["unsold", "abc"] == "C" and np.isnan(table.loc["unsold", "variation"])

    combined = combine(table)
    assert len(combined) == 15 and combined["products"].sum() == 6
    assert combined["share_of_revenue"].sum() == pytest.approx(1)
    assert combined["revenue"].sum() == pytest.approx(2 * (3640 + 1400 + 1400 + 84 + 364))


# Stock files


DATE = pd.Timestamp("2030-01-31")
ROW = "S1,A,2030-01-31,5,0,actual"


@pytest.fixture
def stock_file(tmp_path):
    def write(*rows, header="store_id,product_id,stock_date,on_hand,on_order,source"):
        path = tmp_path / "stock.csv"
        path.write_text("\n".join([header, *rows]) + "\n")
        return path
    return write


def test_stock_is_read_for_one_store(stock_file):
    path = stock_file(ROW, "S1,B,2030-01-31,0,12,actual", "S2,A,2030-01-31,99,0,simulated")
    stock = load_stock(path, "S1", pd.Series(["A", "B", "C"]), DATE)
    assert stock[["on_hand", "on_order"]].to_numpy().tolist() == [[5, 0], [0, 12]]


@pytest.mark.parametrize("rows, message", [
    (["S1,A,2030-01-31,-5,0,actual"], "on_hand is negative"),
    (["S1,A,2030-01-31,5,-1,actual"], "on_order is negative"),
    (["S1,A,2030-01-31,2.5,0,actual"], "on_hand is not a whole number"),
    (["S1,A,2030-01-31,many,0,actual"], "on_hand is not a whole number"),
    (["S1,A,2030-01-31,,0,actual"], "on_hand is missing"),
    (["S1,A,31/01/2030,5,0,actual"], "stock_date is not a real date"),
    (["S1,A,2030-01-30,5,0,actual"], "stock_date other than 2030-01-31"),
    (["S1,A,2030-01-31,5,0,guess"], "source is not one of actual, simulated"),
    ([ROW, ROW], "repeated exactly"),
    ([ROW, "S1,A,2030-01-31,6,0,actual"], "different values"),
    (["S1,X,2030-01-31,5,0,actual"], "without a forecast: X"),
    (["S2,A,2030-01-31,5,0,actual"], "no rows for store S1"),
    ([ROW, "S1,B,2030-01-31,5,0,simulated"], "mixes actual and simulated"),
    ([], "no data rows"),
])
def test_bad_stock_files(stock_file, rows, message):
    with pytest.raises(DatasetError, match=message):
        load_stock(stock_file(*rows), "S1", pd.Series(["A", "B"]), DATE)


def test_missing_stock_column_and_file(stock_file, tmp_path):
    path = stock_file("S1,A,2030-01-31,5", header="store_id,product_id,stock_date,on_hand")
    with pytest.raises(DatasetError, match="on_order"):
        load_stock(path, "S1", pd.Series(["A"]), DATE)
    with pytest.raises(DatasetError, match="sample-stock"):
        load_stock(tmp_path / "none.csv", "S1", pd.Series(["A"]), DATE)


def test_simulated_stock_is_labelled_valid_and_never_replaces_actual_stock(tmp_path, stock_file):
    daily = pd.Series(np.linspace(0, 20, 200), index=[f"P{i:03}" for i in range(200)])
    stock = simulate_stock(daily, "S1", DATE)
    pd.testing.assert_frame_equal(stock, simulate_stock(daily, "S1", DATE))
    assert set(stock["source"]) == {"simulated"}
    assert (stock[["on_hand", "on_order"]] >= 0).all(axis=None)
    assert (stock["on_hand"] == 0).any() and (stock["on_order"] > 0).any()
    path = tmp_path / "sample" / "stock.csv"
    for _ in range(2):  # Simulated stock may be replaced.
        write_sample(path, stock)
    assert len(load_stock(path, "S1", daily.index.to_series(), DATE)) == 200
    actual = stock_file(ROW)
    with pytest.raises(DatasetError, match="not simulated data"):
        write_sample(actual, stock)
    assert ROW in actual.read_text()


# Configuration


def test_assumptions_have_defaults_and_can_be_set(monkeypatch):
    settings = load_settings()
    assert settings.assumptions == Assumptions() and settings.assumptions.protection_days == 14
    monkeypatch.setenv("DEMANDIQ_LEAD_TIME_DAYS", "0")
    monkeypatch.setenv("DEMANDIQ_SERVICE_LEVEL", "0.9")
    monkeypatch.setenv("DEMANDIQ_STOCK_PATH", "somewhere/stock.csv")
    settings = load_settings()
    assert settings.assumptions.protection_days == 7
    assert settings.assumptions.service_level == 0.9
    assert settings.stock_path.is_absolute()


@pytest.mark.parametrize("name, value", [
    ("LEAD_TIME_DAYS", "-1"), ("LEAD_TIME_DAYS", "2.5"), ("REVIEW_PERIOD_DAYS", "weekly"),
    ("SERVICE_LEVEL", "95"), ("SERVICE_LEVEL", "1"), ("SERVICE_LEVEL", "0.3"),
    ("SERVICE_LEVEL", "nan"), ("ORDERING_COST", "0"), ("ORDERING_COST", "inf"),
    ("HOLDING_RATE", "-0.1"), ("UNIT_COST_SHARE", "1.5"), ("UNIT_COST_SHARE", "x"),
])
def test_bad_assumptions(monkeypatch, name, value):
    monkeypatch.setenv(f"DEMANDIQ_{name}", value)
    with pytest.raises(ConfigurationError, match=f"DEMANDIQ_{name} must be"):
        load_settings()


def test_protection_period_needs_a_day(monkeypatch):
    monkeypatch.setenv("DEMANDIQ_LEAD_TIME_DAYS", "0")
    monkeypatch.setenv("DEMANDIQ_REVIEW_PERIOD_DAYS", "0")
    with pytest.raises(ConfigurationError, match="at least 1 day"):
        load_settings()


# Forecast after the data, and the whole command


def write_raw(directory, extra_days=28, price=lambda dates: 3.0):
    """The parts of the M5 files that describe the days after the synthetic sales."""
    dates = pd.date_range(LAST - pd.Timedelta(days=6), LAST + pd.Timedelta(days=extra_days))
    week = (np.arange(len(dates)) // 7 + 100).astype(str)
    raw = directory / "raw" / "m5"
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": week,
        "d": [f"d_{i}" for i in range(len(dates))],
        "event_name_1": ["Fair" if i == 10 else None for i in range(len(dates))],
        "event_type_1": ["Cultural" if i == 10 else None for i in range(len(dates))],
        "event_name_2": None, "event_type_2": None,
        "snap_CA": (np.arange(len(dates)) % 2)}).to_csv(raw / "calendar.csv", index=False)
    products = SALES["product_id"].astype(str).unique()
    pd.DataFrame([
        ("S1", product, code, price(product)) for product in products
        for code in dict.fromkeys(week)],
        columns=["store_id", "item_id", "wm_yr_wk", "sell_price"],
    ).dropna().to_csv(raw / "sell_prices.csv", index=False)


@pytest.fixture(scope="module")
def ready(finished, tmp_path_factory):  # noqa: F811
    """A finished final evaluation, the future calendar and prices, simulated stock and results."""
    directory = shutil.copytree(finished, tmp_path_factory.mktemp("ready") / "data")
    write_raw(directory)
    with pytest.MonkeyPatch.context() as patch:
        settings = configure(patch, directory)
        patch.setenv("DEMANDIQ_M5_STORES", "S1")
        assert main(["sample-stock"]) == 0
        analyze_inventory(settings, "S1")
    return directory


@pytest.fixture
def copied(ready, tmp_path, monkeypatch):
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    return configure(monkeypatch, shutil.copytree(ready, tmp_path / "data"))


def test_forecast_uses_all_sales_and_the_frozen_settings(ready):
    folder = ready / "forecasts" / "m5_S1" / "future"
    frozen = json.loads(
        (ready / "backtests" / "m5_S1" / "holdout" / "frozen.json").read_text())
    for week in "1234":
        record = json.loads((folder / "weekly" / f"week_{week}" / "window.json").read_text())
        assert record["training_end"] == f"{LAST:%Y-%m-%d}"
        assert record["settings"] == frozen["lightgbm_weekly"][week]
    daily = pd.read_parquet(folder / "daily_quantiles.parquet")
    assert set(daily["date"]) == set(pd.date_range(LAST + pd.Timedelta(days=1), periods=28))
    assert "units_sold" not in daily and daily["forecast"].ge(0).all()
    # The errors now include the final test period, the sixth window.
    record = json.loads((folder / "window.json").read_text())
    assert len(record["error_windows"]) == 6
    past = pd.read_parquet(folder / "past_totals.parquet")
    assert past["last_date"].max() == LAST


def test_totals_are_sums_of_daily_rows(ready):
    folder = ready / "forecasts" / "m5_S1" / "future"
    daily = pd.read_parquet(folder / "daily_quantiles.parquet")
    total = pd.read_parquet(folder / "total_quantiles.parquet")
    assert sorted(total["days"].unique()) == list(range(1, 29))
    for days in (1, 5, 28):
        expected = daily[daily["day"] <= days].groupby("product_id")["forecast"].sum()
        found = total[total["days"] == days].set_index("product_id")["forecast"]
        np.testing.assert_allclose(found.loc[expected.index], expected)
    past = pd.read_parquet(folder / "past_totals.parquet")
    window = past[(past["window"] == past["window"].max()) & (past["days"] == 28)]
    sold = SALES[SALES["date"] > LAST - pd.Timedelta(days=28)].groupby("product_id")["units_sold"].sum()
    assert window.set_index("product_id")["units_sold"].to_dict() == sold.to_dict()


def test_running_totals_by_hand():
    rows = pd.DataFrame({
        "store_id": "S", "product_id": ["A", "A", "B", "A"], "window": "w", "category": "C",
        "volume": "low", "day": [2, 1, 1, 3], "forecast": [2.0, 1.0, 5.0, 3.0],
        "units_sold": [0.0, 4.0, 1.0, 1.0], "last_date": LAST})
    totals = running_totals(rows)
    assert totals[["product_id", "days", "forecast", "units_sold"]].to_numpy().tolist() == [
        ["A", 1, 1, 4], ["A", 2, 3, 4], ["A", 3, 6, 5], ["B", 1, 5, 1]]


def test_command_repeats_results_without_training(copied, ready, monkeypatch, capsys):
    monkeypatch.setattr(holdout, "run_week", lambda *args: pytest.fail("trained again"))
    monkeypatch.setattr(future, "make_forecast", lambda *args: pytest.fail("forecast again"))
    assert main(["inventory"]) == 0
    output = capsys.readouterr().out
    for text in ("ASSUMPTIONS, not in the M5 data", "SIMULATED STOCK, not real",
                 "Sales are not demand", "not orders to place"):
        assert text in output
    first, second = (path / "inventory" / "m5_S1" for path in (ready, copied.data_dir))
    names = {path.name for path in first.iterdir()}
    assert {"products.csv", "abc_xyz.csv", "assumptions.csv", "summary.md", "report.html",
            "safety_stock_comparison.csv", "safety_stock_coverage.csv", "stock_status.csv"} == names
    for name in names - {"report.html"}:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_every_output_states_the_assumptions(ready):
    folder = ready / "inventory" / "m5_S1"
    for name in ("products", "safety_stock_comparison", "safety_stock_coverage", "stock_status"):
        table = pd.read_csv(folder / f"{name}.csv")
        assert set(table["assumed_lead_time_days"]) == {7}
        assert set(table["assumed_service_level"]) == {0.95}
    products = pd.read_csv(folder / "products.csv")
    assert len(products) == SALES["product_id"].nunique()
    assert set(products["stock_source"]) == {"simulated"}
    page = (folder / "report.html").read_text(encoding="utf-8")
    assert "(simulated stock)" in page and "ASSUMPTIONS" in page


def test_protection_beyond_the_horizon_is_refused_before_training(copied, monkeypatch, capsys):
    monkeypatch.setattr(future, "make_forecast", lambda *args: pytest.fail("forecast again"))
    monkeypatch.setenv("DEMANDIQ_LEAD_TIME_DAYS", "22")
    assert main(["inventory"]) == 1
    error = capsys.readouterr().err
    assert "cover 29 days" in error and "add up to 1 to 28 days" in error
    monkeypatch.setenv("DEMANDIQ_LEAD_TIME_DAYS", "21")
    assert main(["inventory"]) == 0


def test_missing_inputs_name_the_command(copied, capsys):
    stock = copied.data_dir / "raw" / "inventory" / "stock_S1.csv"
    stock.rename(stock.with_suffix(".old"))
    assert main(["inventory"]) == 1
    assert "sample-stock" in capsys.readouterr().err
    stock.with_suffix(".old").rename(stock)
    shutil.rmtree(copied.backtests_dir / "m5_S1" / "holdout")
    assert main(["inventory"]) == 1
    assert "evaluate-holdout" in capsys.readouterr().err


def test_calendar_must_cover_the_forecast(copied, capsys):
    write_raw(copied.data_dir, extra_days=20)
    assert main(["inventory"]) == 1
    assert "covers 20 of the 28 days" in capsys.readouterr().err


def test_missing_future_prices_use_the_latest_price(copied):
    write_raw(copied.data_dir, price=lambda product: np.nan if product == "P00" else 3.0)
    forecast = forecast_future(copied, "S1")
    assert forecast["record"]["prices_carried_forward"] == 1
    assert forecast["daily_quantiles"]["forecast"].notna().all()


def test_other_datasets_are_refused(monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATASET", "rossmann")
    assert main(["inventory"]) == 1
    assert "rossmann does not support" in capsys.readouterr().err


def test_coverage_uses_earlier_windows_and_leaves_out_the_test_period(ready):
    folder = ready / "forecasts" / "m5_S1" / "future"
    forecast = {"past_totals": pd.read_parquet(folder / "past_totals.parquet"),
                "record": json.loads((folder / "window.json").read_text())}
    sales = SALES.astype({"product_id": str})
    table = compare_coverage(forecast, sales, Assumptions())
    everything = table[table["volume"] == "all"]
    assert everything["periods"].tolist() == [4 * SALES["product_id"].nunique()] * 2
    # Other sales in the final test period change nothing.
    changed = forecast["past_totals"].copy()
    last = changed["window"] == forecast["record"]["error_windows"][-1]
    changed.loc[last, "units_sold"] = 1e6
    pd.testing.assert_frame_equal(
        table, compare_coverage({**forecast, "past_totals": changed}, sales, Assumptions()))
