import math

import numpy as np
import pandas as pd
import pytest

from demandiq.config import Assumptions, load_settings
from demandiq.errors import ConfigurationError
from demandiq.inventory.orders import (
    RULES, Limits, choose_orders, exact_orders, fixed_cover_units, highest_benefit, make_limits,
    newsvendor, order_benefit, order_units,
)
from demandiq.inventory.pipeline import calculate
from demandiq.inventory.planning import make_recommendations
from demandiq.inventory.policy import Demand
from tests.test_inventory import ERRORS, demand, make_past, make_stock, make_totals  # noqa: F401


def decide(position, point, quantity, most, pack=6, smallest=6):
    result = order_units(np.array([float(position)]), Limits(
        np.array([float(point)]), np.array([float(quantity)]), np.array([float(most)]), pack, smallest))
    return (result["units"][0], RULES[result["rule"][0]],
            bool(result["above_limit"][0]), bool(result["below_point"][0]))


@pytest.mark.parametrize(("case", "expected"), [
    # position, reorder point, EOQ, cover limit, pack, smallest order
    ((21, 20, 30, 100), (0, "none", False, False)),
    ((20, 20, 30, 100), (30, "EOQ", False, False)),  # At the point, an order is due.
    ((10, 20, 31, 100), (36, "EOQ", False, False)),  # Rounded up to 6 packs.
    ((0, 40, 15, 100), (42, "reorder point gap", False, False)),
    ((10, 20, 500, 100), (90, "cover limit", False, False)),
    ((10, 20, 500, 99), (84, "cover limit", False, False)),  # 89 units of room: 14 packs, not 15.
    ((10, 20, 50, 61), (48, "EOQ", False, False)),  # 54 would exceed the 51 units of room.
    ((0, 40, 15, 30), (30, "cover limit", False, True)),  # The point stays out of reach.
    ((2, 3, 4, 5), (6, "pack size", True, False)),
    ((2, 3, 4, 50, 6, 24), (24, "minimum order", False, False)),
    ((2, 3, 4, 20, 6, 24), (24, "minimum order", True, False)),
    ((10, 20, 30, 10), (0, "cover limit", False, True)),  # No room at all.
    ((0, 0, 0, 0), (0, "none", False, False)),  # No demand.
    ((0, 20, math.nan, 100), (24, "reorder point gap", False, False)),  # No price, so no EOQ.
    ((math.nan, 20, 30, 100), (0, "none", False, False)),  # No stock record.
])
def test_order_rules_by_hand(case, expected):
    assert decide(*case) == expected


def test_orders_keep_every_rule_on_many_products():
    random = np.random.default_rng(3)
    size = 5_000
    limits = Limits(random.integers(0, 80, size).astype(float), random.gamma(1, 60, size),
                    random.integers(0, 150, size).astype(float), 6, 12)
    position = random.integers(0, 120, size).astype(float)
    result = order_units(position, limits)
    units, room = result["units"], limits.most_units - position
    assert (units >= 0).all() and (units % 6 == 0).all()
    assert ((units == 0) | (units >= 12)).all()
    np.testing.assert_array_equal(result["above_limit"], (units > 0) & (units > room))
    # Only the smallest order may exceed the limit.
    assert (units[result["above_limit"]] == 12).all()
    assert (units[position > limits.reorder_point] == 0).all()


def test_food_has_a_shorter_limit_and_the_minimum_is_whole_packs():
    table = pd.DataFrame({
        "category": ["FOODS", "HOBBIES"], "daily_demand": 0.5, "reorder_point_units": 3.0,
        "order_quantity": 1.0})
    limits = make_limits(table, Assumptions(
        pack_size=6, minimum_order=8, cover_limit_days=84, cover_limit_days_food=41))
    assert limits.most_units.tolist() == [20, 42]
    assert limits.smallest == 12


def test_fixed_cover_by_hand():
    limits = Limits(None, None, None, 6, 12)
    units = fixed_cover_units(np.array([10.0, 27, 28, 50]), np.array([28.0] * 4), limits)
    assert units.tolist() == [18, 12, 0, 0]


def test_expected_shortage_by_hand(demand):  # noqa: F811
    # FAST over 4 days: 36 + 6 x error. The mean shortage follows from the errors directly.
    stock = np.array([42.0, 0.0, 1.0])
    expected = np.maximum(36 + 6 * np.asarray(ERRORS) - 42, 0).mean()
    found = demand.shortage(4, stock)
    assert found[0] == pytest.approx(expected)
    several = demand.shortage(4, np.stack([stock, stock + 5]))
    assert several[0] == pytest.approx(found) and (several[1] <= several[0]).all()
    assert demand.shortage(0, stock).tolist() == [0, 0, 0]


def certain(**daily):
    """Demand that is known exactly."""
    return Demand(make_totals(daily), make_past(np.zeros(400)))


def test_benefit_leaves_out_sales_lost_before_delivery():
    known = certain(A=10.0)
    assumptions = Assumptions(lead_time_days=2, review_period_days=3)
    # 50 units are needed in 5 days. Of the 45 missing ones, 15 are lost before delivery.
    assert order_benefit(known, assumptions, np.array([5.0]), np.array([100.0])) == pytest.approx([30])
    assert order_benefit(known, assumptions, np.array([5.0]), np.array([10.0])) == pytest.approx([10])
    assert order_benefit(known, assumptions, np.array([50.0]), np.array([10.0])) == pytest.approx([0])


def test_budget_by_hand():
    # Rates 3, 2.5 and 2: the first two cost 30, and the third no longer fits.
    benefit, cost = np.array([30.0, 50, 40]), np.array([10.0, 20, 20])
    assert choose_orders(benefit, cost, 35)[0].tolist() == [True, True, False]
    assert choose_orders(benefit, cost, 40)[0].tolist() == [True, True, False]
    # The exact choice skips the best rate, which the quick one does not see.
    assert exact_orders(benefit, cost, 40).tolist() == [False, True, True]
    assert choose_orders(benefit, cost, 0)[0].tolist() == [False] * 3
    # One large order is worth more than the small one with the better rate.
    assert choose_orders(np.array([2.0, 90]), np.array([1.0, 100]), 100)[0].tolist() == [False, True]
    # Orders without benefit or known cost are not chosen.
    assert choose_orders(np.array([0.0, 5]), np.array([1.0, 0]), 100)[0].tolist() == [False, False]


def test_budget_choice_against_the_exact_solution():
    random = np.random.default_rng(1)
    shares = []
    for _ in range(300):
        size = random.integers(2, 11)
        benefit, cost = random.gamma(1, 10, size), random.integers(1, 50, size).astype(float)
        budget = float(random.integers(1, int(cost.sum()) + 1))
        chosen, best = choose_orders(benefit, cost, budget)[0], exact_orders(benefit, cost, budget)
        assert cost[chosen].sum() <= budget and cost[best].sum() <= budget
        value, most = benefit[chosen].sum(), benefit[best].sum()
        assert most / 2 - 1e-9 <= value <= most + 1e-9 <= highest_benefit(benefit, cost, budget) + 2e-9
        if most:
            shares.append(value / most)
    assert np.mean(shares) > 0.95


def test_exact_solution_is_only_for_small_examples():
    with pytest.raises(ValueError, match="16 orders"):
        exact_orders(np.ones(17), np.ones(17), 5)


def test_newsvendor_by_hand():
    # Demand 1 to 400 units with equal chances, in one day: 1 + (error + 1), scaled by 1.
    errors = np.arange(400.0)
    known = Demand(make_totals({"A": 1.0}), make_past(errors))
    table = pd.DataFrame({"product_id": ["A"], "price": [10.0]}, index=["A"])
    assumptions = Assumptions(unit_cost_share=0.6, salvage_share=0.5, selling_period_days=1)
    row = newsvendor(table, known, assumptions).iloc[0]
    # One too few loses 10 - 6, one too many 6 - 3: 4 / 7.
    assert (row["assumed_cost_of_one_too_few"], row["assumed_cost_of_one_too_many"]) == (4, 3)
    assert row["critical_ratio"] == pytest.approx(4 / 7)
    # No other quantity has a higher expected profit, by trying all of them.
    sold = np.minimum(errors[None] + 1, np.arange(401)[:, None]).mean(axis=1)
    profit = 4 * sold - 3 * (np.arange(401) - sold)
    assert profit[int(row["units"])] == pytest.approx(profit.max(), abs=0.01)
    unsold = row["units"] - sold[int(row["units"])]
    assert row["expected_unsold_units"] == pytest.approx(unsold)
    assert row["expected_unmet_units"] == pytest.approx((errors + 1).mean() - sold[int(row["units"])])


def test_newsvendor_without_margin_or_price():
    known = certain(A=5.0, B=5.0)
    table = pd.DataFrame({"product_id": ["A", "B"], "price": [10.0, np.nan]}, index=["A", "B"])
    result = newsvendor(table, known, Assumptions(unit_cost_share=1.0))
    assert result["units"].iloc[0] == 0 and np.isnan(result["units"].iloc[1])
    assert newsvendor(table, known, Assumptions())["units"].iloc[0] == 35


def recommend(stock, assumptions, **daily):
    known = certain(**daily)
    inputs = pd.DataFrame({
        "category": "FOODS", "volume": "low", "department": "D", "price": 10.0, "daily_std": 0.0,
        "abc": "A", "xyz": "X"}, index=known.products)
    table = make_recommendations(calculate(inputs, known, stock, assumptions), known, assumptions)
    return table.set_index("product_id")


def test_recommendations_explain_themselves():
    assumptions = Assumptions(cover_limit_days_food=14, ordering_cost=5)
    table = recommend(
        make_stock(LOW=(10, 5), FULL=(500, 0), TINY=(0, 0)), assumptions,
        LOW=10.0, FULL=10.0, TINY=0.25, UNKNOWN=1.0)
    assert table["decision"].to_dict() == {
        "FULL": "no order", "LOW": "order", "TINY": "order", "UNKNOWN": "no stock record"}
    low = table.loc["LOW"]
    # 140 units are the reorder point and the limit. 125 fit, so 20 packs, which stay below the point.
    assert (low["order_units"], low["order_packs"], low["decided_by"]) == (120, 20, "cover limit")
    assert low["order_cost"] == 120 * 7 + 5
    assert "15 units on hand and on order" in low["reason"] and "120 units" in low["reason"]
    assert "below the reorder point" in low["conflict"]
    # 0.25 a day allow 3 units, and the smallest order has 6.
    assert table.loc["TINY", "above_limit"] and "exceeds the cover limit of 3" in table.loc["TINY", "conflict"]
    assert table.loc["FULL", "order_units"] == 0 and "above the reorder point" in table.loc["FULL", "reason"]


def test_recommendations_within_a_budget():
    stock = make_stock(A=(0, 0), B=(0, 0))
    free = recommend(stock, Assumptions(), A=1.0, B=2.0)
    budget = float(free["order_cost"].max())
    table = recommend(stock, Assumptions(order_budget=budget), A=1.0, B=2.0)
    assert sorted(table["decision"]) == ["left out by budget", "order"]
    assert table.loc[table["decision"] == "order", "order_cost"].sum() <= budget
    left = table[table["decision"] == "left out by budget"].iloc[0]
    assert left["order_units"] > 0 and "Left out" in left["reason"]


@pytest.mark.parametrize(("name", "value"), [
    ("PACK_SIZE", "0"), ("PACK_SIZE", "2.5"), ("MINIMUM_ORDER", "-1"), ("COVER_LIMIT_DAYS", "x"),
    ("COVER_LIMIT_DAYS_FOOD", "0"), ("ORDER_BUDGET", "-5"), ("ORDER_BUDGET", "nan"),
    ("SALVAGE_SHARE", "1"), ("SELLING_PERIOD_DAYS", "0"), ("FIXED_COVER_WEEKS", "0"),
    ("SIMULATION_RUNS", "1"), ("SIMULATION_DAYS", "0")])
def test_bad_settings_are_refused(monkeypatch, name, value):
    monkeypatch.setenv(f"DEMANDIQ_{name}", value)
    with pytest.raises(ConfigurationError, match=f"DEMANDIQ_{name}"):
        load_settings()


def test_budget_setting(monkeypatch):
    assert load_settings().assumptions.order_budget is None
    monkeypatch.setenv("DEMANDIQ_ORDER_BUDGET", "0")
    assert load_settings().assumptions.order_budget == 0
