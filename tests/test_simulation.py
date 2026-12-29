import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import Assumptions
from demandiq.errors import DataValidationError, ReconciliationError
from demandiq.forecasting import future
from demandiq.inventory.pipeline import prepare
from demandiq.inventory.planning import PROPOSED, replay_case, run_proposed
from demandiq.inventory.simulation import match_level, measure, sample_demand, simulate
from tests.test_backtest import SALES
from tests.test_holdout import finished, prepared  # noqa: F401  (fixtures)
from tests.test_inventory import copied, make_past, make_totals, ready  # noqa: F401  (fixtures)


def one(values):
    return np.array(values)[None, None, :]


def test_every_day_by_hand():
    # Lead time 2, review every 3 days: orders in the evenings of days 0 and 3 arrive on 3 and 6.
    result = simulate(
        one([4, 3, 5, 2, 9, 1]), [5.0], [4.0], lambda day, position: np.full((1, 1), 7.0 if day else 6.0),
        lead_time=2, review_period=3, keep_log=True)
    log = {name: [float(day[name][0, 0]) for day in result.log] for name in result.log[0]}
    assert log["ordered"] == [6, 0, 0, 7, 0, 0, 0]
    # The 4 units on order at the start and the 6 ordered on day 0 arrive together.
    assert log["arrived"] == [0, 0, 0, 10, 0, 0, 7]
    assert log["sold"] == [0, 4, 1, 5, 2, 3, 1]
    assert log["stock"] == [5, 1, 0, 5, 3, 0, 6]
    assert log["outstanding"] == [10, 10, 10, 7, 7, 7, 0]
    assert result.demand[0, 0] == 24 and result.lost[0, 0] == 2 + 6
    assert result.empty_days[0, 0] == 2 and result.stock_days[0, 0] == 15
    assert result.orders[0, 0] == 2 and result.units_ordered[0, 0] == 13


def test_costs_by_hand():
    result = simulate(
        one([4, 3, 5, 2, 9, 1]), [5.0], [4.0], lambda day, position: np.full((1, 1), 7.0 if day else 6.0),
        lead_time=2, review_period=3)
    row = measure(result, [10.0], Assumptions(ordering_cost=5, holding_rate=0.365, unit_cost_share=0.7)).iloc[0]
    assert row["fill_rate"] == pytest.approx(16 / 24)
    assert row["stockout_days"] == pytest.approx(2 / 6)
    assert row["average_stock"] == pytest.approx(2.5)
    # 15 unit-days at 7 x 0.365 / 365, two orders at 5, eight lost units at 3.
    assert row["holding_cost"] == pytest.approx(0.105)
    assert row["ordering_cost"] == 10 and row["lost_margin"] == pytest.approx(24)
    assert row["total_cost"] == pytest.approx(34.105)


def test_units_balance_every_day():
    random = np.random.default_rng(5)
    demand = random.poisson(3, (4, 20, 60))
    start, coming = random.integers(0, 30, 20).astype(float), random.integers(0, 9, 20).astype(float)
    result = simulate(demand, start, coming, lambda day, position: np.where(position < 25, 12.0, 0.0),
                      lead_time=4, review_period=3, keep_log=True)
    stock, outstanding = np.broadcast_to(start, (4, 20)), np.broadcast_to(coming, (4, 20))
    for number, day in enumerate(result.log):
        np.testing.assert_array_equal(day["stock"], stock + day["arrived"] - day["sold"])
        np.testing.assert_array_equal(
            day["outstanding"], outstanding + day["ordered"] - day["arrived"])
        np.testing.assert_array_equal(
            day["sold"], np.minimum(day["demand"], stock + day["arrived"]))
        assert min(day[name].min() for name in day) >= 0
        if number > 4:
            before = result.log[number - 5]["ordered"] + (coming if number == 5 else 0)
            np.testing.assert_array_equal(day["arrived"], before)
        stock, outstanding = day["stock"], day["outstanding"]
    assert result.lost.sum() > 0


@pytest.mark.parametrize(("lead_time", "first"), [(0, 1), (1, 2), (7, 8)])
def test_lead_time(lead_time, first):
    # An order in the evening of day 0 can be sold after the lead time, from the morning after.
    result = simulate(one([1] * 10), [0.0], [0.0], lambda day, position: np.full((1, 1), 50.0 * (day == 0)),
                      lead_time, 1, keep_log=True)
    sold = [day["sold"][0, 0] for day in result.log]
    assert sold.index(1) == first


def test_skipped_days_are_not_scored():
    demand = one([2, 2, 2, 2])
    none = simulate(demand, [5.0], [0.0], lambda day, position: np.zeros((1, 1)), 1, 1, skip=2)
    assert (none.days, none.demand[0, 0], none.lost[0, 0], none.stock_days[0, 0]) == (2, 4, 3, 0)


@pytest.mark.parametrize("units", [-1.0, 0.5, np.nan])
def test_impossible_orders_are_refused(units):
    with pytest.raises(ReconciliationError, match="negative or fractional"):
        simulate(one([1, 1]), [5.0], [0.0], lambda day, position: np.full((1, 1), units), 1, 1)


def test_bad_input_is_refused():
    def nothing(day, position):
        return np.zeros((1, 1))
    for demand, stock, coming in ((one([-1]), 1.0, 0.0), (one([1]), -1.0, 0.0), (one([1]), 1.0, -1.0)):
        with pytest.raises(DataValidationError, match="negative"):
            simulate(demand, [stock], [coming], nothing, 1, 1)
    with pytest.raises(DataValidationError, match="skip"):
        simulate(one([1]), [1.0], [0.0], nothing, 1, 1, skip=1)


def past_with(errors):
    """Past totals of six products whose errors stay the same through a period."""
    return make_past(errors, 28).assign(
        window="w", product_id=lambda rows: rows.groupby("days").cumcount().astype(str))


def test_demand_without_errors_equals_the_forecast():
    totals = make_totals({"A": 2.0, "B": 0.25, "C": 0.0})
    demand = sample_demand(totals, past_with(np.zeros(6)), 40, 56, seed=1)
    assert demand.shape == (40, 3, 56) and (demand[:, 0] == 2).all() and (demand[:, 2] == 0).all()
    # Whole units at a quarter a day: exactly 7 in 28 days, from a random start.
    assert set(demand[:, 1].sum(axis=1)) == {14} and demand[:, 1].max() == 1


def test_demand_keeps_errors_together_and_repeats_with_the_seed():
    totals, past = make_totals({"A": 9.0}), past_with(np.array([-1.0, 0, 0, 0, 0, 2.0]))
    demand = sample_demand(totals, past, 400, 28, seed=1)
    # Totals over 28 days are 252 + sqrt(252) x error. Errors of single days would mix.
    seen = np.unique(demand.sum(axis=2))
    allowed = 252 + np.sqrt(252) * np.array([-1, 0, 2])
    assert np.abs(seen[:, None] - allowed).min(axis=1).max() <= 1
    np.testing.assert_array_equal(demand, sample_demand(totals, past, 400, 28, seed=1))
    assert (demand != sample_demand(totals, past, 400, 28, seed=2)).any()
    more = sample_demand(totals, past, 400, 28, seed=1, factor=1.2)
    assert np.abs(more.sum(axis=2) - 1.2 * demand.sum(axis=2)).max() <= 2.2


def test_match_level():
    assert match_level(lambda level: level * 10, 55, 2) == pytest.approx(5.5, rel=0.003)


# On a finished store


def test_replay_uses_only_what_was_known(copied):  # noqa: F811
    data = prepare(copied, "S1")
    case = replay_case(data, copied)
    windows = data["forecast"]["record"]["error_windows"]
    assert [stage.name for stage in case.stages] == windows[1:-1]
    dates = pd.date_range(windows[1], periods=case.demand.shape[2])
    assert dates[-1] < pd.Timestamp(windows[-1])
    real = SALES[SALES["date"].isin(dates)].groupby("product_id")["units_sold"].sum()
    np.testing.assert_array_equal(case.demand[0].sum(axis=1), real.loc[case.products])

    # Changing the last window and everything after it does not change earlier decisions.
    first = run_proposed(case, copied.assumptions)
    change = dates[-28]
    past, sales = data["forecast"]["past_totals"].copy(), data["sales"].copy()
    past.loc[past["window"] >= windows[-2], "units_sold"] = 1e6
    sales["units_sold"] = sales["units_sold"].astype("float64")
    sales.loc[sales["date"] >= change, "units_sold"] = 500.0
    other = replay_case(
        {**data, "sales": sales, "forecast": {**data["forecast"], "past_totals": past}}, copied)
    for before, after in zip(case.stages, other.stages):
        np.testing.assert_array_equal(before.recent_daily, after.recent_daily)
        np.testing.assert_array_equal(
            before.demand.quantile(14, 0.95), after.demand.quantile(14, 0.95))
    assert first.orders.sum() > 0


def test_commands_repeat_their_results(copied, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(future, "make_forecast", lambda *args: pytest.fail("forecast again"))
    monkeypatch.setenv("DEMANDIQ_SIMULATION_RUNS", "5")
    monkeypatch.setenv("DEMANDIQ_SIMULATION_DAYS", "40")
    folder = copied.data_dir / "inventory" / "m5_S1"
    names = {"recommend": "recommendations", "simulate": "simulation", "scenarios": "scenarios"}
    saved = {}
    for turn in range(2):
        for command, name in names.items():
            assert main([command]) == 0
            output = capsys.readouterr().out
            for text in ("ASSUMPTIONS, not in the M5 data", "SIMULATED STOCK, not real",
                         "never savings of a real business"):
                assert text in output
            files = {path.name: path.read_bytes() for path in (folder / name).iterdir()
                     if path.name != "report.html"}
            assert (folder / name / "report.html").exists()
            assert saved.setdefault(command, files) == files
    table = pd.read_csv(folder / "recommendations" / "recommendations.csv")
    assert (table["order_units"] % 6 == 0).all() and table["reason"].notna().all()
    comparison = pd.read_csv(folder / "simulation" / "comparison.csv")
    assert len(comparison) == 6 and comparison["fill_rate"].between(0, 1).all()
    ranges = comparison[comparison["demand"] == "simulated demand"]
    assert (ranges["fill_rate_low"] <= ranges["fill_rate_high"]).all()
    # The windows of the replay add up to the comparison, apart from their weights.
    periods = pd.read_csv(folder / "simulation" / "replay_periods.csv")[f"{PROPOSED}: fill rate"]
    replayed = comparison.set_index(["demand", "policy"]).loc[("replayed sales", PROPOSED), "fill_rate"]
    assert periods.min() - 1e-9 <= replayed <= periods.max() + 1e-9
    scenarios = pd.read_csv(folder / "scenarios" / "scenarios.csv")
    assert scenarios["scenario"].nunique() == 10 and scenarios.groupby("scenario").size().eq(2).all()


def test_a_budget_is_never_exceeded(copied, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("DEMANDIQ_ORDER_BUDGET", "300")
    assert main(["recommend"]) == 0
    assert "Budget 300" in capsys.readouterr().out
    folder = copied.data_dir / "inventory" / "m5_S1" / "recommendations"
    table = pd.read_csv(folder / "recommendations.csv")
    assert 0 < table.loc[table["decision"] == "order", "order_cost"].sum() <= 300
    left = pd.read_csv(folder / "left_out.csv")
    assert len(left) == (table["decision"] == "left out by budget").sum() > 0


def test_selling_period_beyond_the_forecast_is_refused(monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_SELLING_PERIOD_DAYS", "29")
    assert main(["recommend"]) == 1
    assert "DEMANDIQ_SELLING_PERIOD_DAYS must not exceed the 28" in capsys.readouterr().err


def test_other_datasets_are_refused(monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATASET", "rossmann")
    for command in ("recommend", "simulate", "scenarios"):
        assert main([command]) == 1
        assert "rossmann does not support" in capsys.readouterr().err
