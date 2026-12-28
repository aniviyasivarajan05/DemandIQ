import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.errors import DataValidationError
from demandiq.evaluation import quantile_backtest
from demandiq.evaluation.metrics import pinball_loss, score_quantiles
from demandiq.evaluation.quantile_backtest import (
    ERRORS, HISTORY, backtest_quantiles, daily_rows, evaluate, recommend, run_windows, select_past,
    total_rows,
)
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting.ml_pipeline import train_store
from demandiq.forecasting.pipeline import forecast_store
from demandiq.forecasting.quantiles import (
    DAILY_POOLS, LEVELS, NAMES, TOTAL_POOLS, correct, from_errors, from_history,
)
from demandiq.forecasting.run import Series
from tests.test_backtest import SALES, configure
from tests.test_ml import SMALL

START = pd.Timestamp("2024-01-01")


def make_case(products=12, windows=4, history=100, seed=0):
    """Sales and backtest windows of a made-up model that forecasts each product's true mean."""
    random = np.random.default_rng(seed)
    days = history + 28 * windows
    dates = pd.date_range(START, periods=days)
    rates = np.linspace(0.2, 12, products)
    names = [f"P{number:02d}" for number in range(products)]
    sales = pd.concat([
        pd.DataFrame({"date": dates, "store_id": "S1", "product_id": name, "price": 1.0,
                      "units_sold": random.poisson(rate, days).astype(float), "is_listed": True})
        for name, rate in zip(names, rates)], ignore_index=True)
    groups = pd.DataFrame({
        "store_id": "S1", "product_id": names, "category": ["C1", "C2"] * (products // 2),
        "volume": pd.cut(range(products), 3, labels=["low", "medium", "high"]).astype(str)})
    results = []
    for number in range(windows):
        origin = dates[history + 28 * number - 1]
        ahead = pd.date_range(origin + pd.Timedelta(days=1), periods=28)
        forecasts = pd.concat([
            pd.DataFrame({"store_id": "S1", "product_id": name, "date": ahead, "model": "m",
                          "forecast": rate}) for name, rate in zip(names, rates)])
        results.append({"window": f"{ahead[0]:%Y-%m-%d}", "origin": f"{origin:%Y-%m-%d}",
                        "forecasts": forecasts, "groups": groups})
    return results, sales


def test_pinball_loss_matches_hand_calculation():
    # Three units too low at 0.9 costs 0.9 * 3; two units too high costs 0.1 * 2.
    assert pinball_loss([10, 5, 4], [7, 7, 4], 0.9) == pytest.approx([2.7, 0.2, 0])
    assert pinball_loss([10], [7], 0.1) == pytest.approx([0.3])


def test_coverage_and_width_match_hand_calculation():
    rows = pd.DataFrame({
        "units_sold": [0, 2, 5, 9], "q25": [0, 3, 1, 2], "q75": [2, 4, 5, 8]}, dtype="float64")
    result = score_quantiles(rows, {"q25": 0.25, "q75": 0.75}, {50: ("q25", "q75")})
    assert result["coverage_50"] == 0.5  # 0 and 5 are on an end, which counts; 2 and 9 are out.
    assert result["width_50"] == (2 + 1 + 4 + 6) / 4
    assert result["pinball_q25"] == pytest.approx((0 + 0.75 + 0.25 * 4 + 0.25 * 7) / 4)
    assert result["pinball_q75"] == pytest.approx((0.25 * 2 + 0.25 * 2 + 0 + 0.75) / 4)
    assert result["pinball"] == pytest.approx((result["pinball_q25"] + result["pinball_q75"]) / 2)
    assert (result["below_q25"], result["at_or_below_q25"]) == (0.25, 0.5)
    assert (result["below_q75"], result["at_or_below_q75"]) == (0.5, 0.75)


def test_quantiles_from_errors_match_hand_calculation():
    # Forecast 4 and errors -2 to 2, so the scaled errors are -1 to 1 in even steps.
    past = pd.DataFrame({"forecast": 4.0, "days": 1, "units_sold": np.linspace(2, 6, 401),
                         "category": "FOODS", "volume": "high", "week": "week 1"})
    target = pd.DataFrame({"forecast": [9.0, 0.0], "days": 1, "category": "FOODS",
                           "volume": "high", "week": "week 1"})
    values, groups, corrections = from_errors(target, past, DAILY_POOLS)
    # The 0.05 quantile of the scaled errors is -0.9 and the error size at forecast 9 is 3.
    expected = [9 + 3 * (2 * level - 1) for level in LEVELS]
    np.testing.assert_allclose(values.iloc[0], expected)
    # A zero forecast uses the error size of 0.1 units a day, and is cut off at zero.
    np.testing.assert_allclose(
        values.iloc[1], [max(0, 0.1**0.5 * (2 * level - 1)) for level in LEVELS], atol=1e-12)
    assert corrections == {"rows": 2, "rows_raised_to_zero": 1, "rows_with_crossing": 0}
    assert groups["pooled_by"].tolist() == ["category and volume and week"]


def test_corrections_are_applied_and_counted():
    fixed, counts = correct(np.array([[-1.0, 2, 1], [0, 1, 2]]))
    assert fixed.tolist() == [[0, 2, 2], [0, 1, 2]]
    assert counts == {"rows": 2, "rows_raised_to_zero": 1, "rows_with_crossing": 1}


def errors(count, value, **columns):
    """Past forecasts of 1 unit that were all too low by `value` units."""
    return pd.DataFrame({"forecast": 1.0, "days": 1, "units_sold": 1.0 + value,
                         "category": "FOODS", **columns}, index=range(count))


@pytest.mark.parametrize("pools, column, value", [
    (DAILY_POOLS, "week", "week 1"), (TOTAL_POOLS, "days", 7)])
def test_errors_are_grouped_by_category(pools, column, value):
    group = {"volume": "low", column: value}
    past = pd.concat([
        errors(200, 5, category="FOODS", **group), errors(200, 1, category="HOUSEHOLD", **group),
        errors(199, 3, category="HOBBIES", **group),
    ], ignore_index=True)
    target = pd.DataFrame({"forecast": 1.0, "category": ["HOUSEHOLD", "FOODS", "HOBBIES"], "days": 1,
                           **group}, index=range(3))
    values, groups, _ = from_errors(target, past, pools)
    # Each category gets its own errors, in the row order of the target.
    np.testing.assert_allclose(values.loc[0], 2)
    np.testing.assert_allclose(values.loc[1], 6)
    # One error too few, so HOBBIES uses the errors of all categories with the same volume.
    assert values.loc[2, "q05"] == 2 and values.loc[2, "q95"] == 6
    used = groups.set_index("category")[["pooled_by", "errors"]].T.to_dict("list")
    assert used == {"FOODS": [f"category and volume and {column}", 200],
                    "HOUSEHOLD": [f"category and volume and {column}", 200],
                    "HOBBIES": [f"volume and {column}", 599]}


def test_small_groups_use_wider_ones():
    past = pd.concat([
        errors(200, 1, volume="low", week="week 1"), errors(10, 2, volume="low", week="week 2"),
        errors(5, 3, volume="high", week="week 1"),
    ], ignore_index=True)
    target = pd.DataFrame({"forecast": 1.0, "days": 1, "category": "FOODS",
                           "volume": ["low", "low", "high"],
                           "week": ["week 1", "week 2", "week 1"]})
    _, groups, _ = from_errors(target, past, DAILY_POOLS)
    used = groups.set_index(["volume", "week"])[["pooled_by", "errors"]].T.to_dict("list")
    assert used == {("low", "week 1"): ["category and volume and week", 200],
                    ("low", "week 2"): ["volume", 210], ("high", "week 1"): ["all errors", 215]}

    # Totals only ever use errors of totals over the same number of days, even if few.
    past = pd.concat([errors(300, 1, volume="low").assign(days=7),
                      errors(4, 5, volume="low").assign(days=28)], ignore_index=True)
    target = pd.DataFrame({"forecast": 1.0, "days": [28], "category": ["FOODS"], "volume": ["high"]})
    _, groups, _ = from_errors(target, past, TOTAL_POOLS)
    assert groups[["pooled_by", "errors"]].values.tolist() == [["days", 4]]
    with pytest.raises(DataValidationError, match="No past forecast errors"):
        from_errors(target.assign(days=14), past, TOTAL_POOLS)


def test_recent_sales_quantiles_match_hand_calculation():
    item = Series("S1", "P1", np.array([100.0] * 10 + list(range(101))))
    row = from_history([item], recent=101).iloc[0]
    assert row[NAMES].tolist() == pytest.approx([100 * level for level in LEVELS])
    # Totals of three days ending on the last three days: 291, 294 and 297.
    totals = from_history([item], days=3, recent=3).iloc[0]
    assert totals["q50"] == 97 + 98 + 99
    assert totals["q25"] == pytest.approx((291 + 294) / 2)
    # Four known days cannot fill a week, so their mean of 2.5 is scaled up.
    assert from_history([Series("S1", "P1", np.array([1.0, 2, 3, 4]))], days=7)["q50"][0] == 17.5


def test_totals_add_forecasts_and_sales_of_the_first_days():
    results, sales = make_case(products=6, windows=1)
    daily = daily_rows(results[0], sales, "m")
    totals = total_rows(daily)
    assert sorted(totals["days"].unique()) == [7, 14, 28]
    row = totals[(totals["product_id"] == "P03") & (totals["days"] == 14)].iloc[0]
    first = sales[(sales["product_id"] == "P03")].iloc[100:114]
    assert row["units_sold"] == first["units_sold"].sum()
    assert row["last_date"] == first["date"].iloc[-1]
    assert row["forecast"] == pytest.approx(14 * daily[daily["product_id"] == "P03"]["forecast"].iloc[0])
    assert daily.groupby("week")["day"].agg(["min", "max"]).values.tolist() == [
        [1, 7], [8, 14], [15, 21], [22, 28]]


def test_total_quantiles_come_from_errors_in_totals():
    results, sales = make_case(products=30, windows=3)
    tables, _ = run_windows(results, sales, "m")
    rows = tables["total"][tables["total"]["method"] == ERRORS]
    target = rows[(rows["window"] == results[1]["window"]) & (rows["days"] == 28)]
    past = total_rows(daily_rows(results[0], sales, "m"))
    past = past[past["days"] == 28]
    errors = (past["units_sold"] - past["forecast"]) / np.sqrt(np.maximum(past["forecast"], 2.8))
    expected = target["forecast"] + np.sqrt(
        np.maximum(target["forecast"], 2.8)) * np.quantile(errors, 0.95)
    np.testing.assert_allclose(target["q95"], expected)

    # Independent days partly cancel out, so adding up daily quantiles would be far too wide.
    daily = tables["daily"]
    daily = daily[(daily["method"] == ERRORS) & (daily["window"] == results[1]["window"])]
    added = daily.groupby("product_id")[["q05", "q95"]].sum()
    assert (target["q95"] - target["q05"]).sum() < 0.5 * (added["q95"] - added["q05"]).sum()


def test_quantiles_are_ordered_and_not_negative():
    results, sales = make_case()
    tables, corrections = run_windows(results, sales, "m")
    for kind in ("daily", "total"):
        values = tables[kind][NAMES].to_numpy()
        assert np.isfinite(values).all() and (values >= 0).all()
        assert (np.diff(values, axis=1) >= 0).all()
        assert set(tables[kind]["method"]) == {ERRORS, HISTORY}
    assert corrections["rows_with_crossing"].sum() == 0
    assert corrections["rows_raised_to_zero"].sum() > 0


@pytest.mark.parametrize("number", [1, 2, 3])
def test_later_sales_and_errors_are_not_used(number):
    results, sales = make_case()
    original, _ = run_windows(results, sales, "m")
    window, origin = results[number]["window"], pd.Timestamp(results[number]["origin"])

    def quantiles(tables):
        return [tables[kind].loc[tables[kind]["window"] == window, NAMES] for kind in ("daily", "total")]

    changed = sales.assign(units_sold=sales["units_sold"].where(sales["date"] <= origin, 5000))
    for before, after in zip(quantiles(original), quantiles(run_windows(results, changed, "m")[0])):
        pd.testing.assert_frame_equal(before, after, check_exact=True)
    # Sales on the forecast origin are known and used.
    known = sales.assign(units_sold=sales["units_sold"].where(sales["date"] != origin, 5000))
    assert not quantiles(original)[0].equals(quantiles(run_windows(results, known, "m")[0])[0])

    until = original["error_groups"].set_index("window")["errors_until"]
    assert (until[window] <= origin).all()
    assert results[0]["window"] not in set(original["daily"]["window"])


def test_errors_after_the_origin_are_refused():
    results, sales = make_case(windows=3)
    frames = [daily_rows(result, sales, "m") for result in results]
    with pytest.raises(DataValidationError, match="after the forecast origin"):
        select_past(frames, 2, pd.Timestamp(results[1]["origin"]))


def test_calibration_is_close_to_target_for_well_behaved_sales():
    """With many units a day, the error method should reach its targets."""
    results, sales = make_case(products=30, windows=4)
    tables, _ = run_windows(results, sales, "m")
    tables = {kind: table[table["volume"] == "high"] for kind, table in tables.items()
              if kind in ("daily", "total")}
    metrics = evaluate(tables)["metrics"]
    row = metrics[(metrics["kind"] == "daily") & (metrics["grouping"] == "overall")
                  & (metrics["method"] == ERRORS)].iloc[0]
    assert row["coverage_80"] == pytest.approx(0.8, abs=0.05)
    assert row["coverage_90"] == pytest.approx(0.9, abs=0.04)


@pytest.mark.parametrize(
    "losses, coverage, expected",
    [((1.0, 1.1), (0.7, 0.9), ERRORS), ((1.0, 1.005), (0.7, 0.9), HISTORY),
     ((1.2, 1.0), (0.9, 0.7), HISTORY)],
)
def test_recommendation_follows_the_rule(losses, coverage, expected):
    metrics = pd.DataFrame({
        "kind": "daily", "grouping": "overall", "method": [ERRORS, HISTORY], "pinball": losses,
        "coverage_50": 0.5, "coverage_80": 0.8, "coverage_90": coverage})
    assert recommend(metrics, "daily")[0] == expected


def test_command_uses_the_default_model_and_is_reproducible(tmp_path, monkeypatch, capsys):
    settings = configure(monkeypatch, tmp_path)
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    settings.processed_dir.mkdir()
    SALES.to_parquet(settings.processed_dir / "m5_S1.parquet")
    build_store_features(settings, "S1")
    forecast_store(settings, "S1")
    train_store(settings, "S1", SMALL)
    seen, original = [], quantile_backtest.run_windows
    monkeypatch.setattr(
        quantile_backtest, "run_windows",
        lambda results, sales, model: seen.append(model) or original(results, sales, model))
    directory, _ = backtest_quantiles(settings, "S1")
    names = ["daily_quantiles.parquet", "total_quantiles.parquet", "metrics.csv", "summary.txt",
             "calibration.csv", "error_groups.csv", "corrections.csv", "report.html"]
    first = {name: (directory / name).read_bytes() for name in names}
    rows = pd.read_parquet(directory / "daily_quantiles.parquet")
    assert rows["window"].nunique() == 4
    assert rows["date"].max() < SALES["date"].max() - pd.Timedelta(days=27)
    assert main(["forecast-quantiles"]) == 0
    assert "recommendation" in capsys.readouterr().out
    assert seen == ["blend_50_50"] * 2
    for name in names[:-1]:  # The page holds random chart identifiers.
        assert (directory / name).read_bytes() == first[name]
