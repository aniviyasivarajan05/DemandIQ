import json
import shutil

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import FORECAST_MODELS
from demandiq.evaluation import backtest, weekly_backtest
from demandiq.evaluation.backtest import make_windows
from demandiq.evaluation.metrics import score
from demandiq.evaluation.weekly_backtest import (
    BLEND, WeeklyLightGbm, backtest_weekly, recent_revenue, run_week, week_dates,
)
from demandiq.features.build import build_features, feature_columns
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting.ml_pipeline import train_store
from demandiq.forecasting.pipeline import forecast_store
from tests.test_backtest import SALES, configure
from tests.test_features import make_sales
from tests.test_ml import SMALL

WINDOWS = make_windows(SALES["date"].max(), 28)
WEEKS = [1, 2, 3, 4]
SETTINGS = {"objective": "tweedie", "num_leaves": 7, "min_data_in_leaf": 5, "rounds": 10}


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    directory = tmp_path_factory.mktemp("weekly")
    with pytest.MonkeyPatch.context() as patch:
        settings = configure(patch, directory)
        settings.processed_dir.mkdir()
        SALES.to_parquet(settings.processed_dir / "m5_S1.parquet")
        build_store_features(settings, "S1")
        forecast_store(settings, "S1")
        train_store(settings, "S1", SMALL)
        backtest_weekly(settings, "S1")
    return directory


@pytest.fixture
def copied(finished, tmp_path, monkeypatch):
    """A private copy of the finished run that records which weeks are trained again."""
    settings = configure(monkeypatch, shutil.copytree(finished, tmp_path / "data"))
    ran, original = [], weekly_backtest.run_week

    def recorded(features, window, week, *args):
        ran.append((week, window.name))
        return original(features, window, week, *args)

    monkeypatch.setattr(weekly_backtest, "run_week", recorded)
    return settings, ran


def weekly_directory(directory):
    return directory / "backtests" / "m5_S1" / "weekly"


def saved_forecasts(directory):
    folder = weekly_directory(directory) / "windows"
    return {path.relative_to(folder): pd.read_parquet(path)
            for path in sorted(folder.rglob("forecasts.parquet"))}


def test_week_dates_cover_the_window_once():
    window = make_windows(pd.Timestamp("2016-05-22"), 28)[-1]
    dates = [tuple(f"{date:%m-%d}" for date in week_dates(window, week)) for week in WEEKS]
    assert dates == [("03-28", "04-03"), ("04-04", "04-10"), ("04-11", "04-17"), ("04-18", "04-24")]
    # A horizon that is not in whole weeks ends with a shorter week.
    short = make_windows(pd.Timestamp("2016-05-22"), 10)[-1]
    assert list(weekly_backtest.forecast_weeks(10)) == [1, 2]
    assert week_dates(short, 2)[1] == short.end


@pytest.mark.parametrize(
    "week, lags, mean_7, mean_28",
    [
        (1, [373, 366, 359, 345, 16], 370, 359.5), (2, [366, 359, 352, 338, 16], 363, 352.5),
        (3, [359, 352, 345, 331, 16], 356, 345.5), (4, [352, 345, 338, 324, 16], 349, 338.5),
    ],
)
def test_features_of_each_week_match_hand_calculation(week, lags, mean_7, mean_28):
    # Units equal the row number. On row 380 the newest sale week 1 may use is on row 373, and
    # its 7-day window is rows 367 to 373, with mean 370.
    row = build_features(make_sales(range(400)), 7 * week).iloc[380]
    names = [name for name in feature_columns(7 * week) if name.startswith("sales_lag_")]
    assert [row[name] for name in names] == lags
    assert row["sales_mean_7"] == mean_7
    assert row["sales_mean_28"] == mean_28
    assert row["sales_std_7"] == pytest.approx((28 / 6) ** 0.5)
    assert row["sales_zero_share_7"] == 0


@pytest.mark.parametrize("week", WEEKS)
@pytest.mark.parametrize("window", WINDOWS, ids=lambda window: window.name)
def test_sales_from_the_forecast_start_never_change_a_forecast(week, window):
    products = SALES["product_id"].unique()

    def forecast(sales):
        return run_week(build_features(sales, 7 * week), window, week, products, SETTINGS, None)[0]

    original = forecast(SALES)
    random = np.random.default_rng(week)
    for change in ("huge", "random", "one sale"):
        later = SALES["date"] >= window.start
        if change == "one sale":  # The first day of the forecast.
            later = SALES["date"] == window.start
        values = random.poisson(50, len(SALES)) if change == "random" else 1e6
        changed = SALES.assign(units_sold=SALES["units_sold"].where(~later, values))
        pd.testing.assert_frame_equal(original, forecast(changed), check_exact=True)

    # The last sale before the forecast is used, so the test can detect a change.
    known = SALES.assign(
        units_sold=SALES["units_sold"].where(SALES["date"] != window.origin, 1e6))
    assert not original["forecast"].equals(forecast(known)["forecast"])


def test_every_week_trains_before_the_forecast_and_forecasts_its_own_dates(finished):
    folder = weekly_directory(finished) / "windows"
    test_start = SALES["date"].max() - pd.Timedelta(days=27)
    for window in WINDOWS:
        for week in WEEKS:
            part = folder / window.name / f"week_{week}"
            record = json.loads((part / "window.json").read_text())
            assert record["training_end"] == f"{window.origin:%Y-%m-%d}"
            rows = pd.read_parquet(part / "forecasts.parquet")
            assert (rows["date"].min(), rows["date"].max()) == week_dates(window, week)
            assert rows["date"].max() < test_start
            assert set(rows["forecast_origin"]) == {window.origin}


def test_rounds_come_from_the_tuning_window_only(finished):
    saved = json.loads((finished / "models" / "m5_S1" / "run.json").read_text())
    chosen = next(item["settings"] for item in saved["models"] if item["model"] == "lightgbm")
    tuning = WINDOWS[3]
    for week in WEEKS:
        record = json.loads((
            weekly_directory(finished) / "rounds" / f"week_{week}" / "window.json").read_text())
        first, last = week_dates(tuning, week)
        assert record["training_end"] == f"{tuning.origin:%Y-%m-%d}"
        assert (record["tuning_start"], record["tuning_end"]) == (
            f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}")
        # Only the number of rounds may differ from the existing LightGBM settings.
        assert {**record["settings"], "rounds": 0} == {**chosen, "rounds": 0}
        for window in WINDOWS:
            part = weekly_directory(finished) / "windows" / window.name / f"week_{week}"
            assert json.loads((part / "window.json").read_text())["settings"] == record["settings"]


def test_all_models_are_compared_on_identical_rows(finished, monkeypatch):
    captured = []
    original = weekly_backtest.summarize_backtest
    monkeypatch.setattr(
        weekly_backtest, "summarize_backtest",
        lambda results, *args: captured.extend(results) or original(results, *args))
    backtest_weekly(configure(monkeypatch, finished), "S1")
    for result in captured:
        rows = result["forecasts"]
        sets = [frozenset(zip(part["product_id"], part["date"])) for _, part in rows.groupby("model")]
        assert len(sets) == 10 and len(set(sets)) == 1
        wide = rows.pivot(index=["product_id", "date"], columns="model", values="forecast")
        expected = 0.5 * wide[WeeklyLightGbm.name] + 0.5 * wide["moving_average_28"]
        np.testing.assert_allclose(wide[BLEND], expected, rtol=1e-12)
        # The model names accepted in the configuration are the ones that exist.
        assert set(FORECAST_MODELS) == set(rows["model"]) - {"ets", "arima"}
    metrics = pd.read_csv(weekly_directory(finished) / "metrics_by_window.csv")
    assert (metrics.groupby(["scope", "window"])["rows"].nunique() == 1).all()


def test_existing_results_are_reused_and_unchanged(finished):
    base = pd.read_csv(finished / "backtests" / "m5_S1" / "metrics_by_window.csv")
    weekly = pd.read_csv(weekly_directory(finished) / "metrics_by_window.csv")
    kept = weekly[weekly["model"].isin(base["model"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept[base.columns], base)


def test_revenue_counts_the_28_days_before_the_forecast():
    # Price 2 and one unit a day: 28 days of 2, whatever was sold earlier or later.
    units = [100] * 10 + [1] * 28 + [100] * 5
    revenue = recent_revenue(make_sales(units), pd.Timestamp("2024-01-01") + pd.Timedelta(days=37))
    assert revenue["revenue"].tolist() == [56]


def test_revenue_weighted_rmsse():
    rows = pd.DataFrame({
        "store_id": "S1", "product_id": ["A", "B", "C"], "date": pd.Timestamp("2024-01-01"),
        "model": "m", "forecast": [1.0, 3.0, 9.0]})
    actuals = rows.assign(units_sold=0.0)
    scales = rows[["store_id", "product_id"]].assign(
        scale=[1.0, 1.0, np.nan], absolute_scale=1.0, revenue=[30.0, 10.0, 500.0])
    result = score(rows, actuals, scales).iloc[0]
    assert result["rmsse"] == 2  # (1 + 3) / 2; C has no scale.
    assert result["weighted_rmsse"] == 1.5  # (30 * 1 + 10 * 3) / 40
    without = score(rows, actuals, scales.assign(revenue=0.0)).iloc[0]
    assert np.isnan(without["weighted_rmsse"])
    assert "weighted_rmsse" not in score(rows, actuals, scales.drop(columns="revenue"))


def test_finished_weeks_are_reused_and_damaged_ones_repeated(finished, copied):
    settings, ran = copied
    backtest_weekly(settings, "S1")
    assert ran == []
    folder = weekly_directory(settings.data_dir) / "windows"
    changed = folder / WINDOWS[1].name / "week_2" / "forecasts.parquet"
    pd.read_parquet(changed).assign(forecast=0.0).to_parquet(changed)
    (folder / WINDOWS[4].name / "week_3" / "window.json").unlink()  # An interrupted week.
    backtest_weekly(settings, "S1")
    assert ran == [(2, WINDOWS[1].name), (3, WINDOWS[4].name)]
    for path, rows in saved_forecasts(finished).items():
        pd.testing.assert_frame_equal(rows, saved_forecasts(settings.data_dir)[path])


@pytest.mark.parametrize("change", ["settings", "data", "rounds"])
def test_saved_weeks_are_not_mixed_with_other_settings_or_data(copied, change):
    settings, ran = copied
    if change == "settings":
        path = settings.models_dir / "m5_S1" / "run.json"
        saved = json.loads(path.read_text())
        saved["models"][-1]["settings"]["num_leaves"] += 1
        path.write_text(json.dumps(saved))
    elif change == "data":
        SALES.assign(units_sold=SALES["units_sold"] + 1).to_parquet(
            settings.processed_dir / "m5_S1.parquet")
        build_store_features(settings, "S1")
    else:  # Another number of rounds for week 2 only.
        path = weekly_directory(settings.data_dir) / "rounds" / "week_2" / "window.json"
        record = json.loads(path.read_text())
        record["settings"]["rounds"] += 1
        path.write_text(json.dumps(record))
    backtest_weekly(settings, "S1")
    weeks = [2] if change == "rounds" else WEEKS
    assert ran == [(week, window.name) for week in weeks for window in WINDOWS]


def test_command_does_not_rerun_existing_models(copied, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    monkeypatch.setattr(backtest, "run_window", lambda *args: pytest.fail("ran an existing model"))
    assert main(["backtest-weekly"]) == 0
    output = capsys.readouterr().out
    assert BLEND in output and "REVENUE RMSSE" in output
