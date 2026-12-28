import json
import shutil

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.errors import DatasetError
from demandiq.evaluation import holdout, lstm_backtest
from demandiq.evaluation.holdout import MODELS, evaluate_holdout, hide_sales, holdout_window
from demandiq.evaluation.lstm_backtest import backtest_lstm
from demandiq.evaluation.quantile_backtest import backtest_quantiles
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting.ml_pipeline import train_store
from demandiq.forecasting.pipeline import forecast_store
from tests.test_backtest import SALES, configure
from tests.test_lstm import SMALL_OPTIONS
from tests.test_ml import SMALL

WINDOW = holdout_window(SALES["date"].max(), 28)
FORECASTS = ("forecasts.parquet", "daily_quantiles.parquet", "total_quantiles.parquet")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """Finished backtests, before the final evaluation."""
    directory = tmp_path_factory.mktemp("prepared")
    with pytest.MonkeyPatch.context() as patch:
        settings = configure(patch, directory)
        patch.setattr(lstm_backtest, "OPTIONS", SMALL_OPTIONS[:1])
        patch.setattr(lstm_backtest, "MAX_EPOCHS", 2)
        settings.processed_dir.mkdir()
        SALES.to_parquet(settings.processed_dir / "m5_S1.parquet")
        build_store_features(settings, "S1")
        forecast_store(settings, "S1")
        train_store(settings, "S1", SMALL)
        backtest_lstm(settings, "S1")
        backtest_quantiles(settings, "S1")
    return directory


@pytest.fixture(scope="module")
def finished(prepared, tmp_path_factory):
    directory = shutil.copytree(prepared, tmp_path_factory.mktemp("finished") / "data")
    with pytest.MonkeyPatch.context() as patch:
        evaluate_holdout(configure(patch, directory), "S1")
    return directory


@pytest.fixture
def copied(finished, tmp_path, monkeypatch):
    return configure(monkeypatch, shutil.copytree(finished, tmp_path / "data"))


def results_of(directory):
    return directory / "backtests" / "m5_S1" / "holdout"


def test_dates_are_the_reserved_period():
    window = holdout_window(pd.Timestamp("2016-05-22"), 28)
    assert [f"{date:%Y-%m-%d}" for date in (window.origin, window.start, window.end)] == [
        "2016-04-24", "2016-04-25", "2016-05-22"]


def test_models_train_up_to_the_day_before_and_forecast_every_day(finished):
    folder = results_of(finished)
    records = [json.loads(path.read_text()) for path in folder.glob("*/**/window.json")]
    assert len(records) == 5  # Four weeks of LightGBM and the LSTM.
    assert {record["training_end"] for record in records} == {f"{WINDOW.origin:%Y-%m-%d}"}
    rows = pd.read_parquet(folder / "forecasts.parquet")
    assert set(rows["model"]) == set(MODELS)
    assert set(rows["forecast_origin"]) == {WINDOW.origin}
    for _, part in rows.groupby("model"):
        assert len(part) == SALES["product_id"].nunique() * 28
        assert set(part["date"]) == set(pd.date_range(WINDOW.start, WINDOW.end))
    wide = rows.pivot(index=["product_id", "date"], columns="model", values="forecast")
    np.testing.assert_allclose(
        wide["blend_50_50"], (wide["lightgbm_weekly"] + wide["moving_average_28"]) / 2)
    assert pd.read_csv(folder / "metrics.csv")["rows"].nunique() == 1


def test_settings_are_the_saved_ones(finished):
    backtests = finished / "backtests" / "m5_S1"
    frozen = json.loads((results_of(finished) / "frozen.json").read_text())
    for week in "1234":
        saved = json.loads(
            (backtests / "weekly" / "rounds" / f"week_{week}" / "window.json").read_text())
        used = json.loads(
            (results_of(finished) / "weekly" / f"week_{week}" / "window.json").read_text())
        assert frozen["lightgbm_weekly"][week] == saved["settings"] == used["settings"]
    trial = json.loads((backtests / "lstm" / "tuning" / "trial_1" / "window.json").read_text())
    used = json.loads((results_of(finished) / "lstm" / "window.json").read_text())
    assert (used["settings"], used["epochs"]) == (trial["settings"], trial["epochs"])


@pytest.mark.parametrize("change", ["huge", "random"])
def test_test_sales_never_reach_training_or_intervals(
        prepared, finished, change, tmp_path, monkeypatch):
    settings = configure(monkeypatch, shutil.copytree(prepared, tmp_path / "data"))
    later = SALES["date"] >= WINDOW.start
    values = 1e6 if change == "huge" else np.random.default_rng(1).poisson(50, len(SALES))
    SALES.assign(units_sold=SALES["units_sold"].mask(later, values)).to_parquet(
        settings.processed_dir / "m5_S1.parquet")
    evaluate_holdout(settings, "S1")
    for name in FORECASTS:
        original = pd.read_parquet(results_of(finished) / name)
        changed = pd.read_parquet(results_of(settings.data_dir) / name)
        if "units_sold" in original:  # The sales that the quantiles are scored with.
            assert not original["units_sold"].equals(changed["units_sold"])
            original, changed = (rows.drop(columns="units_sold") for rows in (original, changed))
        pd.testing.assert_frame_equal(original, changed, check_exact=True)
    first, second = (pd.read_csv(results_of(directory) / "metrics.csv")
                     for directory in (finished, settings.data_dir))
    assert not first["mae"].equals(second["mae"])  # Scoring does see them.


def test_models_refuse_data_with_test_sales():
    hidden = hide_sales(SALES, WINDOW)
    assert hidden.loc[hidden["date"] > WINDOW.origin, "units_sold"].isna().all()
    known = SALES["date"] <= WINDOW.origin
    pd.testing.assert_frame_equal(hidden[known], SALES[known])
    with pytest.raises(ValueError, match="must be removed"):
        holdout.forecast_holdout(SALES, WINDOW, {}, None, None, "")


def test_intervals_use_errors_of_the_five_backtest_windows(finished):
    folder = results_of(finished)
    groups = pd.read_csv(folder / "error_groups.csv", parse_dates=["errors_until"])
    assert set(groups["error_windows"]) == {5}
    assert set(groups["errors_until"]) == {WINDOW.origin}
    # The small store falls back to the errors of all products for totals: 6 in each window.
    assert set(groups.loc[groups["kind"] == "total", "errors"]) == {30}
    for name in FORECASTS[1:]:
        rows = pd.read_parquet(folder / name)
        assert set(rows["window"]) == {WINDOW.name}
        assert (rows["q05"] <= rows["q95"]).all()


def test_second_run_trains_nothing_and_repeats_the_results(finished, copied, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    for name in ("run_week", "run_window"):
        monkeypatch.setattr(holdout, name, lambda *args: pytest.fail("trained again"))
    assert main(["evaluate-holdout"]) == 0
    assert "reserved test period" in capsys.readouterr().out
    first, second = results_of(finished), results_of(copied.data_dir)
    for name in ("comparison.csv", "interval_metrics.csv", *FORECASTS):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_other_settings_are_refused(copied):
    path = copied.backtests_dir / "m5_S1" / "weekly" / "rounds" / "week_2" / "window.json"
    record = json.loads(path.read_text())
    record["settings"]["rounds"] += 1
    path.write_text(json.dumps(record))
    before = (results_of(copied.data_dir) / "metrics.csv").read_bytes()
    with pytest.raises(DatasetError, match="already started with other values of lightgbm_weekly"):
        evaluate_holdout(copied, "S1")
    assert (results_of(copied.data_dir) / "metrics.csv").read_bytes() == before


def test_backtests_are_required(tmp_path, monkeypatch):
    with pytest.raises(DatasetError, match="backtest-lstm"):
        evaluate_holdout(configure(monkeypatch, tmp_path), "S1")
