import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from demandiq.__main__ import main
from demandiq.errors import DatasetError, DataValidationError
from demandiq.evaluation import lstm_backtest
from demandiq.evaluation.backtest import make_windows
from demandiq.evaluation.lstm_backtest import OPTIONS, backtest_lstm
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting.lstm import LstmModel, make_panel, tweedie_loss
from demandiq.forecasting.ml_pipeline import train_store
from demandiq.forecasting.pipeline import forecast_store
from demandiq.forecasting.run import FORECAST_COLUMNS
from tests.test_backtest import SALES, configure
from tests.test_ml import SMALL

SETTINGS = {**OPTIONS[0], "hidden": 8, "lookback": 14, "batch_size": 64, "samples": 256}
SMALL_OPTIONS = (SETTINGS, {**SETTINGS, "hidden": 4})
WINDOWS = make_windows(SALES["date"].max(), 28)
ORIGIN = WINDOWS[3].origin


def late_sales():
    """The shared sales, where P01 is only listed from ten days before the origin of the tests."""
    sales = SALES.copy()
    late = (sales["product_id"] == "P01") & (sales["date"] <= ORIGIN - pd.Timedelta(days=10))
    sales["is_listed"] &= ~late
    sales["price"] = sales["price"].mask(late)
    sales["units_sold"] = sales["units_sold"].mask(late, 0)
    return sales, late


def forecast(sales, epochs=2, settings=SETTINGS):
    panel = make_panel(sales)
    model = LstmModel(settings, 28).fit(panel, ORIGIN, epochs)
    return model, model.predict(panel, ORIGIN)


def test_loss_matches_hand_calculation():
    # Power 1.5, mean 4 and actual 3: 4**0.5 / 0.5 + 3 * 4**-0.5 / 0.5 = 4 + 3.
    loss = tweedie_loss(torch.log(torch.tensor([4.0])), torch.tensor([3.0]), 1.5)
    assert loss.item() == pytest.approx(7)
    means = torch.linspace(0.5, 6, 1101)
    losses = [tweedie_loss(mean.log(), torch.tensor([0.0, 0.0, 6.0]), 1.5).item() for mean in means]
    assert means[int(np.argmin(losses))].item() == pytest.approx(2, abs=0.02)  # The true mean.


def test_output_has_28_finite_days_for_every_listed_product():
    model, frame = forecast(SALES)
    assert list(frame) == FORECAST_COLUMNS
    assert len(frame) == SALES["product_id"].nunique() * 28
    assert set(frame["date"]) == set(pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=28))
    assert np.isfinite(frame["forecast"]).all() and (frame["forecast"] > 0).all()
    assert set(frame["forecast_origin"]) == {ORIGIN} and set(frame["model"]) == {"lstm"}


def test_untrained_model_forecasts_the_recent_level():
    model, frame = forecast(SALES, epochs=0)
    recent = SALES[SALES["date"].between(ORIGIN - pd.Timedelta(days=27), ORIGIN)]
    level = recent.groupby("product_id")["units_sold"].mean()
    history = SALES[SALES["date"] <= ORIGIN].groupby("product_id")["units_sold"].mean()
    # The long-term mean counts as one more day.
    expected = frame["product_id"].map((28 * level + history) / 29)
    np.testing.assert_allclose(frame["forecast"], expected, rtol=1e-5)


@pytest.mark.parametrize("change", ["huge", "one sale"])
def test_sales_after_the_origin_never_change_a_forecast(change):
    first = ORIGIN + pd.Timedelta(days=1)
    later = SALES["date"] == first if change == "one sale" else SALES["date"] >= first
    original_model, original = forecast(SALES)
    changed_model, changed = forecast(SALES.assign(units_sold=SALES["units_sold"].mask(later, 1e6)))
    pd.testing.assert_frame_equal(original, changed, check_exact=True)
    np.testing.assert_array_equal(original_model.learned["scale"], changed_model.learned["scale"])
    # The last sale before the forecast is used, so the test can detect a change.
    known = SALES["units_sold"].mask(SALES["date"] == ORIGIN, 1000)
    assert not original["forecast"].equals(forecast(SALES.assign(units_sold=known))[1]["forecast"])


def test_training_samples_end_before_the_training_end():
    sales, _ = late_sales()
    panel = make_panel(sales).until(ORIGIN)
    rows, ends = LstmModel(SETTINGS, 28).training_samples(panel)
    assert ends.max() + 28 == len(panel.dates) - 1
    starts = panel.listed.argmax(axis=1)
    assert (ends - starts[rows] + 1 >= 28).all()  # Four weeks on sale before each origin.
    assert "P01" not in set(panel.products["product_id"].iloc[rows])


def test_scales_use_only_training_days_on_sale():
    sales, _ = late_sales()
    model, _ = forecast(sales, epochs=0)
    for number, product in enumerate(model.learned["products"]):
        rows = sales[(sales["product_id"] == product) & sales["is_listed"] & (sales["date"] <= ORIGIN)]
        scale = np.sqrt((rows["units_sold"].diff().dropna() ** 2).mean())
        assert model.learned["scale"][number] == pytest.approx(scale)
        assert model.learned["mean"][number] == pytest.approx(rows["units_sold"].mean() / scale)
        assert model.learned["price"][number] == pytest.approx(rows["price"].mean())


def test_values_before_a_product_was_listed_are_ignored():
    sales, late = late_sales()
    _, original = forecast(sales)
    _, changed = forecast(sales.assign(
        units_sold=sales["units_sold"].mask(late, 500), price=sales["price"].mask(late, 99.0)))
    pd.testing.assert_frame_equal(original, changed, check_exact=True)
    # The new product has no training samples but still gets a forecast.
    assert (original["product_id"] == "P01").sum() == 28


def test_products_listed_after_the_origin_are_not_forecast():
    late = (SALES["product_id"] == "P01") & (SALES["date"] <= ORIGIN + pd.Timedelta(days=3))
    sales = SALES.assign(is_listed=~late, price=SALES["price"].mask(late))
    assert "P01" not in set(forecast(sales)[1]["product_id"])


def test_gaps_are_refused():
    with pytest.raises(DataValidationError, match="every day"):
        make_panel(SALES.drop(index=SALES.index[50]))


def test_same_seed_repeats_and_saved_model_gives_the_same_forecast(tmp_path):
    model, first = forecast(SALES)
    _, second = forecast(SALES)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    model.save(tmp_path / "model.pt")
    loaded = LstmModel.load(tmp_path / "model.pt")
    pd.testing.assert_frame_equal(
        first, loaded.predict(make_panel(SALES), ORIGIN), check_exact=True)
    (tmp_path / "model.pt").write_bytes(b"damaged")
    with pytest.raises(DatasetError, match="Cannot load model"):
        LstmModel.load(tmp_path / "model.pt")


def test_training_reduces_the_error_on_a_learnable_pattern():
    # Sales only on Saturdays: the recent level is wrong every day, the weekday explains it all.
    weekend = SALES["date"].dt.day_of_week == 5
    sales = SALES.assign(units_sold=np.where(weekend, 14.0, 0.0))
    _, before = forecast(sales, epochs=0)
    _, after = forecast(sales, epochs=15, settings={**SETTINGS, "learning_rate": 0.01, "decay": 0.95})

    def error(frame):
        return (frame["forecast"] - np.where(frame["date"].dt.day_of_week == 5, 14, 0)).abs().mean()

    assert error(after) < 0.5 * error(before)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    directory = tmp_path_factory.mktemp("lstm")
    with pytest.MonkeyPatch.context() as patch:
        settings = configure(patch, directory)
        patch.setattr(lstm_backtest, "OPTIONS", SMALL_OPTIONS)
        patch.setattr(lstm_backtest, "MAX_EPOCHS", 3)
        settings.processed_dir.mkdir()
        SALES.to_parquet(settings.processed_dir / "m5_S1.parquet")
        build_store_features(settings, "S1")
        forecast_store(settings, "S1")
        train_store(settings, "S1", SMALL)
        backtest_lstm(settings, "S1")
    return directory


@pytest.fixture
def copied(finished, tmp_path, monkeypatch):
    """A private copy of the finished run that records which trials and windows are run again."""
    settings = configure(monkeypatch, shutil.copytree(finished, tmp_path / "data"))
    monkeypatch.setattr(lstm_backtest, "OPTIONS", SMALL_OPTIONS)
    monkeypatch.setattr(lstm_backtest, "MAX_EPOCHS", 3)
    ran = []
    for name in ("run_trial", "run_window"):
        original = getattr(lstm_backtest, name)
        monkeypatch.setattr(lstm_backtest, name, lambda panel, window, *args, name=name,
                            original=original: ran.append((name, window.name))
                            or original(panel, window, *args))
    return settings, ran


def results_of(directory):
    return directory / "backtests" / "m5_S1" / "lstm"


def test_windows_and_tuning_use_the_agreed_dates(finished):
    test_start = SALES["date"].max() - pd.Timedelta(days=27)
    records = [json.loads(path.read_text())
               for path in sorted(results_of(finished).glob("tuning/*/window.json"))]
    assert len(records) == len(SMALL_OPTIONS)
    for record in records:
        assert record["training_end"] == f"{ORIGIN:%Y-%m-%d}"
        assert (record["tuning_start"], record["tuning_end"]) == (
            WINDOWS[3].name, f"{WINDOWS[3].end:%Y-%m-%d}")
        assert record["epochs"] == np.argmin(record["rmsse_by_epoch"]) + 1
    best = min(records, key=lambda record: record["rmsse"])
    for window in WINDOWS:
        folder = results_of(finished) / "windows" / window.name
        record = json.loads((folder / "window.json").read_text())
        assert record["training_end"] == f"{window.origin:%Y-%m-%d}"
        assert (record["settings"], record["epochs"]) == (best["settings"], best["epochs"])
        rows = pd.read_parquet(folder / "forecasts.parquet")
        assert (rows["date"].min(), rows["date"].max()) == (window.start, window.end)
        assert rows["date"].max() < test_start
    # The refit of the tuning window repeats the chosen trial, so its score must be the same.
    metrics = pd.read_csv(results_of(finished) / "metrics_by_window.csv")
    row = metrics[(metrics["model"] == "lstm") & (metrics["scope"] == "all_products")
                  & (metrics["window"] == WINDOWS[3].name)].iloc[0]
    assert row["rmsse"] == pytest.approx(best["rmsse"], rel=1e-9)


def test_all_models_are_compared_on_identical_rows(finished):
    metrics = pd.read_csv(results_of(finished) / "metrics_by_window.csv")
    assert {"lstm", "blend_50_50", "lightgbm_weekly", "moving_average_28"} <= set(metrics["model"])
    assert (metrics.groupby(["scope", "window"])["rows"].nunique() == 1).all()
    weekly = pd.read_csv(finished / "backtests" / "m5_S1" / "weekly" / "metrics_by_window.csv")
    kept = metrics[metrics["model"] != "lstm"].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, weekly)


def test_finished_parts_are_reused_and_damaged_ones_repeated(finished, copied):
    settings, ran = copied
    backtest_lstm(settings, "S1")
    assert ran == []
    folder = results_of(settings.data_dir)
    (folder / "tuning" / "trial_2" / "window.json").unlink()  # An interrupted trial.
    (folder / "windows" / WINDOWS[4].name / "window.json").unlink()
    (folder / "windows" / WINDOWS[1].name / "model.pt").write_bytes(b"damaged")
    backtest_lstm(settings, "S1")
    assert ran == [("run_trial", WINDOWS[3].name), ("run_window", WINDOWS[1].name),
                   ("run_window", WINDOWS[4].name)]
    for window in WINDOWS:
        path = f"windows/{window.name}/forecasts.parquet"
        pd.testing.assert_frame_equal(
            pd.read_parquet(results_of(finished) / path), pd.read_parquet(folder / path))


def test_other_settings_are_not_mixed_with_saved_results(copied, monkeypatch):
    settings, ran = copied
    monkeypatch.setattr(lstm_backtest, "OPTIONS", ({**SETTINGS, "hidden": 6},))
    backtest_lstm(settings, "S1")
    assert ran == [("run_trial", WINDOWS[3].name), *(("run_window", w.name) for w in WINDOWS)]


def test_command_ignores_the_final_test_period(copied, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    last = []
    monkeypatch.setattr(lstm_backtest, "make_panel",
                        lambda sales: last.append(sales["date"].max()) or make_panel(sales))
    assert main(["backtest-lstm"]) == 0
    assert last == [SALES["date"].max() - pd.Timedelta(days=28)]
    assert "lstm" in capsys.readouterr().out
