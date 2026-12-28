import json
import shutil

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import load_settings
from demandiq.evaluation import backtest
from demandiq.evaluation.backtest import backtest_store, make_windows
from demandiq.evaluation.backtest_report import average, recommend
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting import run
from demandiq.forecasting.ml_pipeline import GlobalModel, train_store
from demandiq.forecasting.pipeline import forecast_store
from tests.test_forecasting import store_sales
from tests.test_ml import SMALL

SALES = store_sales(products=6, days=240)


def configure(monkeypatch, directory):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(directory))
    monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", "28")
    monkeypatch.setenv("DEMANDIQ_TRAINING_DAYS", "")
    monkeypatch.setattr(run, "MIN_PARALLEL_FITS", 1000)
    return load_settings()


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A completed small backtest, with the cut-off dates that the models were given."""
    directory = tmp_path_factory.mktemp("backtest")
    with pytest.MonkeyPatch.context() as patch:
        settings = configure(patch, directory)
        settings.processed_dir.mkdir()
        SALES.to_parquet(settings.processed_dir / "m5_S1.parquet")
        build_store_features(settings, "S1")
        forecast_store(settings, "S1")
        train_store(settings, "S1", SMALL)

        seen, fit = [], GlobalModel.fit

        def recorded(self, rows, stop_on=None):
            seen.append((rows["date"].max(), stop_on))
            return fit(self, rows, stop_on)

        patch.setattr(GlobalModel, "fit", recorded)
        backtest_store(settings, "S1")
    return directory, seen


@pytest.fixture
def copied(finished, tmp_path, monkeypatch):
    """A private copy of the completed backtest that counts the windows it runs.

    A window is "run" by copying the finished one, because these tests check which windows run
    and not what the models forecast.
    """
    settings = configure(monkeypatch, shutil.copytree(finished[0], tmp_path / "data"))
    ran = []

    def counted(window, *args):
        ran.append(window.name)
        source = finished[0] / "backtests" / "m5_S1" / "windows" / window.name
        shutil.copytree(source, windows_of(settings) / window.name, dirs_exist_ok=True)
        return json.loads((source / "window.json").read_text())

    monkeypatch.setattr(backtest, "run_window", counted)
    return settings, ran


def windows_of(settings):
    return settings.backtests_dir / "m5_S1" / "windows"


def test_windows_match_the_agreed_dates():
    windows = make_windows(pd.Timestamp("2016-05-22"), 28)
    assert [(f"{w.start:%Y-%m-%d}", f"{w.end:%Y-%m-%d}") for w in windows] == [
        ("2015-12-07", "2016-01-03"), ("2016-01-04", "2016-01-31"),
        ("2016-02-01", "2016-02-28"), ("2016-02-29", "2016-03-27"),
        ("2016-03-28", "2016-04-24"),
    ]
    for window in windows:
        assert window.origin == window.start - pd.Timedelta(days=1)


def test_training_never_overlaps_the_forecast_dates(finished):
    directory, seen = finished
    windows = make_windows(SALES["date"].max(), 28)
    # Three machine learning models per window, each without any tuning data.
    assert [item[0] for item in seen] == [w.origin for w in windows for _ in range(3)]
    assert all(item[1] is None for item in seen)
    test_start = SALES["date"].max() - pd.Timedelta(days=27)
    for window in windows:
        folder = directory / "backtests" / "m5_S1" / "windows" / window.name
        record = json.loads((folder / "window.json").read_text())
        assert record["training_end"] == f"{window.origin:%Y-%m-%d}" < window.name
        forecasts = pd.read_parquet(folder / "forecasts.parquet")
        assert set(forecasts["forecast_origin"]) == {window.origin}
        assert forecasts["date"].min() == window.start
        assert forecasts["date"].max() == window.end < test_start


def test_models_are_compared_on_identical_rows(finished):
    folder = finished[0] / "backtests" / "m5_S1"
    metrics = pd.read_csv(folder / "metrics_by_window.csv")
    assert len(metrics) == 5 * (8 + 8)  # The sample holds every product in this small store.
    assert (metrics.groupby(["scope", "window"])["rows"].nunique() == 1).all()
    for path in (folder / "windows").iterdir():
        rows = pd.read_parquet(path / "forecasts.parquet")
        sets = [frozenset(zip(group["product_id"], group["date"])) for _, group in rows.groupby("model")]
        assert len(sets) == 8 and len(set(sets)) == 1
    summary = pd.read_csv(folder / "summary.csv")
    assert set(summary["window_count"]) == {5, 4}
    assert (summary.groupby(["scope", "windows"])["wins"].sum() == [5, 4, 5, 4]).all()


def test_saved_settings_are_kept(finished):
    chosen = json.loads((finished[0] / "models" / "m5_S1" / "run.json").read_text())["models"]
    assert all(item["settings"].get("rounds", 1) >= 1 for item in chosen)
    last = sorted((finished[0] / "backtests" / "m5_S1" / "windows").iterdir())[-1]
    repeated = pd.read_parquet(last / "forecasts.parquet")
    trained = pd.read_parquet(finished[0] / "models" / "m5_S1" / "forecasts.parquet")
    # The last window equals the validation period, so its refit must repeat those forecasts.
    for name, rows in trained.groupby("model"):
        same = repeated[repeated["model"] == name]
        np.testing.assert_array_equal(same["forecast"], rows["forecast"])


def test_sales_from_the_forecast_start_onwards_are_not_used(finished, tmp_path, monkeypatch):
    settings = configure(monkeypatch, shutil.copytree(finished[0], tmp_path / "data"))
    origin = make_windows(SALES["date"].max(), 28)[-1].origin
    path = settings.processed_dir / "m5_S1.parquet"
    SALES.assign(units_sold=SALES["units_sold"].where(SALES["date"] <= origin, 9999)).to_parquet(path)
    build_store_features(settings, "S1")
    markers = {folder.name: (folder / "window.json").read_text()
               for folder in windows_of(settings).iterdir()}
    backtest_store(settings, "S1")
    for folder in windows_of(settings).iterdir():
        original = finished[0] / "backtests" / "m5_S1" / "windows" / folder.name
        # Changed data means that every window was run again.
        assert (folder / "window.json").read_text() != markers[folder.name]
        pd.testing.assert_frame_equal(
            pd.read_parquet(folder / "forecasts.parquet"),
            pd.read_parquet(original / "forecasts.parquet"), check_exact=True)


def test_finished_windows_are_reused(copied):
    settings, ran = copied
    before = (settings.backtests_dir / "m5_S1" / "metrics_by_window.csv").read_bytes()
    backtest_store(settings, "S1")
    assert ran == []
    assert (settings.backtests_dir / "m5_S1" / "metrics_by_window.csv").read_bytes() == before


def test_interrupted_run_continues_where_it_stopped(copied, monkeypatch):
    settings, ran = copied
    shutil.rmtree(settings.backtests_dir)
    counted = backtest.run_window

    def interrupted(window, *args):
        if len(ran) == 2:
            # Leaves files behind, as a crash in the middle of a window would.
            shutil.copytree(windows_of(settings) / ran[0], windows_of(settings) / window.name)
            raise KeyboardInterrupt
        return counted(window, *args)

    monkeypatch.setattr(backtest, "run_window", interrupted)
    with pytest.raises(KeyboardInterrupt):
        backtest_store(settings, "S1")
    assert len(ran) == 2
    monkeypatch.setattr(backtest, "run_window", counted)
    backtest_store(settings, "S1")
    assert len(ran) == len(set(ran)) == 5


def test_changed_settings_or_files_are_not_mixed(copied, monkeypatch):
    settings, ran = copied
    names = sorted(folder.name for folder in windows_of(settings).iterdir())
    forecasts = windows_of(settings) / names[1] / "forecasts.parquet"
    pd.read_parquet(forecasts).assign(forecast=0.0).to_parquet(forecasts)
    (windows_of(settings) / names[3] / "window.json").write_text("{broken")
    backtest_store(settings, "S1")
    assert ran == [names[1], names[3]]

    ran.clear()
    path = settings.models_dir / "m5_S1" / "run.json"
    saved = json.loads(path.read_text())
    saved["models"][-1]["settings"]["rounds"] += 1
    path.write_text(json.dumps(saved))
    backtest_store(settings, "S1")
    assert ran == names

    ran.clear()
    monkeypatch.setenv("DEMANDIQ_TRAINING_DAYS", "60")
    backtest_store(load_settings(), "S1")
    assert ran == names


def scores(**models):
    """Backtest scores of made-up models: RMSSE per window, bias and seconds."""
    return pd.concat([
        pd.DataFrame({
            "scope": "all_products", "model": name, "window": ["w1", "w2"], "rmsse": rmsse,
            "mae": 1.0, "rmse": 1.0, "wape": 1.0, "mase": 1.0, "bias": 0.0, "bias_share": bias,
            "seconds": seconds,
        }) for name, (rmsse, bias, seconds) in models.items()
    ], ignore_index=True)


def test_averages_and_wins():
    table = average(scores(a=([1.0, 3.0], 0.0, 1), b=([2.0, 1.0], 0.0, 1))).set_index("model")
    assert table.loc["a", "rmsse_mean"] == 2
    assert table.loc["a", "rmsse_std"] == pytest.approx(2**0.5)
    assert table["wins"].to_dict() == {"b": 1, "a": 1}


@pytest.mark.parametrize(
    "models, expected, text",
    [
        ({"slow": ([1.0, 1.0], 0.0, 90), "fast": ([1.005, 1.005], 0.01, 1)}, "fast", "small"),
        ({"slow": ([1.0, 1.0], 0.0, 90), "fast": ([1.05, 1.05], 0.01, 1)}, "slow", "No other"),
        ({"slow": ([1.0, 1.0], 0.0, 90), "fast": ([1.0, 1.001], -0.08, 1)}, "slow", "bias above"),
    ],
)
def test_recommendation_follows_the_rule(models, expected, text):
    windows = scores(**models)
    summary = average(windows).assign(windows="without tuning window")
    model, reason = recommend(summary, windows, "all_products")
    assert model == expected
    assert text in reason


def test_command_needs_saved_settings(copied, monkeypatch, capsys):
    settings, _ = copied
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    assert main(["backtest"]) == 0
    assert "recommendation" in capsys.readouterr().out
    (settings.models_dir / "m5_S1" / "run.json").unlink()
    assert main(["backtest"]) == 1
    assert "Run `python -m demandiq train-models` first" in capsys.readouterr().err
