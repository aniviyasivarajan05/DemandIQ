import json

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import load_settings
from demandiq.errors import ConfigurationError, DatasetError, DataValidationError
from demandiq.features.build import build_features, feature_columns
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting import ml_pipeline, run
from demandiq.forecasting.ml_models import (
    CANDIDATES, FOREST, LIGHTGBM, XGBOOST, Encoder, LightGbm, RandomForest, XgBoost, load_model,
)
from demandiq.forecasting.ml_pipeline import forecast_rows, make_periods, train_store
from demandiq.forecasting.pipeline import forecast_store
from demandiq.forecasting.run import FORECAST_COLUMNS
from tests.test_features import make_sales
from tests.test_forecasting import store_sales

SMALL_FOREST = {**FOREST, "n_estimators": 10, "min_samples_leaf": 5, "max_rows": 1000}
SMALL = (
    (RandomForest, (SMALL_FOREST, {**SMALL_FOREST, "min_samples_leaf": 20})),
    (XgBoost, ({**XGBOOST, "min_child_weight": 5},)),
    (LightGbm, ({**LIGHTGBM, "min_data_in_leaf": 10, "num_leaves": 15},)),
)
KINDS = [pytest.param(kind, options[0], id=kind.name) for kind, options in SMALL]


@pytest.fixture(scope="module")
def rows():
    sales = store_sales(products=8, days=130)
    sales.loc[sales["date"] == "2024-03-01", ["event_name_1", "event_type_1"]] = ["Fair", "Cultural"]
    return build_features(sales, 28)


def test_periods_match_the_agreed_dates():
    periods = make_periods(pd.Timestamp("2011-01-29"), pd.Timestamp("2016-05-22"), 28, None)
    assert periods.train_start == pd.Timestamp("2011-01-29")
    assert periods.tuning_start == pd.Timestamp("2016-02-29")
    assert periods.split.origin == pd.Timestamp("2016-03-27")
    assert periods.split.validation_end == pd.Timestamp("2016-04-24")
    limited = make_periods(pd.Timestamp("2011-01-29"), pd.Timestamp("2016-05-22"), 28, 365)
    assert (limited.split.origin - limited.train_start).days == 364
    with pytest.raises(DataValidationError, match="DEMANDIQ_TRAINING_DAYS"):
        make_periods(pd.Timestamp("2011-01-29"), pd.Timestamp("2016-05-22"), 28, 28)


def test_unseen_and_missing_categories_become_missing(rows):
    encoder = Encoder(rows, 28)
    changed = rows.head(3).copy()
    changed["department"] = pd.Series(["D1", "NEW", None]).astype("category")
    column = encoder.transform(changed)[:, encoder.features.index("department")]
    assert column[0] == 1
    assert np.isnan(column[1:]).all()


@pytest.mark.parametrize("kind, settings", KINDS)
def test_models_handle_unseen_categories_and_missing_values(kind, settings, rows):
    model = kind({**settings, "rounds": 20} if kind is not RandomForest else settings, 28).fit(rows)
    changed = rows.tail(5).copy()
    changed["category"] = pd.Categorical(["NEW"] * 5)
    changed["event_name_1"] = pd.Categorical(["Unknown"] * 5)
    changed[["sales_lag_364", "sales_mean_56", "price"]] = np.nan
    values = model.predict(changed)
    assert values.shape == (5,)
    assert np.isfinite(values).all()


@pytest.mark.parametrize("kind, settings", KINDS)
def test_training_is_reproducible_and_survives_saving(kind, settings, rows, tmp_path):
    early, late = rows[rows["date"] < "2024-04-10"], rows[rows["date"] >= "2024-04-10"]
    first = kind(settings, 28).fit(early, stop_on=late)
    second = kind(settings, 28).fit(early, stop_on=late)
    expected = first.predict(late)
    assert second.settings == first.settings
    np.testing.assert_array_equal(second.predict(late), expected)
    if kind is not RandomForest:
        assert 1 <= first.settings["rounds"] < 1000
        # Refitting with the chosen number of rounds repeats the early-stopped model.
        np.testing.assert_allclose(kind(first.settings, 28).fit(early).predict(late), expected)

    path = tmp_path / "model.joblib"
    first.save(path)
    loaded = load_model(path)
    np.testing.assert_array_equal(loaded.predict(late), expected)
    assert loaded.settings == first.settings
    importance = loaded.importance()
    assert set(importance.index) == set(feature_columns(28))
    assert importance.sum() == pytest.approx(1)


def test_loading_a_damaged_or_foreign_file_fails_clearly(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"not a model")
    with pytest.raises(DatasetError, match="Cannot load model"):
        load_model(path)


def test_forest_row_limit(rows):
    model = RandomForest({**SMALL_FOREST, "max_rows": 100}, 28).fit(rows)
    assert model.rows_used == 100


def test_negative_forecasts_are_clipped_and_counted(rows):
    class Fixed:
        name = "fixed"

        def predict(self, given):
            return np.array([-1.0, 2.0, -0.5])

    frame, clipped = forecast_rows(Fixed(), rows.head(3), pd.Timestamp("2024-01-01"))
    assert list(frame) == FORECAST_COLUMNS
    assert frame["forecast"].tolist() == [0, 2, 0]
    assert clipped == 2


def test_candidates_are_a_small_fixed_set():
    assert {kind.name: len(options) for kind, options in CANDIDATES} == {
        "random_forest": 3, "xgboost": 4, "lightgbm": 4}


def prepare(tmp_path, monkeypatch, name, sales):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path / name))
    monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", "28")
    monkeypatch.setenv("DEMANDIQ_TRAINING_DAYS", "")
    monkeypatch.setattr(run, "MIN_PARALLEL_FITS", 1000)
    settings = load_settings()
    settings.processed_dir.mkdir(parents=True)
    sales.to_parquet(settings.processed_dir / "m5_S1.parquet")
    build_store_features(settings, "S1")
    forecast_store(settings, "S1")
    return settings


def test_pipeline_uses_no_sales_after_the_origin(tmp_path, monkeypatch):
    sales = store_sales(products=6)
    origin = sales["date"].max() - pd.Timedelta(days=56)
    seen = []
    fit = ml_pipeline.GlobalModel.fit

    def recorded(self, given, stop_on=None):
        seen.append((given["date"].max(), None if stop_on is None else stop_on["date"].max()))
        return fit(self, given, stop_on)

    monkeypatch.setattr(ml_pipeline.GlobalModel, "fit", recorded)
    settings = prepare(tmp_path, monkeypatch, "original", sales)
    directory, summary = train_store(settings, "S1", SMALL)
    # Tuning trains up to the day before the tuning period; the final fit ends at the origin.
    assert set(seen) == {(origin - pd.Timedelta(days=28), origin), (origin, None)}

    changed = sales.assign(units_sold=sales["units_sold"].where(sales["date"] <= origin, 9999))
    other, _ = train_store(prepare(tmp_path, monkeypatch, "changed", changed), "S1", SMALL)
    first = pd.read_parquet(directory / "forecasts.parquet")
    pd.testing.assert_frame_equal(
        first, pd.read_parquet(other / "forecasts.parquet"), check_exact=True)

    assert list(first) == FORECAST_COLUMNS
    assert set(first["forecast_origin"]) == {origin}
    assert (first["forecast"] >= 0).all()
    for _, group in first.groupby(["product_id", "model"]):
        assert group["date"].tolist() == list(
            pd.date_range(origin + pd.Timedelta(days=1), periods=28))

    metrics = pd.read_csv(directory / "metrics.csv")
    assert metrics.groupby("scope")["model"].size().to_dict() == {"all_products": 6, "sample": 8}
    assert (metrics.groupby("scope")["rows"].nunique() == 1).all()
    trials = pd.read_csv(directory / "trials.csv")
    assert len(trials) == 4
    assert (trials.groupby("model")["chosen"].sum() == 1).all()
    forest = trials[trials["model"] == "random_forest"]
    assert forest.loc[forest["chosen"], "rmsse"].item() == forest["rmsse"].min()
    record = json.loads((directory / "run.json").read_text())
    assert record["final_training"]["end"] == f"{origin:%Y-%m-%d}"
    assert "Top 15 features" in summary

    # A saved model repeats its saved forecasts.
    features = pd.read_parquet(settings.features_dir / "m5_S1.parquet")
    period = features[(features["date"] > origin)
                      & (features["date"] <= origin + pd.Timedelta(days=28))]
    repeated, _ = forecast_rows(load_model(directory / "lightgbm.joblib"), period, origin)
    pd.testing.assert_frame_equal(
        repeated, first[first["model"] == "lightgbm"].reset_index(drop=True), check_dtype=False)


def test_training_days_limit_the_rows(tmp_path, monkeypatch):
    prepare(tmp_path, monkeypatch, "data", store_sales(products=4))
    monkeypatch.setenv("DEMANDIQ_TRAINING_DAYS", "60")
    directory, _ = train_store(load_settings(), "S1", SMALL[-1:])
    record = json.loads((directory / "run.json").read_text())
    assert record["final_training"]["rows"] == 4 * 60
    assert record["tuning_training"]["rows"] == 4 * 32
    for value in ("0", "-1", "many"):
        monkeypatch.setenv("DEMANDIQ_TRAINING_DAYS", value)
        with pytest.raises(ConfigurationError, match="DEMANDIQ_TRAINING_DAYS"):
            load_settings()


def test_command_explains_missing_or_outdated_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", "28")
    (tmp_path / "processed").mkdir()
    make_sales(range(150)).to_parquet(tmp_path / "processed" / "m5_S1.parquet")
    assert main(["train-models"]) == 1
    assert "Run `python -m demandiq build-features` first" in capsys.readouterr().err
    assert main(["build-features"]) == 0
    assert main(["train-models"]) == 1
    assert "Run `python -m demandiq forecast` first" in capsys.readouterr().err
    # Horizons 27 and 28 have the same column names, so the file itself must be checked.
    monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", "27")
    assert main(["train-models"]) == 1
    assert "another forecast horizon" in capsys.readouterr().err
