import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import load_settings
from demandiq.errors import DataValidationError
from demandiq.evaluation.metrics import mase_scale, rmsse_scale, score
from demandiq.forecasting import run
from demandiq.forecasting.models import (
    FITTED_MODELS, SIMPLE_MODELS, Arima, Ets, MovingAverage, Naive, SeasonalNaive,
)
from demandiq.forecasting.pipeline import choose_sample, forecast_store, split_dates
from demandiq.forecasting.run import (
    FORECAST_COLUMNS, Series, forecast_one, make_series, run_models,
)
from tests.test_features import make_sales

ORIGIN = pd.Timestamp("2024-04-09")  # The 100th date of series that start on 2024-01-01.


def test_split_reserves_the_last_period_for_the_final_test():
    split = split_dates(pd.Timestamp("2016-05-22"), 28)
    assert split.origin == pd.Timestamp("2016-03-27")
    assert split.validation_end == pd.Timestamp("2016-04-24")


def test_simple_models_match_hand_calculation():
    history = np.arange(1.0, 31.0)
    assert Naive().forecast(history, 3).tolist() == [30, 30, 30]
    assert SeasonalNaive().forecast(history, 9).tolist() == [24, 25, 26, 27, 28, 29, 30, 24, 25]
    assert MovingAverage().forecast(history, 2).tolist() == [16.5, 16.5]  # Mean of 3 to 30.


@pytest.mark.parametrize("model", FITTED_MODELS, ids=lambda model: model.name)
def test_fitted_models_learn_a_weekly_pattern(model):
    week = np.array([10, 12, 11, 13, 15, 30, 28.0])
    noise = np.random.default_rng(0).normal(0, 0.5, 140)
    values, clipped, fallback, _ = forecast_one(model, np.tile(week, 20) + noise, 14)
    assert (fallback, clipped) == (None, 0)
    assert values == pytest.approx(np.tile(week, 2), abs=1.5)


@pytest.mark.parametrize(
    "model, history, fallback, reason, first",
    [
        (Arima(), [0.0] * 100, "seasonal_naive", "history is all zero", 0),
        (Ets(), [0.0] * 100, "seasonal_naive", "history is all zero", 0),
        (Ets(), list(range(20)), "seasonal_naive", "needs 56 days of history", 13),
        (MovingAverage(), list(range(10)), "seasonal_naive", "needs 28 days of history", 3),
        (SeasonalNaive(), [1.0, 5.0], "naive", "needs 7 days of history", 5),
    ],
)
def test_short_and_empty_histories_fall_back(model, history, fallback, reason, first):
    values, _, used, why = forecast_one(model, np.array(history, dtype="float64"), 28)
    assert (used, why) == (fallback, reason)
    assert len(values) == 28
    assert values[0] == first


class Broken:
    name = "broken"

    def forecast(self, history, horizon):
        raise ValueError("singular matrix")


class Fixed:
    name = "fixed"

    def __init__(self, values):
        self.values = values

    def forecast(self, history, horizon):
        return np.array(self.values)


def test_failures_and_clipping_are_recorded():
    series = [Series("S1", "P1", np.arange(1.0, 15.0))]
    forecasts, log = run_models(series, [Broken(), Fixed([-1.0, 2.0, -3.0])], ORIGIN, 3)
    assert log["reason"].iloc[0] == "ValueError: singular matrix"
    assert log["fallback"].iloc[0] == "seasonal_naive"
    assert log["clipped_days"].tolist() == [0, 2]
    assert pd.isna(log["fallback"].iloc[1])
    assert forecasts["forecast"].tolist() == [8, 9, 10, 0, 2, 0]
    for values in ([1.0], [1.0, np.nan, 2.0], [1.0, np.inf, 2.0]):
        assert forecast_one(Fixed(values), np.ones(10), 3)[1:3] == (0, "seasonal_naive")


def test_forecast_format_and_dates():
    sales = pd.concat([make_sales(range(120), "P1"), make_sales(range(120), "P2")])
    forecasts, _ = run_models(make_series(sales, ORIGIN), SIMPLE_MODELS, ORIGIN, 28)
    assert list(forecasts) == FORECAST_COLUMNS
    assert len(forecasts) == 2 * 3 * 28
    assert set(forecasts["forecast_origin"]) == {ORIGIN}
    for _, rows in forecasts.groupby(["product_id", "model"]):
        assert rows["date"].tolist() == list(pd.date_range("2024-04-10", "2024-05-07"))


def test_history_starts_when_listed_and_ends_at_the_origin():
    sales = make_sales(range(120), is_listed=[False] * 10 + [True] * 110)
    (series,) = make_series(sales, ORIGIN)
    assert series.history.tolist() == list(range(10, 100))
    with pytest.raises(DataValidationError, match="every day"):
        make_series(sales.drop(index=50), ORIGIN)


def test_metrics_match_hand_calculation():
    dates = pd.date_range("2024-01-01", periods=2)
    actuals = pd.DataFrame({
        "store_id": "S1", "product_id": ["A", "A", "B", "B"], "date": [*dates, *dates],
        "units_sold": [2.0, 4.0, 0.0, 4.0],
    })
    # Errors are +1, -1, +2 and +4.
    forecasts = actuals.assign(model="m", forecast=[3.0, 3.0, 2.0, 8.0]).drop(columns="units_sold")
    scales = pd.DataFrame({"store_id": "S1", "product_id": ["A", "B"], "scale": [4.0, 10.0],
                           "absolute_scale": [2.0, 4.0]})
    row = score(forecasts, actuals, scales).iloc[0]
    assert row["mae"] == 8 / 4
    assert row["rmse"] == pytest.approx((22 / 4) ** 0.5)
    assert row["wape"] == pytest.approx(8 / 10)
    assert row["bias"] == 6 / 4
    assert row["bias_share"] == pytest.approx(6 / 10)
    # A: sqrt(1 / 4) = 0.5. B: sqrt(10 / 10) = 1.
    assert row["rmsse"] == pytest.approx(0.75)
    # A: 1 / 2. B: 3 / 4.
    assert row["mase"] == pytest.approx(0.625)

    zero = score(forecasts, actuals.assign(units_sold=0.0), scales.assign(
        scale=[4.0, np.nan], absolute_scale=[2.0, np.nan])).iloc[0]
    assert np.isnan(zero["wape"]) and np.isnan(zero["bias_share"])
    assert zero["rmsse_excluded"] == 1
    assert zero["mase"] == 1.5  # Errors 3 and 3 over a scale of 2; the other product is left out.
    assert zero["rmsse"] == pytest.approx((9 / 4) ** 0.5)


def test_error_scales():
    assert rmsse_scale(np.array([1.0, 3.0, 2.0])) == (4 + 1) / 2
    assert mase_scale(np.array([1.0, 3.0, 2.0])) == (2 + 1) / 2
    for history in ([5.0], [3.0, 3.0, 3.0], [0.0, 0.0]):
        assert np.isnan(rmsse_scale(np.array(history)))
        assert np.isnan(mase_scale(np.array(history)))


def test_models_must_cover_the_same_rows():
    sales = make_sales(range(120))
    forecasts, _ = run_models(make_series(sales, ORIGIN), SIMPLE_MODELS, ORIGIN, 5)
    scales = pd.DataFrame({"store_id": ["S1"], "product_id": ["P1"], "scale": [1.0],
                           "absolute_scale": [1.0]})
    assert len(score(forecasts, sales, scales)) == 3
    with pytest.raises(DataValidationError, match="same products and dates"):
        score(forecasts.iloc[1:], sales, scales)
    with pytest.raises(DataValidationError, match="more than one"):
        score(pd.concat([forecasts, forecasts.iloc[:1]]), sales, scales)
    with pytest.raises(DataValidationError, match="no actual sales"):
        score(forecasts, sales[sales["date"] < "2024-04-12"], scales)


def test_sample_is_stratified_and_reproducible():
    sales = pd.concat([
        make_sales([number] * 3, f"{category}{number:03d}", category=category)
        for category, count in (("A", 60), ("B", 30)) for number in range(count)
    ])
    products = make_series(sales, pd.Timestamp("2024-01-03"))
    sample = choose_sample(sales, products, size=30)
    # A third of each category is 20 and 10 products; 30 of 90 gives shares of 6.67 and 3.33.
    assert sample.groupby(["category", "volume"]).size().to_dict() == {
        ("A", "high"): 7, ("A", "low"): 7, ("A", "medium"): 7,
        ("B", "high"): 3, ("B", "low"): 3, ("B", "medium"): 3,
    }
    assert sample["product_id"].is_unique
    pd.testing.assert_frame_equal(sample, choose_sample(sales, products[::-1], size=30))
    assert set(sample["product_id"]) != set(choose_sample(sales, products, 30, seed=1)["product_id"])
    low = sample.loc[sample["volume"] == "low", "mean_units"]
    assert low.max() < 20


def store_sales(products=20, days=156):
    """Sales whose last 56 days are the validation and final test periods."""
    random = np.random.default_rng(0)
    week = np.array([1, 1, 1, 1, 1.2, 2, 2])
    return pd.concat([
        make_sales(random.poisson((number + 1) * np.resize(week, days)), f"P{number:02d}",
                   category=f"C{number % 2}", department=f"D{number % 2}")
        for number in range(products)
    ], ignore_index=True)


def run_store(tmp_path, monkeypatch, name, sales):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path / name))
    monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", "28")
    settings = load_settings()
    settings.processed_dir.mkdir(parents=True)
    sales.to_parquet(settings.processed_dir / "m5_S1.parquet")
    directory, summary = forecast_store(settings, "S1")
    return directory, summary


def test_pipeline_ignores_all_sales_after_the_origin(tmp_path, monkeypatch):
    sales = store_sales()
    origin = sales["date"].max() - pd.Timedelta(days=56)
    directory, summary = run_store(tmp_path, monkeypatch, "original", sales)

    # The first run was parallel. Later runs are not, which must not affect the results.
    monkeypatch.setattr(run, "MIN_PARALLEL_FITS", 1000)
    future = sales.assign(units_sold=sales["units_sold"].where(sales["date"] <= origin, 9999))
    changed, _ = run_store(tmp_path, monkeypatch, "future", future)
    for name in ("product_forecasts", "department_forecasts"):
        first = pd.read_parquet(directory / f"{name}.parquet")
        pd.testing.assert_frame_equal(
            first, pd.read_parquet(changed / f"{name}.parquet"), check_exact=True)
        assert first["date"].min() == origin + pd.Timedelta(days=1)
        assert first["date"].max() == origin + pd.Timedelta(days=28)
        assert set(first["model"]) == {
            "naive", "seasonal_naive", "moving_average_28", "ets", "arima"}
    assert (directory / "sample.csv").read_bytes() == (changed / "sample.csv").read_bytes()

    # Changing only the final test period must not change the metrics either.
    last = sales["date"] > origin + pd.Timedelta(days=28)
    test_only, same = run_store(
        tmp_path, monkeypatch, "test", sales.assign(units_sold=sales["units_sold"].mask(last, 9999)))
    assert same == summary
    assert (test_only / "metrics.csv").read_bytes() == (directory / "metrics.csv").read_bytes()
    assert (changed / "metrics.csv").read_bytes() != (directory / "metrics.csv").read_bytes()

    metrics = pd.read_csv(directory / "metrics.csv")
    assert metrics.groupby("scope")["model"].size().to_dict() == {
        "all_products": 3, "sample": 5, "departments": 5}
    assert (metrics.groupby("scope")["rows"].nunique() == 1).all()


def test_department_forecasts_use_total_sales(tmp_path, monkeypatch):
    sales = store_sales(products=4)
    directory, _ = run_store(tmp_path, monkeypatch, "data", sales)
    forecasts = pd.read_parquet(directory / "department_forecasts.parquet")
    naive = forecasts[forecasts["model"] == "naive"].groupby("product_id")["forecast"].first()
    last = sales[sales["date"] == sales["date"].max() - pd.Timedelta(days=56)]
    assert naive.to_dict() == last.groupby("department")["units_sold"].sum().to_dict()


def test_command_reports_missing_or_short_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", "28")
    assert main(["forecast"]) == 1
    assert "Run `python -m demandiq ingest-m5` first" in capsys.readouterr().err
    (tmp_path / "processed").mkdir()
    make_sales(range(50)).to_parquet(tmp_path / "processed" / "m5_S1.parquet")
    assert main(["forecast"]) == 1
    assert "no sales history" in capsys.readouterr().err
