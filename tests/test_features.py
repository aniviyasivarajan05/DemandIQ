import numpy as np
import pandas as pd
import pytest

from demandiq.config import load_settings
from demandiq.errors import ConfigurationError, DataValidationError, ReconciliationError
from demandiq.features import pipeline
from demandiq.features.build import build_features, feature_columns, sales_lags


def make_sales(units, product="P1", store="S1", start="2024-01-01", **columns):
    """Daily rows of one product, with any columns replaced."""
    frame = pd.DataFrame({
        "date": pd.date_range(start, periods=len(units)), "store_id": store,
        "product_id": product, "units_sold": np.asarray(units, dtype="float64"), "price": 2.0,
        "category": "C1", "department": "D1", "event_name_1": None, "event_type_1": None,
        "event_name_2": None, "event_type_2": None, "snap": False, "is_listed": True,
        "state": "CA",
    })
    return frame.assign(**columns)


def sales_features(horizon=28):
    return [name for name in feature_columns(horizon) if name.startswith("sales_")]


def test_lags_match_hand_calculation():
    # Units equal the row number, so a lag of n days is simply the row number minus n.
    row = build_features(make_sales(range(400)), 28).iloc[380]
    assert [row[f"sales_lag_{lag}"] for lag in (28, 35, 42, 56, 364)] == [352, 345, 338, 324, 16]


def test_rolling_features_match_hand_calculation():
    # On row 34 the newest usable sale is on row 6, so the 7-day window is rows 0 to 6.
    units = [0, 2, 0, 4, 0, 6, 2] + [100] * 60
    row = build_features(make_sales(units), 28).iloc[34]
    assert row["sales_mean_7"] == 2  # 14 / 7
    # Squared deviations: 4 + 0 + 4 + 4 + 4 + 16 + 0 = 32, divided by 7 - 1.
    assert row["sales_std_7"] == pytest.approx((32 / 6) ** 0.5)
    assert row["sales_zero_share_7"] == pytest.approx(3 / 7)

    row = build_features(make_sales(range(120)), 28).iloc[100]  # Newest usable sale: 72.
    assert row["sales_mean_28"] == (45 + 72) / 2
    assert row["sales_mean_56"] == (17 + 72) / 2
    assert row["sales_std_28"] == pytest.approx(np.std(range(45, 73), ddof=1))


def test_early_history_stays_missing():
    features = build_features(make_sales([5] * 100), 28)
    first_known = {name: features[name].first_valid_index() for name in sales_features()}
    assert first_known == {
        "sales_lag_28": 28, "sales_lag_35": 35, "sales_lag_42": 42, "sales_lag_56": 56,
        "sales_lag_364": None,
        # Windows end 28 days back and must be complete.
        **{f"sales_{stat}_{window}": 28 + window - 1
           for window in (7, 28, 56) for stat in ("mean", "std", "zero_share")},
    }


def test_days_before_listing_are_not_zero_sales():
    sales = make_sales([0] * 10 + [3] * 60, is_listed=[False] * 10 + [True] * 60)
    features = build_features(sales, 28)
    assert len(features) == 60
    assert features["date"].iloc[0] == pd.Timestamp("2024-01-11")
    assert features["sales_lag_28"].isna().sum() == 28
    assert (features["sales_lag_28"].dropna() == 3).all()
    assert (features["sales_zero_share_7"].dropna() == 0).all()


def test_calendar_event_and_snap_features():
    sales = make_sales([1] * 7, start="2024-02-29", snap=[True] + [False] * 6)
    sales.loc[1, ["event_name_1", "event_type_1"]] = ["Sale", "Cultural"]
    sales.loc[2, "event_name_2"] = "Fair"
    features = build_features(sales, 28)
    row = features.iloc[0]  # 2024-02-29 is a Thursday in ISO week 9.
    names = ["day_of_week", "day_of_month", "week_of_year", "month", "year"]
    assert [row[name] for name in names] == [3, 29, 9, 2, 2024]
    assert features["is_weekend"].tolist() == [False, False, True, True, False, False, False]
    assert features["snap"].tolist() == [True] + [False] * 6
    assert features["is_event"].tolist() == [False, True, True] + [False] * 4
    assert features["event_name_1"].iloc[1] == "Sale"


def test_price_features():
    price = [np.nan] * 2 + [4.0] * 7 + [5.0] * 7
    features = build_features(make_sales([1] * 16, price=price), 28)
    assert features["price_change_7"].iloc[:9].isna().all()
    assert features["price_change_7"].iloc[9:].tolist() == [0.25] * 7
    assert features["price_change_28"].isna().all()
    assert features["price"].isna().sum() == 2
    # On row 9 the average so far is (7 * 4 + 5) / 8.
    assert features["price_to_average"].iloc[9] == pytest.approx(5 / (33 / 8))


def random_sales(seed=0, days=450):
    random = np.random.default_rng(seed)
    return pd.concat([
        make_sales(random.poisson(rate, days), product, store,
                   price=random.choice([2.0, 2.5, 3.0], days))
        for store in ("S1", "S2") for product, rate in (("P1", 0.5), ("P2", 5), ("P3", 40))
    ], ignore_index=True)


@pytest.mark.parametrize("horizon", [1, 10, 28, 60])
@pytest.mark.parametrize("future", ["random", "huge", "missing"])
def test_future_sales_do_not_change_features(horizon, future):
    """Sales from the forecast start onwards must not reach any row of the forecast period."""
    sales = random_sales()
    start = pd.Timestamp("2025-01-10")
    changed = sales.copy()
    later = changed["date"] >= start
    random = np.random.default_rng(1)
    changed.loc[later, "units_sold"] = {
        "random": random.poisson(20, later.sum()), "huge": 1e6, "missing": np.nan,
    }[future]

    before, after = build_features(sales, horizon), build_features(changed, horizon)
    available = before["date"] < start + pd.Timedelta(days=horizon)
    names = feature_columns(horizon)
    pd.testing.assert_frame_equal(
        before.loc[available, names], after.loc[available, names], check_exact=True
    )
    # The comparison can detect leakage: one day past the horizon, the change is visible.
    past = before["date"] == start + pd.Timedelta(days=horizon)
    assert not before.loc[past, "sales_mean_7"].equals(after.loc[past, "sales_mean_7"])


def test_last_sale_before_the_forecast_is_used():
    sales = random_sales()
    start = pd.Timestamp("2025-01-10")
    changed = sales.copy()
    changed.loc[changed["date"] == start - pd.Timedelta(days=1), "units_sold"] += 7
    before, after = build_features(sales, 28), build_features(changed, 28)
    last_target = before["date"] == start + pd.Timedelta(days=27)
    difference = after["sales_lag_28"] - before["sales_lag_28"]
    assert (difference[last_target] == 7).all()


def test_products_and_stores_never_mix():
    sales = random_sales()
    together = build_features(sales.sample(frac=1, random_state=0), 28)
    assert together["sales_lag_28"].isna().sum() == 6 * 28
    for (store, product), alone in sales.groupby(["store_id", "product_id"]):
        rows = (together["store_id"] == store) & (together["product_id"] == product)
        pd.testing.assert_frame_equal(
            together[rows].reset_index(drop=True), build_features(alone, 28),
            check_categorical=False,
        )


def test_changing_one_product_leaves_the_others_unchanged():
    sales = random_sales()
    changed = sales.copy()
    one = (changed["store_id"] == "S1") & (changed["product_id"] == "P2")
    changed.loc[one, "units_sold"] = 999
    before, after = build_features(sales, 28), build_features(changed, 28)
    others = ~((before["store_id"] == "S1") & (before["product_id"] == "P2"))
    pd.testing.assert_frame_equal(before[others], after[others], check_exact=True)


def test_gaps_and_repeated_dates_are_rejected():
    sales = make_sales(range(10))
    with pytest.raises(DataValidationError, match="1 gap"):
        build_features(sales.drop(index=4), 28)
    with pytest.raises(DataValidationError, match="1 gap"):
        build_features(pd.concat([sales, sales.iloc[[3]]]), 28)


@pytest.mark.parametrize("horizon", [1, 7, 10, 28, 60, 329])
def test_every_lag_covers_the_horizon_and_keeps_the_weekday(horizon):
    lags = sales_lags(horizon)
    assert min(lags) >= horizon
    assert all(lag % 7 == 0 for lag in lags)
    assert len(set(lags)) == 5


def test_no_promotion_feature_and_compact_types():
    features = build_features(make_sales(range(40), promotion=pd.NA), 28)
    assert not [name for name in features if "promotion" in name]
    assert list(features) == ["date", "store_id", "product_id", "units_sold", *feature_columns(28)]
    kinds = {str(dtype) for dtype in features.drop(columns="date").dtypes}
    assert kinds == {"float32", "int8", "int16", "bool", "category"}


def test_horizon_comes_from_configuration(tmp_path, monkeypatch):
    env_file = tmp_path / "missing.env"
    assert load_settings(env_file).forecast_horizon == 28
    monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", "14")
    assert load_settings(env_file).forecast_horizon == 14
    for value in ("0", "-5", "abc", "2.5", "330"):
        monkeypatch.setenv("DEMANDIQ_FORECAST_HORIZON", value)
        with pytest.raises(ConfigurationError, match="DEMANDIQ_FORECAST_HORIZON"):
            load_settings(env_file)


def test_mismatched_features_are_not_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    (tmp_path / "processed").mkdir()
    make_sales(range(40)).to_parquet(tmp_path / "processed" / "m5_S1.parquet")
    settings = load_settings()
    output, rows, count = pipeline.build_store_features(settings, "S1")
    assert (rows, count) == (40, len(feature_columns(28)))
    assert len(pd.read_parquet(output)) == 40

    before = output.read_bytes()
    monkeypatch.setattr(pipeline, "build_features", lambda *args: build_features(*args).iloc[1:])
    with pytest.raises(ReconciliationError, match="expected"):
        pipeline.build_store_features(settings, "S1")
    assert output.read_bytes() == before
    assert [path.name for path in output.parent.iterdir()] == ["m5_S1.parquet"]
