"""Leakage-safe features for direct forecasts up to `horizon` days ahead.

A row describes one product, store and target date. Its sales features use only sales made at
least `horizon` days before that date, so one set of features serves every day of the forecast
period. Calendar, event, SNAP and price features describe the target date itself: they assume
that events and prices for the forecast period are known when the forecast is made. Where
prices are not planned that far ahead, accuracy measured with them will be optimistic.
"""

import numpy as np
import pandas as pd

from demandiq.errors import DataValidationError

WINDOWS = (7, 28, 56)
YEAR_LAG = 364  # 52 whole weeks, so the weekday matches.
IDENTIFIERS = ["date", "store_id", "product_id"]
TARGET = "units_sold"
GROUPS = ["category", "department"]
EVENTS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]


def sales_lags(horizon: int) -> list[int]:
    """Lags of 28, 35, 42, 56 and 364 days for a 28-day horizon.

    Other horizons are rounded up to whole weeks, so that lags keep the target's weekday.
    """
    first = -(-horizon // 7) * 7
    return [first, first + 7, first + 14, first + 28, YEAR_LAG]


def feature_columns(horizon: int) -> list[str]:
    """Names of the model inputs, in output order."""
    return [
        *GROUPS,
        *(f"sales_lag_{lag}" for lag in sales_lags(horizon)),
        *(f"sales_{stat}_{window}" for window in WINDOWS for stat in ("mean", "std", "zero_share")),
        "day_of_week", "is_weekend", "day_of_month", "week_of_year", "month", "year",
        *EVENTS, "is_event", "snap",
        "price", "price_change_7", "price_change_28", "price_to_average",
    ]


def build_features(sales: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return one row per listed product and date: identifiers, target and features.

    Rows before a product was listed are left out, and their zero units count as missing
    history. Lags and windows that reach past the start of the history are missing.
    """
    sales = sales.astype({name: "category" for name in ["store_id", "product_id", *GROUPS, *EVENTS]})
    sales = sales.sort_values(["store_id", "product_id", "date"], ignore_index=True)
    series = _series_numbers(sales)

    out = {name: sales[name] for name in IDENTIFIERS}
    units = sales[TARGET].astype("float64").where(sales["is_listed"])
    out[TARGET] = units.astype("float32")
    out |= {name: sales[name] for name in GROUPS}

    for lag in sales_lags(horizon):
        out[f"sales_lag_{lag}"] = units.groupby(series).shift(lag).astype("float32")

    known = units.groupby(series).shift(horizon)
    no_sales = known.eq(0).astype("float64").where(known.notna())
    for window in WINDOWS:
        rolling = known.groupby(series).rolling(window)
        out[f"sales_mean_{window}"] = _aligned(rolling.mean(), sales)
        out[f"sales_std_{window}"] = _aligned(rolling.std(), sales)
        out[f"sales_zero_share_{window}"] = _aligned(
            no_sales.groupby(series).rolling(window).mean(), sales
        )

    date = sales["date"].dt
    out["day_of_week"] = date.day_of_week.astype("int8")  # Monday is 0.
    out["is_weekend"] = date.day_of_week >= 5
    out["day_of_month"] = date.day.astype("int8")
    out["week_of_year"] = date.isocalendar().week.astype("int8")
    out["month"] = date.month.astype("int8")
    out["year"] = date.year.astype("int16")
    out |= {name: sales[name] for name in EVENTS}
    out["is_event"] = sales["event_name_1"].notna() | sales["event_name_2"].notna()
    out["snap"] = sales["snap"].astype("bool")

    price = sales["price"].astype("float64")
    out["price"] = price.astype("float32")
    for days in (7, 28):
        earlier = price.groupby(series).shift(days)
        out[f"price_change_{days}"] = (price / earlier.where(earlier > 0) - 1).astype("float32")
    average = price.groupby(series).cumsum() / price.notna().groupby(series).cumsum()
    out["price_to_average"] = (price / average.where(average > 0)).astype("float32")

    features = pd.DataFrame(out)[[*IDENTIFIERS, TARGET, *feature_columns(horizon)]]
    return features[sales["is_listed"]].reset_index(drop=True)


def _series_numbers(sales: pd.DataFrame) -> np.ndarray:
    """Number each product and store series, checking that its dates have no gaps.

    Shifting by rows equals shifting by days only when every date is present.
    """
    store, product = sales["store_id"].cat.codes.to_numpy(), sales["product_id"].cat.codes.to_numpy()
    starts = np.ones(len(sales), dtype=bool)
    starts[1:] = (store[1:] != store[:-1]) | (product[1:] != product[:-1])
    steps = np.diff(sales["date"].to_numpy()) != np.timedelta64(1, "D")
    broken = int((steps & ~starts[1:]).sum())
    if broken:
        raise DataValidationError(
            f"Features need one row per product, store and day; found {broken} gap(s) or repeat(s)"
        )
    return starts.cumsum()


def _aligned(result: pd.Series, sales: pd.DataFrame) -> pd.Series:
    """Drop the series level that grouped rolling adds; rows are already in series order."""
    return pd.Series(result.to_numpy(dtype="float32"), index=sales.index)
