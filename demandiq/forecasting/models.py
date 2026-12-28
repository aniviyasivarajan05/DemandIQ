"""Statistical forecasting models behind one interface.

Every model receives the past daily sales of one series, oldest first, and returns one value
per future day. A model that cannot produce a forecast raises ModelError with the reason.
"""

import warnings
from typing import Protocol

import numpy as np

SEASON = 7
# ETS and ARIMA estimate weekly effects, which needs several complete weeks.
MIN_FIT_DAYS = 56


class ModelError(Exception):
    """A model cannot forecast a series. The caller falls back to a simpler model."""


class Model(Protocol):
    name: str

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray: ...


class Naive:
    """Repeat the last day."""

    name = "naive"

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray:
        _require_days(history, 1)
        return np.full(horizon, history[-1])


class SeasonalNaive:
    """Repeat the last week."""

    name = "seasonal_naive"

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray:
        _require_days(history, SEASON)
        return np.resize(history[-SEASON:], horizon)


class MovingAverage:
    """Repeat the mean of the last 28 days."""

    name = "moving_average_28"
    window = 28

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray:
        _require_days(history, self.window)
        return np.full(horizon, history[-self.window:].mean())


class Ets:
    """Exponential smoothing with an additive weekly pattern and no trend.

    The pattern is additive because daily sales contain zeros, which rule out multiplicative
    effects.
    """

    name = "ets"

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        _require_fittable(history)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ExponentialSmoothing(
                history, seasonal="add", seasonal_periods=SEASON,
                initialization_method="estimated",
            ).fit()
        if not fitted.mle_retvals.success:
            raise ModelError("did not converge")
        return fitted.forecast(horizon)


class Arima:
    """ARIMA(1,0,1)(0,1,1) with a weekly season. The order is fixed, not tuned."""

    name = "arima"

    def forecast(self, history: np.ndarray, horizon: int) -> np.ndarray:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        _require_fittable(history)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(
                history, order=(1, 0, 1), seasonal_order=(0, 1, 1, SEASON)
            ).fit(disp=False, maxiter=200)
        if not fitted.mle_retvals["converged"]:
            raise ModelError("did not converge")
        return fitted.forecast(horizon)


SIMPLE_MODELS: tuple[Model, ...] = (Naive(), SeasonalNaive(), MovingAverage())
FITTED_MODELS: tuple[Model, ...] = (Ets(), Arima())


def _require_days(history: np.ndarray, days: int) -> None:
    if len(history) < days:
        raise ModelError(f"needs {days} days of history")


def _require_fittable(history: np.ndarray) -> None:
    _require_days(history, MIN_FIT_DAYS)
    if not history.any():
        raise ModelError("history is all zero")
