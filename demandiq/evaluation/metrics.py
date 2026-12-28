"""Forecast accuracy metrics, compared on identical products and dates."""

import numpy as np
import pandas as pd

from demandiq.errors import DataValidationError

SERIES = ["store_id", "product_id"]
ROW = [*SERIES, "date"]


def rmsse_scale(history: np.ndarray) -> float:
    """Mean squared day-to-day change in the history: the RMSSE denominator.

    It is missing when the history has under two days or never changes, because the forecast
    error then has nothing to be compared with.
    """
    if len(history) < 2:
        return float("nan")
    scale = float(np.mean(np.diff(history) ** 2))
    return scale if scale > 0 else float("nan")


def mase_scale(history: np.ndarray) -> float:
    """Mean absolute day-to-day change in the history: the MASE denominator.

    It is missing in the same cases as the RMSSE denominator.
    """
    if len(history) < 2:
        return float("nan")
    scale = float(np.mean(np.abs(np.diff(history))))
    return scale if scale > 0 else float("nan")


def score(forecasts: pd.DataFrame, actuals: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """Return one row of metrics per model.

    MAE, RMSE, WAPE and bias pool every product and day. `bias` is the mean of forecast minus
    actual, so a positive value means over-forecasting; `bias_share` divides the total by actual
    units. WAPE and `bias_share` are missing if nothing was sold. MASE and RMSSE are plain averages
    over products, leaving out those without a scale, which `rmsse_excluded` counts.

    `actuals` has the columns store_id, product_id, date and units_sold; `scales` has store_id,
    product_id, scale (for RMSSE) and absolute_scale (for MASE). If it also has revenue, the result
    includes `weighted_rmsse`: the average RMSSE weighted by revenue, over the same products as
    RMSSE. It is missing if those products had no revenue.
    """
    _require_same_rows(forecasts)
    rows = forecasts.merge(actuals[[*ROW, "units_sold"]], on=ROW, how="left", validate="m:1")
    if rows["units_sold"].isna().any():
        raise DataValidationError(
            f"{int(rows['units_sold'].isna().sum())} forecast rows have no actual sales"
        )
    rows["error"] = rows["forecast"] - rows["units_sold"]
    results = []
    for model, group in rows.groupby("model", sort=False):
        error, sold = group["error"], group["units_sold"].sum()
        errors = pd.DataFrame({"mse": error**2, "mae": error.abs()})
        by_series = errors.groupby([group[name] for name in SERIES]).mean().reset_index()
        by_series = by_series.merge(scales, on=SERIES, how="left")
        absolute = by_series["absolute_scale"]
        mase = by_series["mae"] / absolute.where(absolute > 0)
        rmsse = np.sqrt(by_series["mse"] / by_series["scale"].where(by_series["scale"] > 0))
        result = {
            "model": model, "series": len(by_series), "rows": len(group),
            "mae": error.abs().mean(), "rmse": np.sqrt((error**2).mean()),
            "wape": error.abs().sum() / sold if sold else np.nan,
            "mase": mase.mean(), "rmsse": rmsse.mean(), "bias": error.mean(),
            "bias_share": error.sum() / sold if sold else np.nan,
            "rmsse_excluded": int(rmsse.isna().sum()),
        }
        if "revenue" in by_series:
            weights = by_series["revenue"].where(rmsse.notna())
            total = weights.sum()
            result["weighted_rmsse"] = (rmsse * weights).sum() / total if total > 0 else np.nan
        results.append(result)
    return pd.DataFrame(results)


def _require_same_rows(forecasts: pd.DataFrame) -> None:
    """Models are comparable only if each has one forecast for the same products and dates."""
    if forecasts.duplicated([*ROW, "model"]).any():
        raise DataValidationError("A model has more than one forecast for a product and date")
    models = forecasts["model"].nunique()
    if (forecasts.groupby(ROW, observed=True)["model"].size() != models).any():
        raise DataValidationError("The models do not cover the same products and dates")


def pinball_loss(actual, quantile, level: float):
    """Loss of a quantile forecast: `level` per unit too low, 1 - `level` per unit too high."""
    difference = np.asarray(actual, dtype="float64") - np.asarray(quantile, dtype="float64")
    return np.maximum(level * difference, (level - 1) * difference)


def score_quantiles(
    rows: pd.DataFrame, levels: dict[str, float], intervals: dict[int, tuple[str, str]]
) -> dict[str, float]:
    """Pinball loss per quantile and their mean, and coverage and mean width per interval.

    An interval covers a sale that equals one of its ends. Sales are whole numbers and may equal a
    quantile, so the shares strictly below and at or below each quantile are both returned.
    """
    actual = rows["units_sold"].to_numpy("float64")
    result = {"rows": len(rows)}
    losses = {name: pinball_loss(actual, rows[name], level).mean() for name, level in levels.items()}
    result["pinball"] = float(np.mean(list(losses.values())))
    for percent, (low, high) in intervals.items():
        lower, upper = rows[low].to_numpy(), rows[high].to_numpy()
        result[f"coverage_{percent}"] = ((actual >= lower) & (actual <= upper)).mean()
        result[f"width_{percent}"] = (upper - lower).mean()
    for name in levels:
        result[f"pinball_{name}"] = losses[name]
        result[f"below_{name}"] = (actual < rows[name].to_numpy()).mean()
        result[f"at_or_below_{name}"] = (actual <= rows[name].to_numpy()).mean()
    return result
