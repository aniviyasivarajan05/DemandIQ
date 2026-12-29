"""Checks of the latest data and forecasts of one M5 store, each with pass, warning or fail.

Nothing is trained or tuned. The latest forecasts whose sales are known are those of the final
evaluation, and they are compared with the backtest windows before it. Limits are usual conventions or
come from the backtests. They were set before looking at the results and must not be moved to make a
check pass.
"""

import json
import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError
from demandiq.evaluation.quantile_backtest import ERRORS
from demandiq.forecasting.quantiles import INTERVALS
from demandiq.storage import load_processed, replacing

logger = logging.getLogger(__name__)

PASS, WARNING, FAIL = "pass", "warning", "fail"
RECENT_DAYS, REFERENCE_DAYS = 28, 364
# The population stability index: below 0.1 is usually read as no change, above 0.25 as a large one.
PSI_LIMITS = (0.1, 0.25)
COVERAGE_LIMITS = (0.02, 0.05)  # Distance from the target coverage.
PRODUCT_LIMITS = (0.05, 0.20)  # Relative change of the number of products on sale.
MISSING_PRICE_LIMITS = (0.01, 0.05)
UNIT_EDGES = [-np.inf, 0, 1, 2, 5, 10, 20, np.inf]
COLUMNS = ["date", "product_id", "category", "units_sold", "price", "is_listed"]


@dataclass(frozen=True)
class Check:
    group: str
    name: str
    status: str
    value: float
    limits: str
    message: str


def monitor_store(settings: Settings, store: str) -> tuple[Path, str]:
    """Run every check; return the report directory and a text summary."""
    name = f"m5_{store}"
    last = load_processed(settings, name, ["date"])["date"].max()
    sales = load_processed(
        settings, name, COLUMNS, [("date", ">", last - pd.Timedelta(days=RECENT_DAYS + REFERENCE_DAYS))])
    recent = sales["date"] > last - pd.Timedelta(days=RECENT_DAYS)
    quality = settings.processed_dir / f"{name}_quality.json"
    checks = [
        *check_report(quality),
        *check_quality(sales[recent], sales[~recent]),
        *check_drift(sales[recent], sales[~recent])]
    backtests = settings.backtests_dir / name
    period = []
    for kind in ("daily", "total"):
        latest, past = (_read(backtests / folder / f"{kind}_quantiles.parquet", command) for folder, command in (
            ("holdout", "evaluate-holdout"), ("quantiles", "forecast-quantiles")))
        past = past[past["method"] == ERRORS]
        if kind == "daily":
            checks += check_errors(latest, past)
            period = [f"{day:%Y-%m-%d}" for day in (latest["date"].min(), latest["date"].max())]
        else:
            latest, past = (rows[rows["days"] == rows["days"].max()] for rows in (latest, past))
        checks += check_coverage(latest, past, "daily sales" if kind == "daily" else "28-day totals")
    directory = settings.reports_dir / name / "monitoring"
    summary = describe(store, last, period, checks)
    with replacing(directory / "summary.md") as partial:
        partial.write_text(summary, encoding="utf-8")
    with replacing(directory / "checks.csv") as partial:
        pd.DataFrame(map(asdict, checks)).to_csv(partial, index=False)
    for check in checks:
        if check.status != PASS:
            logger.warning("%s: %s, %s: %s", store, check.status, check.name, check.message)
    return directory, summary


def read_status(settings: Settings, store: str) -> str:
    checks = pd.read_csv(settings.reports_dir / f"m5_{store}" / "monitoring" / "checks.csv")
    return worst(checks["status"])


def worst(statuses: Iterable[str]) -> str:
    return max(statuses, key=(PASS, WARNING, FAIL).index)


def _read(path: Path, command: str) -> pd.DataFrame:
    if not path.is_file():
        raise DatasetError(f"Saved results not found: {path}. Run `python -m demandiq {command}` first")
    return pd.read_parquet(path)


def grade(value: float, limits: tuple[float, float]) -> str:
    """Up to the first limit passes, up to the second warns. A missing value fails."""
    return PASS if value <= limits[0] else WARNING if value <= limits[1] else FAIL


# Data quality


def check_report(path: Path) -> list[Check]:
    """The result of the checks made when the dataset was converted."""
    if not path.is_file():
        raise DatasetError(f"Quality report not found: {path}. Run `python -m demandiq ingest-m5` first")
    report = json.loads(path.read_text(encoding="utf-8"))
    errors = sum(issue["count"] for issue in report.get("issues", []) if issue["severity"] == "error")
    return [Check("data quality", "conversion report", PASS if report["passed"] else FAIL, errors,
                  "no errors", f"{errors:,} rows with errors")]


def check_quality(recent: pd.DataFrame, reference: pd.DataFrame) -> list[Check]:
    """Whether the recent days are complete and plausible."""
    group, listed = "data quality", recent[recent["is_listed"]]
    days = pd.date_range(recent["date"].max() - pd.Timedelta(days=RECENT_DAYS - 1), recent["date"].max())
    absent = len(days.difference(recent["date"].unique()))
    repeated = int(recent.duplicated(["date", "product_id"]).sum())
    units = recent["units_sold"]
    wrong = int((units.isna() | (units < 0) | (units % 1 != 0)).sum())
    checks = [
        Check(group, name, FAIL if count else PASS, count, "none", f"{count:,} {what} in the last {RECENT_DAYS} days")
        for name, count, what in (
            ("missing days", absent, "days without rows"), ("repeated rows", repeated, "repeated product days"),
            ("invalid units", wrong, "missing, negative or fractional sales"))]
    now, before = (rows[rows["is_listed"]].groupby("date").size().mean() for rows in (recent, reference))
    change = abs(now / before - 1)
    missing = listed["price"].isna().mean()
    return [
        *checks,
        Check(group, "products on sale", grade(change, PRODUCT_LIMITS), change, _limits(PRODUCT_LIMITS),
              f"{now:,.0f} a day, {before:,.0f} in the year before"),
        Check(group, "missing prices", grade(missing, MISSING_PRICE_LIMITS), missing,
              _limits(MISSING_PRICE_LIMITS), f"{missing:.1%} of the rows of products on sale")]


# Input drift


def stability_index(recent: pd.Series, reference: pd.Series) -> float:
    """Population stability index of two samples of group labels: 0 if their shares are equal."""
    shares = pd.concat(
        [recent.value_counts(normalize=True), reference.value_counts(normalize=True)], axis=1).fillna(0)
    now, before = shares.clip(lower=1e-4).to_numpy().T  # An empty group would make it infinite.
    return float(((now - before) * np.log(now / before)).sum())


def check_drift(recent: pd.DataFrame, reference: pd.DataFrame) -> list[Check]:
    """Compare the last weeks with the year before them."""
    group = "input drift"
    recent, reference = (rows[rows["is_listed"]] for rows in (recent, reference))
    edges = np.unique(reference["price"].quantile(np.linspace(0, 1, 11)).to_numpy())
    edges[0], edges[-1] = -np.inf, np.inf
    samples = {
        "units per product and day": [pd.cut(rows["units_sold"], UNIT_EDGES).astype(str) for rows in (recent, reference)],
        "prices": [pd.cut(rows["price"], edges).astype(str) for rows in (recent, reference)],
        "sales by category": [
            rows.loc[rows.index.repeat(rows["units_sold"].fillna(0).clip(lower=0).astype(int)), "category"].astype(str)
            for rows in (recent, reference)]}
    checks = []
    for name, (now, before) in samples.items():
        value = stability_index(now, before)
        checks.append(Check(group, name, grade(value, PSI_LIMITS), value, _limits(PSI_LIMITS, "{:g}"),
                            f"stability index {value:.3f} against the year before"))
    # The level of sales, against the earlier periods of the same length.
    period = (reference["date"].max() - reference["date"]).dt.days // RECENT_DAYS
    daily = reference.groupby(period)["units_sold"].sum() / reference.groupby(period)["date"].nunique()
    level = recent["units_sold"].sum() / recent["date"].nunique()
    return [*checks, check_range(group, "units sold per day", level, daily, "{:,.0f}", both_sides=True)]


# Forecasts


def check_range(
    group: str, name: str, value: float, past: Iterable[float], number: str, both_sides: bool
) -> Check:
    """Pass inside the range of past periods, warn up to one more range beyond it, fail further out.

    With `both_sides` False, only a value above the range counts, as for an error.
    """
    past = np.asarray(list(past), dtype="float64")
    low, high = past.min(), past.max()
    # A few similar periods would otherwise make a range too narrow for any new one.
    width = max(high - low, 0.05 * max(abs(low), abs(high)))
    beyond = max(value - high, low - value if both_sides else -np.inf)
    text = f"{number.format(low)} to {number.format(high)}"
    return Check(group, name, grade(beyond, (0, width)), value, text,
                 f"{number.format(value)}, {len(past)} earlier periods had {text}")


def measure_errors(rows: pd.DataFrame) -> dict[str, float]:
    error, sold = rows["forecast"] - rows["units_sold"], rows["units_sold"].sum()
    return {"wape": error.abs().sum() / sold, "rmse": np.sqrt((error**2).mean()), "bias": error.sum() / sold}


def check_errors(latest: pd.DataFrame, past: pd.DataFrame) -> list[Check]:
    """Error and bias of the latest forecasts against the range of the backtest windows.

    Both have one row per product and day with forecast, units_sold and window.
    """
    now = measure_errors(latest)
    before = pd.DataFrame([measure_errors(rows) for _, rows in past.groupby("window")])
    names = {"wape": ("absolute error, share of sales", "{:.1%}"), "rmse": ("RMSE in units", "{:.3f}"),
             "bias": ("bias, share of sales", "{:+.1%}")}
    return [check_range("forecast", label, now[key], before[key], number, both_sides=key == "bias")
            for key, (label, number) in names.items()]


def coverage(rows: pd.DataFrame, percent: int) -> float:
    low, high = INTERVALS[percent]
    return float(rows["units_sold"].between(rows[low], rows[high]).mean())


def check_coverage(latest: pd.DataFrame, past: pd.DataFrame, what: str) -> list[Check]:
    """Share of products and periods whose sales lie inside each interval, against its target."""
    checks = []
    for percent in INTERVALS:
        value = coverage(latest, percent)
        gap = round(abs(value - percent / 100), 9)
        checks.append(Check(
            "interval coverage", f"{percent}% interval, {what}", grade(gap, COVERAGE_LIMITS), value,
            f"{percent}%, warning beyond {COVERAGE_LIMITS[0] * 100:.0f} points, fail beyond {COVERAGE_LIMITS[1] * 100:.0f}",
            f"covers {value:.1%}, {coverage(past, percent):.1%} in the backtest"))
    return checks


def _limits(limits: tuple[float, float], number: str = "{:.0%}") -> str:
    return f"warning above {number.format(limits[0])}, fail above {number.format(limits[1])}"


def describe(store: str, last: pd.Timestamp, period: list[str], checks: list[Check]) -> str:
    lines = [
        f"# Monitoring of store {store}: {worst(check.status for check in checks)}", "",
        f"Data until {last:%Y-%m-%d}: the last {RECENT_DAYS} days against the {REFERENCE_DAYS} before them.",
        f"Forecasts of {' to '.join(period)}, the latest period whose sales are known, against the backtest.", "",
        "| Status | Group | Check | Result | Limits |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {check.status} | {check.group} | {check.name} | {check.message} | {check.limits} |"
              for check in checks]
    return "\n".join(lines) + "\n"
