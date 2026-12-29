"""Record the saved backtest and final test results in MLflow. Nothing is trained or evaluated.

There is one MLflow run per model, evaluation and product scope. A run carries a fingerprint of its content,
so recording the same results again adds nothing, and changed results become new runs.
"""

import hashlib
import json
import logging
import math
import os
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError
from demandiq.evaluation.backtest_report import BASELINE, UNTUNED
from demandiq.evaluation.quantile_backtest import ERRORS
from demandiq.evaluation.weekly_backtest import BLEND, WeeklyLightGbm
from demandiq.forecasting.quantiles import INTERVALS
from demandiq.storage import replacing

logger = logging.getLogger(__name__)

METRICS = ("mae", "rmse", "wape", "mase", "rmsse", "weighted_rmsse", "bias", "bias_share")


def record_runs(settings: Settings, store: str) -> tuple[Path, str]:
    """Add the results that MLflow does not have yet; return its directory and a text summary."""
    runs = collect_runs(settings, store)
    directory = settings.data_dir / "mlflow"
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param, RunTag

    client = MlflowClient(tracking_uri=f"sqlite:///{(directory / 'mlflow.db').as_posix()}")
    name = f"m5_{store}"
    experiment = client.get_experiment_by_name(name)
    identity = experiment.experiment_id if experiment else client.create_experiment(
        name, artifact_location=(directory / "artifacts" / name).as_uri())
    known, token = {}, None
    while token is None or token:
        page = client.search_runs([identity], page_token=token)
        known |= {run.data.tags["content"]: run.info.run_id for run in page if "content" in run.data.tags}
        token = page.token or ""
    rows, added = [], 0
    for run in runs:
        content = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
        if content not in known:
            created = client.create_run(identity, run_name=run["name"])
            known[content] = created.info.run_id
            client.log_batch(
                created.info.run_id,
                metrics=[Metric(key, value, created.info.start_time, step) for key, value, step in run["metrics"]],
                params=[Param(key, str(value)) for key, value in run["params"].items()],
                tags=[RunTag(key, value) for key, value in run["tags"].items()])
            # Written last: a run without it was interrupted and is recorded again.
            client.set_tag(created.info.run_id, "content", content)
            client.set_terminated(created.info.run_id)
            added += 1
        rows.append({"run": run["name"], "run_id": known[content], **run["tags"]})
    with replacing(settings.reports_dir / name / "monitoring" / "mlflow_runs.csv") as partial:
        pd.DataFrame(rows).to_csv(partial, index=False)
    return directory, (f"{len(runs)} results of store {store}: {added} recorded now, "
                       f"{len(runs) - added} already in MLflow\n")


def collect_runs(settings: Settings, store: str) -> list[dict]:
    """Name, tags, params and metrics of every saved result. Metrics have a key, value and step."""
    name = f"m5_{store}"
    backtests = settings.backtests_dir / name
    holdout = backtests / "holdout"
    try:
        windows = pd.read_csv(backtests / "lstm" / "metrics_by_window.csv")
        summary = pd.read_csv(backtests / "lstm" / "summary.csv")
        past_intervals = pd.read_csv(backtests / "quantiles" / "metrics.csv")
        test = pd.read_csv(holdout / "metrics.csv")
        test_intervals = pd.read_csv(holdout / "interval_metrics.csv")
        frozen = json.loads((holdout / "frozen.json").read_text(encoding="utf-8"))
        tuned = json.loads((settings.models_dir / name / "run.json").read_text(encoding="utf-8"))
        record = json.loads((holdout / "lstm" / "window.json").read_text(encoding="utf-8"))
        periods = {path.parent.name: json.loads(path.read_text(encoding="utf-8"))
                   for path in sorted((backtests / "windows").glob("*/window.json"))}
    except (OSError, ValueError) as exc:
        raise DatasetError(
            f"Saved results of store {store} are missing or damaged: {exc}. The commands up to "
            "`python -m demandiq evaluate-holdout` make them") from exc

    chosen = {item["model"]: item["settings"] for item in tuned["models"]} | {
        "lstm": {**frozen["lstm"]["settings"], "epochs": frozen["lstm"]["epochs"]},
        WeeklyLightGbm.name: {f"week_{week}": value for week, value in frozen[WeeklyLightGbm.name].items()},
        BLEND: {"parts": [WeeklyLightGbm.name, BASELINE], "weights": [0.5, 0.5]}}
    names = sorted(windows["window"].unique())
    shared = {"horizon": frozen["horizon"], "training_days": frozen["training_days"] or "all",
              "data_sha256": frozen["data"]}
    first = min(item["training_start"] for item in periods.values())
    runs = []
    for (scope, model), rows in windows.groupby(["scope", "model"]):
        mean = summary[(summary["scope"] == scope) & (summary["model"] == model) & (summary["windows"] == UNTUNED)]
        metrics = _metrics(rows, [names.index(window) + 1 for window in rows["window"]])
        metrics += [(f"{key}_mean", *item[1:]) for key in METRICS
                    for item in _metrics(mean.rename(columns={f"{key}_mean": "value"}), [0], ("value",))]
        if scope == "all_products" and model == frozen["default_model"]:
            parts = past_intervals[(past_intervals["method"] == ERRORS) & (past_intervals["grouping"] == "window")]
            metrics += _coverage(parts, [names.index(window) + 1 for window in parts["group"]])
        runs.append(_run(
            "backtest", model, scope, chosen.get(model, {}), metrics, {
                **shared, "training_start": first,
                "training_end": f"{names[0]} to {names[-1]}, the day before each window",
                "period_start": names[0], "period_end": max(item["end"] for item in periods.values()),
                "windows": ", ".join(names), "tuning_window": tuned["tuning"]["start"],
                "means": UNTUNED}))
    for _, row in test.iterrows():
        rows = row.to_frame().T
        metrics = _metrics(rows, [0])
        if row["model"] == frozen["default_model"]:
            parts = test_intervals[test_intervals["grouping"] == "overall"]
            metrics += _coverage(parts, [0] * len(parts))
        runs.append(_run(
            "final test", row["model"], "all_products", chosen.get(row["model"], {}), metrics, {
                **shared, "training_start": first, "training_end": record["training_end"],
                "period_start": record["window"], "period_end": record["end"]}))
    return runs


def _run(evaluation: str, model: str, scope: str, chosen: dict, metrics: list, params: dict) -> dict:
    return {
        "name": f"{evaluation}: {model}" + ("" if scope == "all_products" else f" ({scope})"),
        "tags": {"evaluation": evaluation, "model": model, "scope": scope, "source": "saved results"},
        "params": {**params, **{f"setting.{key}": json.dumps(value) for key, value in chosen.items()}},
        "metrics": metrics}


def _metrics(rows: pd.DataFrame, steps: list[int], names: tuple[str, ...] = METRICS) -> list[tuple]:
    """Missing values are left out, because MLflow has no way to state them."""
    return [(name, float(value), step) for name in names if name in rows
            for value, step in zip(rows[name], steps) if not math.isnan(float(value))]


def _coverage(rows: pd.DataFrame, steps: list[int]) -> list[tuple]:
    return [(f"{kind}_coverage_{percent}", float(value), step) for percent in INTERVALS
            for kind, value, step in zip(rows["kind"], rows[f"coverage_{percent}"], steps)]
