"""One Prefect flow that runs the M5 commands in order and skips the steps that are finished.

A step is finished if its files exist and neither they nor its inputs have changed since. This is
recorded in `pipeline/m5_<store>.json` in the data directory.

Models are never tuned again. The steps up to the backtests are protected: they run only while they
have no results, and changed inputs stop the pipeline instead. The final evaluation is only checked,
never run, because its period may be used once.
"""

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from demandiq.analytics.pricing_reports import report_elasticity
from demandiq.analytics.report import explore_store
from demandiq.config import Settings
from demandiq.errors import ConfigurationError, DatabaseError, DatasetError, DemandIQError
from demandiq.evaluation.backtest import backtest_store, file_hash, is_finished
from demandiq.evaluation.quantile_backtest import backtest_quantiles
from demandiq.evaluation.weekly_backtest import backtest_weekly, load_record
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting.ml_pipeline import train_store
from demandiq.forecasting.pipeline import forecast_store
from demandiq.ingestion.m5 import CALENDAR_FILE, PRICES_FILE, SALES_FILE
from demandiq.ingestion.m5_pipeline import ingest_store
from demandiq.inventory.pipeline import analyze_inventory, write_samples
from demandiq.inventory.planning import recommend_orders, run_scenarios, simulate_policies
from demandiq.inventory.stock import stock_path
from demandiq.monitoring import monitor_store
from demandiq.storage import processed_path, replacing
from demandiq.tracking import record_runs

logger = logging.getLogger(__name__)

HOLDOUT, SAMPLE, LOAD = "check-holdout", "sample-stock", "load-database"
RETRY_SECONDS = (10, 60)
RUN, SKIP, ADOPT = "run", "skip", "adopt"


@dataclass(frozen=True)
class Step:
    """`settings` are the values that change the result, `reads` and `writes` its files."""

    name: str
    run: Callable[[Settings, str], object]
    reads: tuple[Path, ...]
    writes: tuple[Path, ...]
    settings: dict
    protected: bool = False


def make_steps(settings: Settings, store: str) -> list[Step]:
    """The steps of one store, in the order in which they run."""
    name = f"m5_{store}"
    raw = {file: settings.m5_dir / file for file in (CALENDAR_FILE, SALES_FILE, PRICES_FILE)}
    sales = processed_path(settings, name)
    features = settings.features_dir / f"{name}.parquet"
    reports, forecasts = settings.reports_dir / name, settings.forecasts_dir / name
    models, backtests = settings.models_dir / name, settings.backtests_dir / name
    holdout, future = backtests / "holdout", forecasts / "future"
    inventory, stock = settings.inventory_dir / name, stock_path(settings, store)
    windows = "metrics_by_window.csv"

    training = {"horizon": settings.forecast_horizon, "training_days": settings.training_days}
    model = {**training, "default_model": settings.default_model}
    planning = {**model, "assumptions": asdict(settings.assumptions)}
    simulating = {**planning, "runs": settings.simulation_runs, "days": settings.simulation_days}
    planned = (inventory / "products.csv", future / "total_quantiles.parquet", stock)
    return [
        Step("ingest-m5", ingest_store, tuple(raw.values()),
             (sales, settings.processed_dir / f"{name}_quality.json"), {}, protected=True),
        Step("explore", explore_store, (sales,), (reports / "daily.csv", reports / "products.csv"), {}),
        Step("build-features", build_store_features, (sales,), (features,),
             {"horizon": settings.forecast_horizon}, protected=True),
        Step("forecast", forecast_store, (sales,),
             (forecasts / "metrics.csv", forecasts / "sample.csv", forecasts / "product_forecasts.parquet"),
             {"horizon": settings.forecast_horizon}, protected=True),
        Step("train-models", train_store, (sales, features, forecasts / "sample.csv"),
             (models / "run.json", models / "forecasts.parquet"), training, protected=True),
        Step("backtest", backtest_store, (sales, features, forecasts / "sample.csv", models / "run.json"),
             (backtests / windows, backtests / "summary.csv"), training, protected=True),
        Step("backtest-weekly", backtest_weekly, (sales, backtests / windows, models / "run.json"),
             (backtests / "weekly" / windows, backtests / "weekly" / "summary.csv"), training,
             protected=True),
        Step("forecast-quantiles", backtest_quantiles, (sales, backtests / "weekly" / windows),
             tuple(backtests / "quantiles" / file for file in (
                 "daily_quantiles.parquet", "total_quantiles.parquet", "metrics.csv")), model,
             protected=True),
        Step("backtest-lstm", _backtest_lstm, (sales, backtests / "weekly" / windows),
             (backtests / "lstm" / windows, backtests / "lstm" / "summary.csv"), training,
             protected=True),
        Step(HOLDOUT, check_holdout, (), (), {}),
        Step(SAMPLE, _sample_stock, (), (stock,), {}),
        Step("inventory", analyze_inventory,
             (sales, stock, holdout / "frozen.json", holdout / "daily_quantiles.parquet",
              raw[CALENDAR_FILE], raw[PRICES_FILE]),
             (inventory / "products.csv", *(future / file for file in (
                 "window.json", "daily_quantiles.parquet", "total_quantiles.parquet",
                 "past_totals.parquet"))), planning),
        Step("recommend", recommend_orders, planned,
             tuple(inventory / "recommendations" / file for file in (
                 "recommendations.csv", "newsvendor.csv", "assumptions.csv")), planning),
        Step("simulate", simulate_policies, planned,
             (inventory / "simulation" / "comparison.csv", inventory / "simulation" / "assumptions.csv"),
             simulating),
        Step("scenarios", run_scenarios, planned,
             (inventory / "scenarios" / "scenarios.csv", inventory / "scenarios" / "assumptions.csv"),
             simulating),
        Step("elasticity", report_elasticity, (sales,),
             (reports / "elasticity" / "products.csv", reports / "elasticity" / "departments.csv"), {}),
        Step("monitor", monitor_store,
             (sales, settings.processed_dir / f"{name}_quality.json",
              *(folder / f"{kind}_quantiles.parquet" for folder in (holdout, backtests / "quantiles")
                for kind in ("daily", "total"))),
             (reports / "monitoring" / "checks.csv",), model),
        Step("record-runs", record_runs,
             (models / "run.json", backtests / "lstm" / windows, backtests / "lstm" / "summary.csv",
              backtests / "quantiles" / "metrics.csv", holdout / "metrics.csv",
              holdout / "interval_metrics.csv", holdout / "frozen.json"),
             (reports / "monitoring" / "mlflow_runs.csv",), {}),
    ]


def _backtest_lstm(settings: Settings, store: str) -> object:
    # Imported here because loading PyTorch takes seconds that a skipped step does not need.
    from demandiq.evaluation.lstm_backtest import backtest_lstm

    return backtest_lstm(settings, store)


def _sample_stock(settings: Settings, store: str) -> object:
    return write_samples(replace(settings, m5_stores=(store,)))


def check_holdout(settings: Settings, store: str) -> None:
    """Check that the final evaluation was made and still belongs to these models. Never runs it."""
    from demandiq.evaluation.holdout import freeze, keep_frozen

    backtests = settings.backtests_dir / f"m5_{store}"
    folder = backtests / "holdout"
    needed = [folder / file for file in (
        "frozen.json", "metrics.csv", "forecasts.parquet", "daily_quantiles.parquet",
        "total_quantiles.parquet")]
    if any(not path.is_file() for path in needed):
        raise DatasetError(
            f"The final evaluation is not in {folder}. The pipeline never runs it, because its period may "
            "be used only once. If all models are final, run `python -m demandiq evaluate-holdout`, "
            "then the pipeline again")
    # The file exists, so this only compares it with the present settings, data and code.
    fingerprint = keep_frozen(needed[0], freeze(settings, f"m5_{store}", backtests))
    for record in (folder / "lstm", *sorted((folder / "weekly").glob("week_*"))):
        if load_record(record)["fingerprint"] != fingerprint or not is_finished(record, fingerprint):
            raise DatasetError(f"{record} does not belong to the frozen settings or was changed")


# What to do with a step


def make_inputs(step: Step) -> str:
    content = [step.settings, [file_hash(path) for path in step.reads]]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def make_outputs(step: Step) -> list[str]:
    return [file_hash(path) for path in step.writes]


def decide(step: Step, record: dict | None, rerun: bool = False) -> tuple[str, str]:
    """Return what to do and why. Refuses to replace the results of a protected step."""
    if step.name == HOLDOUT:
        return RUN, "checked every time"
    exist = [path.is_file() for path in step.writes]
    if rerun:
        if step.protected:
            raise ConfigurationError(
                f"{step.name} is protected, because it would change or tune the models. To do so on "
                f"purpose, run `python -m demandiq {step.name}`")
        return RUN, "asked for"
    if step.name == SAMPLE and exist[0]:
        # It may be real stock, or simulated stock that later results are based on.
        return SKIP, "there is a stock file"
    if not all(exist):
        return RUN, "it was interrupted" if any(exist) else "it has no results"
    if record is None:
        if step.protected:
            # Its command checks the fingerprint of each saved model, but would train again if one differs.
            return ADOPT, "it was finished by its own command"
        newest = max((path.stat().st_mtime for path in step.reads if path.is_file()), default=0)
        if newest <= min(path.stat().st_mtime for path in step.writes):
            return ADOPT, "it was finished by its own command"
        return RUN, "its inputs are newer than its results"
    changed = [name for name, now in (("inputs", make_inputs(step)), ("results", make_outputs(step)))
               if record[name] != now]
    if not changed:
        return SKIP, "nothing has changed"
    if step.protected:
        raise ConfigurationError(
            f"The {' and '.join(changed)} of {step.name} have changed since it finished. The pipeline does not "
            f"train or tune models again. Undo the change, or run `python -m demandiq {step.name}` and the "
            "later commands yourself and delete the record of the pipeline")
    return RUN, f"its {' and '.join(changed)} have changed"


class Records:
    """What the pipeline finished for one store."""

    def __init__(self, settings: Settings, store: str):
        self.path = settings.data_dir / "pipeline" / f"m5_{store}.json"
        try:
            self.steps = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}
        except (OSError, ValueError) as exc:
            raise DatasetError(f"Cannot read the pipeline record {self.path}: {exc}") from exc

    def save(self, name: str, **values) -> None:
        self.steps[name] = {**values, "finished_at": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"}
        with replacing(self.path) as partial:
            partial.write_text(json.dumps(self.steps, indent=2) + "\n", encoding="utf-8")


def plan(settings: Settings, rerun: Collection[str] = ()) -> list[tuple[str, str, str, str]]:
    """Store, step, action and reason, without running anything.

    Later steps can still change, because they depend on what the earlier ones will write.
    """
    rows = []
    for store in settings.m5_stores:
        records = Records(settings, store)
        for step in make_steps(settings, store):
            rows.append((store, step.name, *decide(step, records.steps.get(step.name), step.name in rerun)))
    return rows


def run_step(settings: Settings, store: str, name: str, rerun: bool = False) -> str:
    """Run one step if needed; return what was done."""
    step = next(item for item in make_steps(settings, store) if item.name == name)
    records = Records(settings, store)
    action, why = decide(step, records.steps.get(name), rerun)
    if action == SKIP:
        logger.info("%s, %s: skipped, %s", store, name, why)
        return action
    started = time.perf_counter()
    inputs = make_inputs(step)
    if action == RUN:
        logger.info("%s, %s: started, %s", store, name, why)
        step.run(settings, store)
        missing = [str(path) for path in step.writes if not path.is_file()]
        if missing:
            raise DatasetError(f"{name} finished without writing {', '.join(missing)}")
        logger.info("%s, %s: finished in %.1f seconds", store, name, time.perf_counter() - started)
    else:
        logger.info("%s, %s: existing results accepted, %s", store, name, why)
    records.save(name, inputs=inputs, results=make_outputs(step),
                 seconds=round(time.perf_counter() - started, 1), accepted=action == ADOPT)
    return action


def load_results(settings: Settings, rerun: bool = False) -> str:
    """Load the database, unless it still holds the load of these results."""
    if not settings.database_url:
        logger.warning("%s: skipped, DEMANDIQ_DATABASE_URL is not set", LOAD)
        return SKIP
    from demandiq.database.load import load_database, loaded_version

    path = settings.data_dir / "pipeline" / f"{LOAD}.json"
    # Everything the loader may read, apart from the raw data and the records of the pipeline.
    files = sorted(
        file for folder in (settings.processed_dir, settings.reports_dir, settings.backtests_dir,
                            settings.models_dir, settings.forecasts_dir, settings.inventory_dir)
        for file in folder.rglob("*") if file.suffix in (".csv", ".json", ".parquet"))
    results = hashlib.sha256(json.dumps(
        [settings.m5_stores, [(file.relative_to(settings.data_dir).as_posix(), file_hash(file)) for file in files]]
    ).encode()).hexdigest()
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    version = loaded_version(settings)
    if not rerun and version and saved == {"results": results, "version": version}:
        logger.info("%s: skipped, the database already holds these results", LOAD)
        return SKIP
    logger.info("%s: started", LOAD)
    done = load_database(settings)
    logger.info("%s: finished, %d rows in %.1f seconds", LOAD, sum(done["rows"].values()), done["seconds"])
    with replacing(path) as partial:
        partial.write_text(json.dumps(
            {"results": results, "version": loaded_version(settings)}) + "\n", encoding="utf-8")
    return RUN


# The flow


def is_temporary(error: BaseException | None) -> bool:
    """A database that is away, or a file that another program holds open, may work a little later."""
    return isinstance(error, DatabaseError) or isinstance(
        error, DemandIQError) and isinstance(error.__cause__, PermissionError)


def run_pipeline(
    settings: Settings, rerun: Collection[str] = (), delays: Collection[int] = RETRY_SECONDS
) -> dict[str, str]:
    """Run the flow for every configured store; return what was done in each step."""
    known = [step.name for step in make_steps(settings, settings.m5_stores[0])] + [LOAD]
    unknown = sorted(set(rerun) - set(known))
    if unknown:
        raise ConfigurationError(f"Unknown step {', '.join(unknown)}. Steps: {', '.join(known)}")
    # Prefect reads these when it is imported. Its database stays with the other local results.
    for name, value in {
        "PREFECT_HOME": str(settings.data_dir / "prefect"), "PREFECT_SERVER_ALLOW_EPHEMERAL_MODE": "true",
        "PREFECT_SERVER_ANALYTICS_ENABLED": "false", "DO_NOT_TRACK": "1",
    }.items():
        os.environ.setdefault(name, value)
    from prefect import flow, task
    from prefect.cache_policies import NO_CACHE

    def again(_task, _run, state) -> bool:
        return is_temporary(state.result(raise_on_failure=False))

    # Prefect stores the arguments of tasks, so the settings, which hold passwords, are not among them.
    @task(task_run_name="{store} {name}", cache_policy=NO_CACHE, persist_result=False,
          retries=len(delays), retry_delay_seconds=list(delays), retry_condition_fn=again)
    def step(store: str, name: str) -> str:
        return run_step(settings, store, name, name in rerun)

    @task(name=LOAD, cache_policy=NO_CACHE, persist_result=False,
          retries=len(delays), retry_delay_seconds=list(delays), retry_condition_fn=again)
    def load() -> str:
        return load_results(settings, LOAD in rerun)

    @flow(name="demandiq-m5", persist_result=False, validate_parameters=False)
    def m5() -> dict[str, str]:
        done = {}
        for store in settings.m5_stores:
            for name in known[:-1]:
                done[f"{store} {name}"] = step(store, name)
        done[LOAD] = load()
        return done

    return m5()
