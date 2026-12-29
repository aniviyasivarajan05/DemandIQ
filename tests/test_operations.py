"""The pipeline, monitoring and tracking, on saved results of small synthetic data."""

import hashlib
import json
import math
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from demandiq import monitoring, pipeline
from demandiq.__main__ import main
from demandiq.errors import ConfigurationError, DatabaseError, DatasetError
from demandiq.monitoring import (
    FAIL, PASS, WARNING, check_coverage, check_drift, check_errors, check_quality, check_range,
    stability_index,
)
from demandiq.pipeline import ADOPT, RUN, SKIP, Step, make_steps, run_pipeline, run_step
from demandiq.tracking import collect_runs, record_runs
from tests.test_api import saved  # noqa: F401  (fixture)
from tests.test_holdout import finished, prepared  # noqa: F401  (fixtures)
from tests.test_inventory import ready  # noqa: F401  (fixture)

PROTECTED = ["ingest-m5", "build-features", "forecast", "train-models", "backtest", "backtest-weekly",
             "forecast-quantiles", "backtest-lstm"]


@pytest.fixture
def settings(saved, tmp_path, monkeypatch):  # noqa: F811
    """A copy of the saved results that a test may change."""
    # As in the shell of the user, so that nothing is set for the tests that follow.
    monkeypatch.setenv("PREFECT_HOME", str(tmp_path / "prefect"))
    monkeypatch.setenv("PREFECT_SERVER_ALLOW_EPHEMERAL_MODE", "true")
    monkeypatch.setenv("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    data = shutil.copytree(saved.data_dir, tmp_path / "data")
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(data))
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    return replace(saved, data_dir=data)


def hashes(settings):
    """Every file that belongs to the models and their evaluation."""
    return {path: hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in (settings.models_dir, settings.backtests_dir, settings.features_dir)
            for path in folder.rglob("*") if path.is_file()}


def forbid(monkeypatch, *names):
    def refuse(*args):
        raise AssertionError("A protected step was run")

    original = make_steps
    monkeypatch.setattr(pipeline, "make_steps", lambda *args: [
        replace(step, run=refuse) if step.name in names else step for step in original(*args)])


# The pipeline


def test_finished_results_are_accepted_once_and_then_skipped(settings, monkeypatch):
    before = hashes(settings)
    forbid(monkeypatch, *PROTECTED)
    names = [step.name for step in make_steps(settings, "S1")]
    first = {name: run_step(settings, "S1", name) for name in names}
    assert {first[name] for name in PROTECTED} == {ADOPT}
    second = {name: run_step(settings, "S1", name) for name in names}
    assert second.pop("check-holdout") == RUN and set(second.values()) == {SKIP}
    assert hashes(settings) == before
    records = json.loads((settings.data_dir / "pipeline" / "m5_S1.json").read_text())
    assert records["backtest"]["accepted"] and not records["monitor"]["accepted"]


def test_models_are_never_trained_again(settings, monkeypatch):
    forbid(monkeypatch, *PROTECTED)
    for name in PROTECTED:
        run_step(settings, "S1", name)
        with pytest.raises(ConfigurationError, match="protected"):
            run_step(settings, "S1", name, rerun=True)
    with pytest.raises(ConfigurationError, match="inputs of backtest have changed.*does not train"):
        run_step(replace(settings, training_days=100), "S1", "backtest")
    path = settings.features_dir / "m5_S1.parquet"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ConfigurationError, match="results of build-features have changed"):
        run_step(settings, "S1", "build-features")
    with pytest.raises(ConfigurationError, match="inputs of train-models have changed"):
        run_step(settings, "S1", "train-models")


def test_final_evaluation_is_checked_but_never_run(settings, monkeypatch):
    from demandiq.evaluation import holdout

    monkeypatch.setattr(holdout, "evaluate_holdout", lambda *args: pytest.fail("The final evaluation was run"))
    folder = settings.backtests_dir / "m5_S1" / "holdout"
    assert run_step(settings, "S1", "check-holdout") == RUN
    with pytest.raises(DatasetError, match="default_model"):
        run_step(replace(settings, default_model="moving_average_28"), "S1", "check-holdout")
    forecasts = folder / "lstm" / "forecasts.parquet"
    original = forecasts.read_bytes()
    forecasts.write_bytes(original + b" ")
    with pytest.raises(DatasetError, match="was changed"):
        run_step(settings, "S1", "check-holdout")
    forecasts.write_bytes(original)
    (folder / "frozen.json").unlink()
    with pytest.raises(DatasetError, match="never runs it.*evaluate-holdout"):
        run_step(settings, "S1", "check-holdout")
    assert not (folder / "frozen.json").exists()


def test_other_steps_follow_their_inputs(settings):
    steps = {step.name: step for step in make_steps(settings, "S1")}
    assert run_step(settings, "S1", "recommend") in (ADOPT, RUN)
    assert run_step(settings, "S1", "recommend") == SKIP
    steps["recommend"].writes[1].unlink()
    assert pipeline.decide(steps["recommend"], {})[1] == "it was interrupted"
    assert run_step(settings, "S1", "recommend") == RUN
    other = replace(settings, assumptions=replace(settings.assumptions, service_level=0.9))
    assert run_step(other, "S1", "recommend") == RUN
    assert run_step(other, "S1", "recommend", rerun=True) == RUN
    # A stock file may hold real stock.
    stock = steps["sample-stock"].writes[0]
    before = stock.read_bytes()
    assert run_step(settings, "S1", "sample-stock") == SKIP and stock.read_bytes() == before


def test_missing_input_is_explained(settings):
    (settings.processed_dir / "m5_S1.parquet").unlink()
    with pytest.raises(DatasetError, match="Processed data not found.*ingest-m5"):
        run_step(settings, "S1", "explore", rerun=True)


def test_plan_command_changes_nothing(settings, capsys):
    assert main(["pipeline", "--plan"]) == 0
    out = capsys.readouterr().out
    assert "check-holdout" in out and "backtest-lstm" in out
    assert not (settings.data_dir / "pipeline").exists()
    assert main(["pipeline", "--rerun", "nonsense"]) == 1


def test_flow_order_retries_and_restart(settings, monkeypatch, caplog):
    """The real flow on small steps: one is repeated after a passing problem, one fails, and a restart continues."""
    done, problems = [], {"two": [DatabaseError("away"), None], "three": [DatasetError("broken"), None]}

    def make(name):
        def work(settings, store):
            done.append(name)
            problem = problems.get(name, [None]).pop(0) if problems.get(name) else None
            if problem:
                raise problem
            (settings.data_dir / f"{name}.txt").write_text(name)
        return Step(name, work, (), (settings.data_dir / f"{name}.txt",), {})

    monkeypatch.setattr(pipeline, "make_steps", lambda *args: [make(name) for name in ("one", "two", "three")])
    secret = replace(settings, database_url="postgresql+psycopg://someone:hunter2@127.0.0.1:1/x_test")
    with pytest.raises(DatasetError, match="broken"):
        run_pipeline(secret, delays=(0,))
    assert done == ["one", "two", "two", "three"]  # Only the database problem is worth repeating.
    result = run_pipeline(settings, delays=(0,))
    assert done[4:] == ["three"]
    assert result == {"S1 one": SKIP, "S1 two": SKIP, "S1 three": RUN, "load-database": SKIP}
    with pytest.raises(DatabaseError, match="not available"):
        run_pipeline(secret, delays=())
    kept = [path for path in (settings.data_dir.parent / "prefect").rglob("*") if path.is_file()]
    assert kept and not any(b"hunter2" in path.read_bytes() for path in kept)


# Monitoring


def make_sales(days=392, products=60, factor=1.0, price=1.0, seed=1):
    random = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=days)
    level = random.gamma(1, 2, products)
    rows = pd.DataFrame({
        "date": np.repeat(dates, products), "product_id": np.tile([f"P{n:02d}" for n in range(products)], days),
        "category": np.tile(np.where(np.arange(products) % 2, "A", "B"), days),
        "units_sold": random.poisson(np.tile(level, days)).astype("float64"),
        "price": np.tile(random.uniform(1, 20, products), days), "is_listed": True})
    recent = rows["date"] > dates[-1] - pd.Timedelta(days=28)
    rows.loc[recent, "units_sold"] = random.poisson(np.tile(level, 28) * factor).astype("float64")
    rows.loc[recent, "price"] *= price
    return rows[recent].reset_index(drop=True), rows[~recent].reset_index(drop=True)


def statuses(checks):
    return {check.name: check.status for check in checks}


def test_stability_index_by_hand():
    now, before = pd.Series(["a"] * 5 + ["b"] * 5), pd.Series(["a"] * 8 + ["b"] * 2)
    assert stability_index(now, before) == pytest.approx(-0.3 * math.log(5 / 8) + 0.3 * math.log(5 / 2))
    assert stability_index(now, now) == 0
    assert math.isfinite(stability_index(now, pd.Series(["c"])))


def test_unchanged_data_passes():
    recent, reference = make_sales()
    assert set(statuses([*check_quality(recent, reference), *check_drift(recent, reference)]).values()) == {PASS}


def test_synthetic_drift_is_found():
    small = statuses(check_drift(*make_sales(factor=1.6)))
    assert small["units per product and day"] == WARNING and small["prices"] == PASS
    large = statuses(check_drift(*make_sales(factor=4)))
    assert large["units per product and day"] == large["units sold per day"] == FAIL
    assert statuses(check_drift(*make_sales(factor=0.2)))["units sold per day"] == FAIL
    prices = statuses(check_drift(*make_sales(price=2)))
    assert prices["prices"] == FAIL and prices["units per product and day"] == PASS
    recent, reference = make_sales()
    recent.loc[recent["category"] == "A", "units_sold"] = 0
    assert statuses(check_drift(recent, reference))["sales by category"] == FAIL


def test_bad_data_is_found():
    recent, reference = make_sales()
    found = statuses(check_quality(recent[recent["date"] != recent["date"].min()], reference))
    assert found["missing days"] == FAIL and found["repeated rows"] == PASS
    assert statuses(check_quality(pd.concat([recent, recent.head(1)]), reference))["repeated rows"] == FAIL
    for value in (np.nan, -1, 0.5):
        damaged = recent.assign(units_sold=recent["units_sold"].where(recent.index != 3, value))
        assert statuses(check_quality(damaged, reference))["invalid units"] == FAIL
    for share, wanted in ((0.03, WARNING), (0.3, FAIL)):
        damaged = recent.assign(price=recent["price"].where(np.arange(len(recent)) >= share * len(recent)))
        assert statuses(check_quality(damaged, reference))["missing prices"] == wanted
    fewer = recent[recent["product_id"] >= "P30"]
    assert statuses(check_quality(fewer, reference))["products on sale"] == FAIL


@pytest.mark.parametrize("value, both, status", [
    (1.5, True, PASS), (2.4, True, WARNING), (3.1, True, FAIL), (0.5, True, WARNING), (-0.1, True, FAIL),
    (-9, False, PASS), (2.4, False, WARNING), (np.nan, True, FAIL)])
def test_range_of_earlier_periods(value, both, status):
    assert check_range("g", "n", value, [1, 2, 1.5], "{:.1f}", both).status == status


def make_forecasts(windows, factor=1.0, seed=1):
    """Exact forecasts and quantiles of normal sales; `factor` changes the sales afterwards."""
    random = np.random.default_rng(seed)
    level = random.uniform(50, 100, (windows, 2_000))
    rows = pd.DataFrame({"window": np.repeat(range(windows), 2_000), "forecast": level.ravel()})
    for name, z in (("q05", -1.645), ("q10", -1.2816), ("q25", -0.6745), ("q75", 0.6745), ("q90", 1.2816),
                    ("q95", 1.645)):
        rows[name] = rows["forecast"] + 10 * z
    return rows.assign(units_sold=(rows["forecast"] + random.normal(0, 10, len(rows))) * factor)


def test_forecast_error_bias_and_coverage():
    past = make_forecasts(5)
    good = [*check_errors(make_forecasts(1, seed=7), past), *check_coverage(make_forecasts(1, seed=7), past, "x")]
    assert FAIL not in statuses(good).values()
    assert {check.status for check in good if check.group == "interval coverage"} == {PASS}
    drifted = make_forecasts(1, factor=1.3, seed=7)
    found = [*check_errors(drifted, past), *check_coverage(drifted, past, "x")]
    assert set(statuses(found).values()) == {FAIL}
    assert next(check.value for check in found if check.name.startswith("bias")) < 0  # Forecast too low.


def test_monitor_command_writes_a_report_and_fails_on_drift(settings, capsys):
    code = main(["monitor"])
    folder = settings.reports_dir / "m5_S1" / "monitoring"
    table = pd.read_csv(folder / "checks.csv")
    assert code == int((table["status"] == FAIL).any())
    assert set(table["group"]) == {"data quality", "input drift", "forecast", "interval coverage"}
    path = settings.processed_dir / "m5_S1.parquet"
    sales = pd.read_parquet(path)
    recent = sales["date"] > sales["date"].max() - pd.Timedelta(days=28)
    sales.loc[recent, "units_sold"] *= 10
    sales.to_parquet(path)
    assert main(["monitor"]) == 1
    table = pd.read_csv(folder / "checks.csv").set_index("name")["status"]
    assert table["units sold per day"] == FAIL and monitoring.read_status(settings, "S1") == FAIL
    assert "| fail | input drift | units sold per day |" in (folder / "summary.md").read_text(encoding="utf-8")


# Tracking


def test_runs_are_the_saved_results_and_recorded_once(settings, monkeypatch):
    from mlflow import MlflowClient

    before = hashes(settings)
    runs = collect_runs(settings, "S1")
    directory, summary = record_runs(settings, "S1")
    assert f"{len(runs)} recorded now" in summary
    client = MlflowClient(tracking_uri=f"sqlite:///{(directory / 'mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name("m5_S1").experiment_id
    found = {run.info.run_name: run for run in client.search_runs([experiment])}
    assert set(found) == {run["name"] for run in runs}

    folder = settings.backtests_dir / "m5_S1"
    for row in pd.read_csv(folder / "holdout" / "metrics.csv").to_dict("records"):
        run = found[f"final test: {row['model']}"]
        assert run.data.metrics["rmsse"] == pytest.approx(row["rmsse"])
        assert run.info.status == "FINISHED" and run.data.params["period_end"]
    windows = pd.read_csv(folder / "lstm" / "metrics_by_window.csv")
    windows = windows[(windows["model"] == "lstm") & (windows["scope"] == "all_products")].sort_values("window")
    history = client.get_metric_history(found["backtest: lstm"].info.run_id, "wape")
    assert [item.value for item in sorted(history, key=lambda item: item.step)] == pytest.approx(windows["wape"].tolist())
    assert "daily_coverage_90" in found["final test: blend_50_50"].data.metrics
    assert "setting.week_1" in found["backtest: lightgbm_weekly"].data.params

    assert "0 recorded now" in record_runs(settings, "S1")[1]
    assert len(client.search_runs([experiment])) == len(runs) and hashes(settings) == before


def test_tracking_needs_the_saved_results(settings):
    (settings.backtests_dir / "m5_S1" / "holdout" / "metrics.csv").unlink()
    with pytest.raises(DatasetError, match="missing or damaged"):
        record_runs(settings, "S1")
