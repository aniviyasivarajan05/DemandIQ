"""Command line entry point.

python -m demandiq                 check the configuration and prepare directories
python -m demandiq quality [PATH]  report on the configured dataset, or on PATH
python -m demandiq ingest          convert the configured dataset to Parquet
python -m demandiq ingest-m5       convert the configured M5 stores to Parquet
python -m demandiq explore         summarize the converted stores in tables and charts
python -m demandiq build-features  create forecasting features for the converted stores
python -m demandiq forecast        run and compare the statistical forecasting models
python -m demandiq train-models    train the machine learning models and compare all models
python -m demandiq backtest        compare all models over several past periods
python -m demandiq backtest-weekly add LightGBM with one model per forecast week to the backtest
python -m demandiq forecast-quantiles evaluate prediction intervals of the default model
python -m demandiq backtest-lstm   add a small neural network to the backtest
python -m demandiq evaluate-holdout evaluate the frozen models once on the reserved test period
python -m demandiq segment-customers group customers by recency, frequency and net value
python -m demandiq retention       measure how many customers buy again, by monthly cohort
python -m demandiq returns         rank products by net revenue and return rate
python -m demandiq baskets         find products that are ordered together
python -m demandiq reorders        describe reorder rates, basket sizes and days between orders
python -m demandiq elasticity      relate M5 sales to price changes, by department and product
python -m demandiq what-if PRODUCT PRICE  sales associated with another price of an M5 product
python -m demandiq promotions      relate Favorita unit sales to the number of promoted items
python -m demandiq promotion-revenue compare Rossmann revenue on days with and without promotions
python -m demandiq sample-stock    write a simulated stock file for trying out `inventory`
python -m demandiq inventory       forecast after the data, then reorder points, safety stock and risks
python -m demandiq recommend       recommend what to order, how much and why
python -m demandiq simulate        compare the recommended policy with a simple one, day by day
python -m demandiq scenarios       repeat the simulation with other demand, lead times and costs
python -m demandiq load-database   copy the saved results to PostgreSQL for the API
python -m demandiq monitor         check data quality, drift, forecast errors and interval coverage
python -m demandiq record-runs     record the saved backtest and final test results in MLflow
python -m demandiq pipeline        run the steps for M5 that are not finished, in order

`quality`, `ingest` and the commands from `segment-customers` to `promotion-revenue` accept --dataset NAME to use another
dataset than the configured one.
"""

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from demandiq import __version__
from demandiq.analytics import market_reports, pricing_reports
from demandiq.analytics.report import explore_store
from demandiq.config import Settings, load_settings
from demandiq.errors import ConfigurationError, DemandIQError
from demandiq.evaluation.backtest import backtest_store
from demandiq.evaluation.quantile_backtest import backtest_quantiles
from demandiq.evaluation.weekly_backtest import backtest_weekly
from demandiq.features.pipeline import build_store_features
from demandiq.forecasting.ml_pipeline import train_store
from demandiq.forecasting.pipeline import forecast_store
from demandiq.ingestion.analyses import require_analysis
from demandiq.ingestion.m5_pipeline import ingest_store
from demandiq.ingestion.pipeline import ingest_dataset
from demandiq.ingestion.registry import DATASETS, get_adapters
from demandiq.inventory.pipeline import analyze_inventory, write_samples
from demandiq.inventory.planning import recommend_orders, run_scenarios, simulate_policies
from demandiq.logging_config import configure_logging

logger = logging.getLogger("demandiq")

# These read the converted M5 stores and forecast units sold.
DEMAND_COMMANDS = (
    "explore", "build-features", "forecast", "train-models", "backtest", "backtest-weekly",
    "forecast-quantiles", "backtest-lstm", "evaluate-holdout", "sample-stock", "inventory",
    "recommend", "simulate", "scenarios", "monitor", "record-runs", "pipeline",
)
# Command: the analysis it performs, the dataset it is written for, the function and the help text.
MARKET_COMMANDS = {
    "segment-customers": (
        "rfm_analysis", market_reports.RETAIL, market_reports.segment_customers,
        "group customers by recency, frequency and net value"),
    "retention": (
        "retention_analysis", market_reports.RETAIL, market_reports.report_retention,
        "measure how many customers buy again, by monthly cohort"),
    "returns": (
        "return_analysis", market_reports.RETAIL, market_reports.report_returns,
        "rank products by net revenue and return rate"),
    "baskets": (
        "basket_analysis", market_reports.GROCERY, market_reports.report_baskets,
        "find products that are ordered together"),
    "reorders": (
        "reorder_behavior", market_reports.GROCERY, market_reports.report_reorders,
        "describe reorder rates, basket sizes and days between orders"),
    "elasticity": (
        "price_analysis", pricing_reports.M5, pricing_reports.report_elasticity,
        "relate M5 sales to price changes, by department and product"),
    "promotions": (
        "promotion_analysis", pricing_reports.FAVORITA, pricing_reports.report_promotions,
        "relate Favorita unit sales to the number of promoted items"),
    "promotion-revenue": (
        "promotion_analysis", pricing_reports.ROSSMANN, pricing_reports.report_promotion_revenue,
        "compare Rossmann revenue on days with and without promotions"),
}


def main(argv: Sequence[str] = ()) -> int:
    """Return 0 on success, 1 for a reported error or a dataset that fails validation."""
    parser = argparse.ArgumentParser(prog="python -m demandiq")
    commands = parser.add_subparsers(dest="command")
    quality = commands.add_parser("quality", help="write a data quality report")
    quality.add_argument("path", nargs="?", type=Path, help="default: the configured dataset")
    ingest = commands.add_parser("ingest", help="convert a dataset to Parquet")
    market = [
        commands.add_parser(name, help=help_text)
        for name, (_, _, _, help_text) in MARKET_COMMANDS.items()]
    what_if = commands.add_parser(
        "what-if", help="show the sales associated with another price of an M5 product")
    what_if.add_argument("product", help="for example FOODS_3_681")
    what_if.add_argument("price", type=float)
    what_if.add_argument("--store", help="default: the first configured M5 store")
    for command in (quality, ingest, *market, what_if):
        command.add_argument(
            "--dataset", metavar="NAME",
            help=f"{', '.join(DATASETS)} (default: the configured dataset)")
    commands.add_parser("ingest-m5", help="convert the configured M5 stores to Parquet")
    commands.add_parser("explore", help="summarize the converted stores in tables and charts")
    commands.add_parser("build-features", help="create features for the converted stores")
    commands.add_parser("forecast", help="run and compare the statistical models")
    commands.add_parser("train-models", help="train and compare the machine learning models")
    commands.add_parser("backtest", help="compare all models over several past periods")
    commands.add_parser(
        "backtest-weekly", help="add LightGBM with one model per forecast week to the backtest")
    commands.add_parser(
        "forecast-quantiles", help="evaluate prediction intervals of the default model")
    commands.add_parser("backtest-lstm", help="add a small neural network to the backtest")
    commands.add_parser(
        "evaluate-holdout", help="evaluate the frozen models once on the reserved test period")
    commands.add_parser("sample-stock", help="write a simulated stock file, not real stock")
    commands.add_parser(
        "inventory", help="calculate reorder points, safety stock, order quantities and stock risks")
    commands.add_parser("recommend", help="recommend what to order, how much and why")
    commands.add_parser("simulate", help="compare the recommended order policy with a simple one")
    commands.add_parser("scenarios", help="simulate other demand, lead times, budgets and costs")
    commands.add_parser("load-database", help="copy the saved results to PostgreSQL for the API")
    commands.add_parser(
        "monitor", help="check data quality, input drift, forecast errors and interval coverage")
    commands.add_parser("record-runs", help="record the saved model results in MLflow, without training")
    pipeline = commands.add_parser("pipeline", help="run the M5 steps that are not finished, in order")
    pipeline.add_argument("--plan", action="store_true", help="show what would run, and stop")
    pipeline.add_argument(
        "--rerun", action="append", default=[], metavar="STEP",
        help="run this step even if it is finished; not possible for steps that train models")
    args = parser.parse_args(argv)

    configure_logging()
    try:
        settings = load_settings()
        configure_logging(settings.log_level)
        if args.command == "quality":
            return report_quality(settings.for_dataset(args.dataset), args.path)
        if args.command == "ingest":
            return ingest_configured(settings.for_dataset(args.dataset))
        if args.command in MARKET_COMMANDS:
            return analyze_market(settings.for_dataset(args.dataset), args.command)
        if args.command == "what-if":
            settings = settings.for_dataset(args.dataset)
            check_dataset(settings, "what-if", "price_analysis", pricing_reports.M5)
            store = (args.store or settings.m5_stores[0]).strip().upper()
            print(pricing_reports.what_if(settings, store, args.product, args.price))
            return 0
        if args.command in DEMAND_COMMANDS:
            check_demand_dataset(settings, args.command)
        if args.command == "ingest-m5":
            return ingest_m5(settings)
        if args.command == "explore":
            return explore(settings)
        if args.command == "build-features":
            return build_features(settings)
        if args.command == "forecast":
            return forecast(settings)
        if args.command == "train-models":
            return train_models(settings)
        if args.command == "backtest":
            return backtest(settings, backtest_store)
        if args.command == "backtest-weekly":
            return backtest(settings, backtest_weekly)
        if args.command == "forecast-quantiles":
            return backtest(settings, backtest_quantiles)
        if args.command == "backtest-lstm":
            # Imported here because loading PyTorch takes seconds that no other command needs.
            from demandiq.evaluation.lstm_backtest import backtest_lstm

            return backtest(settings, backtest_lstm)
        if args.command == "evaluate-holdout":
            from demandiq.evaluation.holdout import evaluate_holdout

            return backtest(settings, evaluate_holdout)
        if args.command == "sample-stock":
            for path in write_samples(settings):
                logger.info("Saved SIMULATED stock, not real data: %s", path)
            return 0
        if args.command == "inventory":
            return backtest(settings, analyze_inventory)
        if args.command == "recommend":
            return backtest(settings, recommend_orders)
        if args.command == "simulate":
            return backtest(settings, simulate_policies)
        if args.command == "scenarios":
            return backtest(settings, run_scenarios)
        if args.command == "load-database":
            from demandiq.database.load import load_database

            result = load_database(settings)
            for table, rows in result["rows"].items():
                print(f"{table:24}{rows:>10,}")
            logger.info("Loaded %d rows in %.1f seconds. Database size: %.1f MB",
                        sum(result["rows"].values()), result["seconds"], result["bytes"] / 1e6)
            return 0
        if args.command == "monitor":
            return monitor(settings)
        if args.command == "record-runs":
            from demandiq.tracking import record_runs

            return backtest(settings, record_runs)
        if args.command == "pipeline":
            return run_steps(settings, args.plan, args.rerun)
        settings.create_directories()
    except DemandIQError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("DemandIQ %s is ready", __version__)
    logger.info("M5 dataset directory: %s", settings.m5_dir)
    logger.info("Default forecast model: %s (fallback: %s)",
                settings.default_model, settings.fallback_model)
    return 0


def report_quality(settings: Settings, path: Path | None) -> int:
    passed = True
    for adapter in get_adapters(settings, path):
        report = adapter.quality_report()
        print(report.to_text())
        for written in report.write(settings.reports_dir):
            logger.info("Report written to %s", written)
        passed = passed and report.passed
    return 0 if passed else 1


def ingest_configured(settings: Settings) -> int:
    if settings.dataset == "m5":
        return ingest_m5(settings)
    started = time.perf_counter()
    outputs, report = ingest_dataset(settings)
    print(report.to_text())
    for output in outputs:
        logger.info("Saved %s (%.1f MB)", output, output.stat().st_size / 1e6)
    logger.info("Converted %s in %.1f seconds", settings.dataset, time.perf_counter() - started)
    return 0


def check_dataset(settings: Settings, command: str, analysis: str, dataset: str) -> None:
    """Refuse a dataset that does not allow the analysis, or that the command cannot read."""
    require_analysis(settings.dataset, analysis)
    if settings.dataset != dataset:
        raise ConfigurationError(
            f"{command} reads {dataset} only and cannot use {settings.dataset} yet. "
            f"Use --dataset {dataset}")


def analyze_market(settings: Settings, command: str) -> int:
    analysis, dataset, run, _ = MARKET_COMMANDS[command]
    check_dataset(settings, command, analysis, dataset)
    # M5 is converted and analysed per store.
    for store in [(name,) for name in settings.m5_stores] if dataset == "m5" else [()]:
        started = time.perf_counter()
        directory, summary = run(settings, *store)
        print(summary)
        logger.info("Saved %s in %.1f seconds", directory, time.perf_counter() - started)
    return 0


def check_demand_dataset(settings: Settings, command: str) -> None:
    """Refuse other datasets, rather than silently using M5. The default, csv, is allowed."""
    if settings.dataset in ("csv", "m5"):
        return
    require_analysis(settings.dataset, "demand_forecasting")
    raise ConfigurationError(
        f"{command} reads converted M5 stores only and cannot use {settings.dataset} yet. "
        "Set DEMANDIQ_DATASET=m5"
    )


def ingest_m5(settings: Settings) -> int:
    # One store at a time, so memory use does not grow with the number of stores.
    for store in settings.m5_stores:
        started = time.perf_counter()
        output, report = ingest_store(settings, store)
        print(report.to_text())
        logger.info(
            "Saved %s (%.1f MB) in %.1f seconds",
            output, output.stat().st_size / 1e6, time.perf_counter() - started,
        )
    return 0


def explore(settings: Settings) -> int:
    for store in settings.m5_stores:
        started = time.perf_counter()
        directory, summary = explore_store(settings, store)
        print(summary)
        logger.info("Saved %s in %.1f seconds", directory, time.perf_counter() - started)
    return 0


def build_features(settings: Settings) -> int:
    for store in settings.m5_stores:
        started = time.perf_counter()
        output, rows, columns = build_store_features(settings, store)
        logger.info(
            "Saved %s (%d rows, %d features, %.1f MB) in %.1f seconds",
            output, rows, columns, output.stat().st_size / 1e6, time.perf_counter() - started,
        )
    return 0


def forecast(settings: Settings) -> int:
    for store in settings.m5_stores:
        started = time.perf_counter()
        directory, summary = forecast_store(settings, store)
        print(summary)
        logger.info("Saved %s in %.1f seconds", directory, time.perf_counter() - started)
    return 0


def train_models(settings: Settings) -> int:
    for store in settings.m5_stores:
        started = time.perf_counter()
        directory, summary = train_store(settings, store)
        print(summary)
        logger.info("Saved %s in %.1f seconds", directory, time.perf_counter() - started)
    return 0


def backtest(settings: Settings, run) -> int:
    for store in settings.m5_stores:
        started = time.perf_counter()
        directory, summary = run(settings, store)
        print(summary)
        logger.info("Saved %s in %.1f seconds", directory, time.perf_counter() - started)
    return 0


def monitor(settings: Settings) -> int:
    from demandiq.monitoring import FAIL, monitor_store, read_status

    backtest(settings, monitor_store)
    return int(any(read_status(settings, store) == FAIL for store in settings.m5_stores))


def run_steps(settings: Settings, plan_only: bool, rerun: list[str]) -> int:
    # Imported here because it loads every part of the project.
    from demandiq import pipeline

    if plan_only:
        for store, name, action, why in pipeline.plan(settings, rerun):
            print(f"{store:8}{name:20}{action:8}{why}")
        return 0
    done = pipeline.run_pipeline(settings, rerun)
    print("\n".join(f"{name:30}{action}" for name, action in done.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
