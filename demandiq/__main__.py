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

`quality`, `ingest` and the last five commands accept --dataset NAME to use another dataset than the configured one.
"""

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from demandiq import __version__
from demandiq.analytics import market_reports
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
from demandiq.logging_config import configure_logging

logger = logging.getLogger("demandiq")

# These read the converted M5 stores and forecast units sold.
DEMAND_COMMANDS = (
    "explore", "build-features", "forecast", "train-models", "backtest", "backtest-weekly",
    "forecast-quantiles", "backtest-lstm", "evaluate-holdout",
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
    for command in (quality, ingest, *market):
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


def analyze_market(settings: Settings, command: str) -> int:
    analysis, dataset, run, _ = MARKET_COMMANDS[command]
    require_analysis(settings.dataset, analysis)
    if settings.dataset != dataset:
        raise ConfigurationError(
            f"{command} reads {dataset} only and cannot use {settings.dataset} yet. "
            f"Use --dataset {dataset}")
    started = time.perf_counter()
    directory, summary = run(settings)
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


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
