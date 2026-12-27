"""Command line entry point.

python -m demandiq                 check the configuration and prepare directories
python -m demandiq quality [PATH]  report on the configured dataset, or on PATH
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from demandiq import __version__
from demandiq.config import Settings, load_settings
from demandiq.errors import DemandIQError
from demandiq.ingestion.registry import get_adapter
from demandiq.logging_config import configure_logging

logger = logging.getLogger("demandiq")


def main(argv: Sequence[str] = ()) -> int:
    """Return 0 on success, 1 for a reported error or a dataset that fails validation."""
    parser = argparse.ArgumentParser(prog="python -m demandiq")
    commands = parser.add_subparsers(dest="command")
    quality = commands.add_parser("quality", help="write a data quality report")
    quality.add_argument("path", nargs="?", type=Path, help="default: the configured dataset")
    args = parser.parse_args(argv)

    configure_logging()
    try:
        settings = load_settings()
        configure_logging(settings.log_level)
        if args.command == "quality":
            return report_quality(settings, args.path)
        settings.create_directories()
    except DemandIQError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("DemandIQ %s is ready", __version__)
    logger.info("M5 dataset directory: %s", settings.m5_dir)
    return 0


def report_quality(settings: Settings, path: Path | None) -> int:
    report = get_adapter(settings, path).quality_report()
    print(report.to_text())
    for written in report.write(settings.reports_dir):
        logger.info("Report written to %s", written)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
