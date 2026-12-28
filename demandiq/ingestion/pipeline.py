"""Convert a whole dataset to Parquet and prove that the result matches the raw files."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from demandiq.config import Settings
from demandiq.errors import ConfigurationError, ReconciliationError
from demandiq.ingestion import raw_checks
from demandiq.ingestion.analyses import supported_analyses
from demandiq.ingestion.m5_pipeline import reconcile
from demandiq.ingestion.registry import get_adapters
from demandiq.storage import processed_path, replacing
from demandiq.validation.report import QualityReport

RAW_TOTALS = {
    "favorita": raw_checks.favorita_raw,
    "rossmann": raw_checks.rossmann_raw,
    "online_retail_ii": raw_checks.online_retail_raw,
    "instacart": raw_checks.instacart_raw,
}
OUTPUT_TOTALS = {
    "favorita": lambda paths, figures: raw_checks.favorita_output(paths),
    "rossmann": lambda paths, figures: raw_checks.rossmann_output(paths),
    "online_retail_ii": raw_checks.online_retail_output,
    "instacart": lambda paths, figures: raw_checks.instacart_output(paths),
}
# Sizes of the published datasets. Other sizes mean an incomplete or different download.
EXPECTED = {
    "favorita": {
        "Rows": 3_000_888, "Stores": 54, "Product families": 33,
        "First date": "2013-01-01", "Last date": "2017-08-15",
    },
    "rossmann": {
        "Rows": 1_017_209, "Stores": 1_115,
        "First date": "2013-01-01", "Last date": "2015-07-31",
    },
    "online_retail_ii": {"Raw rows": 1_067_371},
    "instacart": {"Orders": 3_421_083, "Prior order items": 32_434_489},
}


def ingest_dataset(settings: Settings) -> tuple[list[Path], QualityReport]:
    """Save the configured dataset as Parquet with its quality report.

    Previous outputs are replaced only after the new files match the raw data and the size of
    the published dataset. M5 is converted per store, by m5_pipeline.
    """
    dataset = settings.dataset
    if dataset not in RAW_TOTALS:
        raise ConfigurationError(
            f"Dataset {dataset!r} cannot be converted; choose one of m5, {', '.join(RAW_TOTALS)} "
            "with --dataset or DEMANDIQ_DATASET"
        )
    (adapter,) = get_adapters(settings)
    outputs = [processed_path(settings, name) for name in adapter.outputs]
    with ExitStack() as stack:
        partials = [stack.enter_context(replacing(output)) for output in outputs]
        report = adapter.save(partials)
        raw = RAW_TOTALS[dataset](settings.dataset_path)
        found = {name: raw[name] for name in EXPECTED[dataset]}
        report = replace(
            report,
            reconciliation=reconcile(raw, OUTPUT_TOTALS[dataset](partials, report.figures)),
            expected=reconcile(EXPECTED[dataset], found),
            supported_analyses=supported_analyses(dataset),
        )
        report.write(settings.processed_dir)
        _raise_mismatches(report, outputs[0].parent)
    return outputs, report


def _raise_mismatches(report: QualityReport, directory: Path) -> None:
    for items, problem, first, second in (
        (report.reconciliation, "does not match its raw files", "raw", "output"),
        (report.expected, "does not have the size of the published dataset", "published", "found"),
    ):
        failed = [item for item in items if not item.matches]
        if failed:
            details = "\n".join(
                f"  - {item.name}: {first} {item.raw}, {second} {item.output}" for item in failed)
            raise ReconciliationError(
                f"{report.dataset} {problem}; {directory} was not updated:\n{details}")
