"""Read and safely replace the Parquet files passed between pipeline steps."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from demandiq.config import Settings
from demandiq.errors import DatasetError


def processed_path(settings: Settings, name: str) -> Path:
    return settings.processed_dir / f"{name}.parquet"


def load_processed(
    settings: Settings, name: str, columns: list[str] | None = None,
    filters: list[tuple] | None = None,
) -> pd.DataFrame:
    """Read a converted dataset, or only some of its columns and rows."""
    from pyarrow import ArrowException  # Not needed by the API, which reads no files.

    path = processed_path(settings, name)
    if not path.is_file():
        command = "ingest-m5"
        if not name.startswith("m5_"):
            # The Instacart files are named after the dataset and the table.
            command = f"ingest --dataset {'instacart' if name.startswith('instacart') else name}"
        raise DatasetError(
            f"Processed data not found: {path}. Run `python -m demandiq {command}` first"
        )
    try:
        return pd.read_parquet(path, columns=columns, filters=filters)
    except (OSError, ArrowException) as exc:
        raise DatasetError(f"Cannot read {path}: {exc}") from exc


@contextmanager
def replacing(output: Path) -> Iterator[Path]:
    """Yield a temporary path that replaces `output` only if the block succeeds."""
    partial = output.with_suffix(".partial")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        yield partial
        partial.replace(output)
    except OSError as exc:
        raise DatasetError(f"Cannot write {output}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
