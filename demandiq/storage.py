"""Read and safely replace the Parquet files passed between pipeline steps."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pyarrow as pa

from demandiq.config import Settings
from demandiq.errors import DatasetError


def processed_path(settings: Settings, name: str) -> Path:
    return settings.processed_dir / f"{name}.parquet"


def load_processed(settings: Settings, name: str) -> pd.DataFrame:
    path = processed_path(settings, name)
    if not path.is_file():
        raise DatasetError(
            f"Processed data not found: {path}. Run `python -m demandiq ingest-m5` first"
        )
    try:
        return pd.read_parquet(path)
    except (OSError, pa.ArrowException) as exc:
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
