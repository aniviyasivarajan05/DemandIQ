"""Write an analysis to disk: CSV tables, a short summary and an HTML page of charts."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from demandiq.charts import render_page
from demandiq.errors import DatasetError


def write_report(directory: Path, tables: dict[str, pd.DataFrame], summary: str, page: str) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(directory / f"{name}.csv", index=False)
        (directory / "summary.md").write_text(summary, encoding="utf-8")
        (directory / "report.html").write_text(page, encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot write the report to {directory}: {exc}") from exc


def save_analysis(
    directory: Path, title: str, points: list[str], note: str,
    tables: dict[str, pd.DataFrame], charts: Iterable[tuple],
) -> tuple[Path, str]:
    """Save one analysis; return its directory and the summary text."""
    bullets = "\n".join(f"- {point}" for point in points)
    summary = f"# {title}\n\n{bullets}\n\n{note}\n"
    write_report(directory, tables, summary, render_page(title, points, note, charts))
    return directory, summary
