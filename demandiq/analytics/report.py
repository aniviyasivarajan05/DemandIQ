"""Write an exploration report: CSV tables, a short summary and an HTML page of charts."""

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from demandiq.analytics.exploration import explore
from demandiq.config import Settings
from demandiq.errors import DatasetError
from demandiq.storage import load_processed

BLUE, RED = "#257de0", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CONFIG = {"displayModeBar": False, "responsive": True}

STYLE = f"""
body {{ font: 15px/1.5 system-ui, sans-serif; color: {INK}; background: #fff;
       max-width: 960px; margin: 32px auto; padding: 0 20px; }}
h1 {{ font-size: 26px; }} h2 {{ font-size: 18px; margin: 40px 0 0; }}
p.note, summary {{ color: {MUTED}; }} p.note {{ margin: 4px 0; }}
.table {{ overflow-x: auto; max-height: 360px; }}
table {{ border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 4px 12px; border-bottom: 1px solid {GRID}; text-align: right; }}
"""


def explore_store(settings: Settings, store: str) -> tuple[Path, str]:
    """Write the report of one store; return its directory and the summary text."""
    name = f"m5_{store}"
    tables = explore(load_processed(settings, name))
    summary = summarize(store, tables)
    directory = settings.reports_dir / name
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for table_name, table in tables.items():
            table.to_csv(directory / f"{table_name}.csv", index=False)
        (directory / "summary.md").write_text(summary, encoding="utf-8")
        (directory / "report.html").write_text(to_html(store, summary, tables), encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"Cannot write the report to {directory}: {exc}") from exc
    return directory, summary


def summarize(store: str, tables: dict[str, pd.DataFrame]) -> str:
    """Describe the main figures, leaving out any that the data is too short to support."""
    facts = tables["overview"].iloc[0]
    lines = [
        f"{facts['products']:,} products from {facts['first_date']:%Y-%m-%d} to "
        f"{facts['last_date']:%Y-%m-%d}: {facts['units']:,.0f} units and "
        f"{facts['revenue']:,.0f} in revenue. {facts['product_days_before_listing']:,} product-days "
        "before a product was on sale are excluded.",
        f"{facts['zero_sales_share']:.1%} of product-days had no sales. The mean was "
        f"{facts['mean_units_per_product_day']:.2f} units, the median "
        f"{facts['median_units_per_product_day']:.0f} and the 99th percentile "
        f"{facts['p99_units_per_product_day']:.0f}.",
    ]
    closed = tables["daily"].loc[tables["daily"]["units"] == 0, "date"]
    if len(closed):
        dates = ", ".join(f"{date:%Y-%m-%d}" for date in closed[:6])
        lines.append(f"The store sold nothing at all on {len(closed)} day(s), so it was probably "
                     f"closed: {dates}.")

    monthly = tables["monthly"]
    if len(monthly) >= 24:
        first, last = monthly.head(12).mean(numeric_only=True), monthly.tail(12).mean(numeric_only=True)
        lines.append(
            f"Between the first and last 12 complete months, units per day changed by "
            f"{last['units_per_day'] / first['units_per_day'] - 1:+.1%}, products on sale by "
            f"{last['listed_products'] / first['listed_products'] - 1:+.1%} and units per product "
            f"on sale by "
            f"{last['units_per_listed_product'] / first['units_per_listed_product'] - 1:+.1%}."
        )
    weekday = tables["weekday"].dropna()
    if len(weekday) == 7:
        high, low = _extremes(weekday, "relative_to_average")
        lines.append(f"{high['weekday']} was the busiest day of the week "
                     f"({high['relative_to_average'] - 1:+.1%} against the average) and "
                     f"{low['weekday']} the quietest ({low['relative_to_average'] - 1:+.1%}).")
    months = tables["month_of_year"].dropna()
    if len(months) == 12:
        high, low = _extremes(months, "relative_to_year_average")
        lines.append(f"In complete years, {high['month']} was the strongest month "
                     f"({high['relative_to_year_average'] - 1:+.1%} against the year's average) and "
                     f"{low['month']} the weakest ({low['relative_to_year_average'] - 1:+.1%}).")

    top = tables["categories"].iloc[0]
    products = tables["products"]
    top_fifth = products["share_of_units"].head(max(1, round(len(products) / 5))).sum()
    lines.append(
        f"{top['category']} made up {top['share_of_units']:.1%} of units and "
        f"{top['share_of_revenue']:.1%} of revenue. The best-selling fifth of products made up "
        f"{top_fifth:.1%} of units, and {(products['zero_sales_share'] > 0.5).mean():.1%} of "
        "products had no sales on more than half of their days."
    )
    events = tables["events"][tables["events"]["relative_sales"] > 0]
    if len(events) >= 2:
        high, low = _extremes(events, "relative_sales")
        lines.append(
            f"Compared with the same weekday in nearby weeks, sales were highest on {high['event']} "
            f"({high['relative_sales'] - 1:+.1%}, {high['days']} days) and lowest on {low['event']} "
            f"({low['relative_sales'] - 1:+.1%}, {low['days']} days), leaving out closed days."
        )
    snap = tables["snap"].dropna()
    if len(snap):
        parts = ", ".join(f"{row.category} {row.difference:+.1%}" for row in snap.itertuples())
        lines.append(f"Sales on SNAP days compared with other days: {parts}. SNAP days fall early in "
                     "the month, so other start-of-month patterns are included.")
    changes = tables["price_changes"].dropna()
    if len(changes):
        parts = ", ".join(
            f"{row.price_change.lower()} {_signed(row.median_difference)}"
            + ("" if row.price_change == "No change" else f" ({row.cases:,} changes)")
            for row in changes.itertuples()
        )
        lines.append(f"Median change in a product's units between the 28 days before a price change and "
                     f"the 28 days from it: {parts}. Other changes at the same time are not separated out.")

    bullets = "\n".join(f"- {line}" for line in lines)
    return (f"# Demand summary: {store}\n\n{bullets}\n\nThese figures describe associations in past "
            "sales. They do not show what caused them.\n")


def _extremes(table: pd.DataFrame, column: str) -> tuple[pd.Series, pd.Series]:
    return table.loc[table[column].idxmax()], table.loc[table[column].idxmin()]


def to_html(store: str, summary: str, tables: dict[str, pd.DataFrame]) -> str:
    monthly, events = tables["monthly"], tables["events"]
    events = events.assign(difference=events["relative_sales"] - 1)
    weekday = tables["weekday"].assign(difference=lambda t: t["relative_to_average"] - 1)
    months = tables["month_of_year"].assign(difference=lambda t: t["relative_to_year_average"] - 1)
    top = tables["products"].head(15)
    departments = tables["departments"]
    charts = [
        ("Units sold per product and day", "Share of product-days on sale",
         _bar(tables["sales_distribution"], "units_per_day", "share_of_product_days", ".1%"),
         tables["sales_distribution"]),
        ("Units sold per day, by month", "Average for each complete month",
         _line(monthly, "month", "units_per_day"), monthly),
        ("Products on sale, by month", "Average number of products listed",
         _line(monthly, "month", "listed_products"), monthly),
        ("Day of the week", "Units per day against the weekly average",
         _bar(weekday, "weekday", "difference", "+.0%"), weekday),
        ("Month of the year", "Units per day against the year's average, complete years only",
         _bar(months, "month", "difference", "+.1%"), months),
        ("Units by department", "Total units sold",
         _bar(departments, "department", "units", ",.3s"), departments),
        ("Days without sales by department", "Share of product-days on sale with zero units",
         _bar(departments, "department", "zero_sales_share", ".0%"), departments),
        ("Best-selling products", "Total units, top 15",
         _bar(top, "product_id", "units", ",.3s", horizontal=True), top),
        ("Event days", "Units against the same weekday one and two weeks either side. "
         "Most events occur on only 4 to 6 days, so single years matter",
         _bar(events, "event", "difference", "+.0%", horizontal=True), events),
        ("SNAP days by category", "Difference from other days, after removing the usual weekly level",
         _bar(tables["snap"], "category", "difference", "+.1%"), tables["snap"]),
        ("Price level", "Units per product-day by price band",
         _bar(tables["price_bands"], "price_band", "units_per_product_day", ".2f"),
         tables["price_bands"]),
        ("Price changes", "Median difference in a product's units, 28 days from the change against the 28 days "
         "before. No change shows the usual drift",
         _bar(tables["price_changes"], "price_change", "median_difference", "+.1%"),
         tables["price_changes"]),
    ]
    sections = []
    for number, (title, note, figure, table) in enumerate(charts):
        chart = figure.to_html(full_html=False, include_plotlyjs=number == 0, config=CONFIG)
        data = table.to_html(index=False, border=0, float_format=lambda value: f"{value:,.3f}")
        sections.append(
            f"<h2>{html.escape(title)}</h2><p class='note'>{html.escape(note)}</p>{chart}"
            f"<details><summary>Data table</summary><div class='table'>{data}</div></details>"
        )
    lines = [line for line in summary.splitlines() if line]
    points = "".join(f"<li>{html.escape(line[2:])}</li>" for line in lines[1:-1])
    title = f"Demand report: {html.escape(store)}"
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{title}</title>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<style>{STYLE}</style></head><body><h1>{title}</h1><ul>{points}</ul>"
        f"<p class='note'>{html.escape(lines[-1])}</p>{''.join(sections)}</body></html>"
    )


def _bar(table, label: str, value: str, number: str, horizontal: bool = False) -> go.Figure:
    """Bars with a value at each end; negative differences use the opposite color."""
    names, values = table[label].astype(str), table[value].astype("float64")
    signed = number.startswith("+")
    colors = [RED if signed and amount < 0 else BLUE for amount in values]
    text = [_compact(amount) if number == ",.3s" else f"{amount:{number}}" for amount in values]
    text = [{"-0%": "0%", "+0%": "0%"}.get(label, label) for label in text]
    x, y = (values, names) if horizontal else (names, values)
    figure = go.Figure(go.Bar(
        x=x, y=y, orientation="h" if horizontal else "v", marker_color=colors, text=text,
        textposition="outside", textfont_color=INK, cliponaxis=False,
        hovertemplate=("%{y}" if horizontal else "%{x}") + ": %{text}<extra></extra>",
    ))
    figure.update_layout(barcornerradius=4, bargap=0.35 if horizontal else max(0.6, 1 - 0.06 * len(table)))
    hidden = {"showticklabels": False, "showgrid": False, "zeroline": True, "zerolinecolor": GRID}
    if horizontal:
        figure.update_xaxes(**hidden)
        figure.update_yaxes(autorange="reversed", type="category", ticksuffix="  ")
        return _style(figure, 80 + 26 * max(len(table), 3))
    figure.update_yaxes(**hidden)
    figure.update_xaxes(type="category")
    return _style(figure, 300)


def _line(table, x: str, y: str) -> go.Figure:
    figure = go.Figure(go.Scatter(
        x=table[x], y=table[y], mode="lines", line={"color": BLUE, "width": 2},
        hovertemplate="%{x|%b %Y}: %{y:,.0f}<extra></extra>",
    ))
    figure.update_layout(hovermode="x")
    figure.update_yaxes(rangemode="tozero", tickformat=",", gridcolor=GRID, zerolinecolor=GRID)
    figure.update_xaxes(showgrid=False)
    return _style(figure, 300)


def _style(figure: go.Figure, height: int) -> go.Figure:
    return figure.update_layout(
        height=height, margin={"l": 10, "r": 50, "t": 30, "b": 30}, showlegend=False,
        paper_bgcolor="#fff", plot_bgcolor="#fff",
        font={"family": "system-ui, sans-serif", "color": MUTED, "size": 13},
        xaxis_automargin=True, yaxis_automargin=True,
    )


def _signed(share: float) -> str:
    return "0.0%" if abs(share) < 0.0005 else f"{share:+.1%}"


def _compact(amount: float) -> str:
    for size, suffix in ((1e6, "M"), (1e3, "K")):
        if amount >= size:
            return f"{amount / size:.2f}{suffix}" if suffix == "M" else f"{amount / size:.0f}{suffix}"
    return f"{amount:.0f}"
