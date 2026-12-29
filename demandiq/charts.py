"""Charts and the HTML page shared by all reports.

Plotly is imported when the first chart is made. The API uses modules that can draw charts, but
never draws one, and Plotly takes a lot of memory.
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import plotly.graph_objects as go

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


def render_page(
    title: str, points: Iterable[str], note: str,
    charts: Iterable[tuple[str, str, go.Figure, pd.DataFrame]],
) -> str:
    """Return a page that works offline: key points, then charts with their data tables.

    Each chart is a title, a note, the figure and its table.
    """
    sections = []
    for number, (heading, caption, figure, table) in enumerate(charts):
        chart = figure.to_html(full_html=False, include_plotlyjs=number == 0, config=CONFIG)
        data = table.to_html(index=False, border=0, float_format=lambda value: f"{value:,.3f}")
        sections.append(
            f"<h2>{html.escape(heading)}</h2><p class='note'>{html.escape(caption)}</p>{chart}"
            f"<details><summary>Data table</summary><div class='table'>{data}</div></details>"
        )
    items = "".join(f"<li>{html.escape(point)}</li>" for point in points)
    title = html.escape(title)
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{title}</title>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<style>{STYLE}</style></head><body><h1>{title}</h1><ul>{items}</ul>"
        f"<p class='note'>{html.escape(note)}</p>{''.join(sections)}</body></html>"
    )


def bar_chart(table, label: str, value: str, number: str, horizontal: bool = False) -> go.Figure:
    """Bars with a value at each end; negative differences use the opposite color."""
    import plotly.graph_objects as go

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
        if values.min() < 0:
            # Room for the value beyond the longest bar on the left.
            room = 0.12 * (max(values.max(), 0) - values.min())
            figure.update_xaxes(range=[values.min() - room, max(values.max(), 0) + room])
        figure.update_yaxes(autorange="reversed", type="category", ticksuffix="  ")
        return style_chart(figure, 80 + 26 * max(len(table), 3))
    figure.update_yaxes(**hidden)
    figure.update_xaxes(type="category")
    return style_chart(figure, 300)


def line_chart(table, x: str, y: str) -> go.Figure:
    import plotly.graph_objects as go

    figure = go.Figure(go.Scatter(
        x=table[x], y=table[y], mode="lines", line={"color": BLUE, "width": 2},
        hovertemplate="%{x|%b %Y}: %{y:,.0f}<extra></extra>",
    ))
    figure.update_layout(hovermode="x")
    figure.update_yaxes(rangemode="tozero", tickformat=",", gridcolor=GRID, zerolinecolor=GRID)
    figure.update_xaxes(showgrid=False)
    return style_chart(figure, 300)


def curve_chart(
    table: pd.DataFrame, x: str, y: str, series: str, label: str, colors: dict[str, str],
    x_number: str, y_number: str, x_title: str,
) -> go.Figure:
    """One line per series over a measured x. Points too close to a named one are named on hover."""
    import plotly.graph_objects as go

    figure = go.Figure()
    space = 0.09 * (table[x].max() - table[x].min())
    for name, color in colors.items():
        rows = table[table[series] == name].sort_values(x)
        names, last = [], None
        for place, text in zip(rows[x], rows[label]):
            shown = last is None or place - last >= space
            names.append(text if shown else "")
            last = place if shown else last
        figure.add_trace(go.Scatter(
            x=rows[x], y=rows[y], name=name, mode="lines+markers+text", text=names,
            customdata=rows[label], textposition="bottom center" if figure.data else "top center", textfont={"color": INK, "size": 11},
            line={"color": color, "width": 2},
            marker={"size": 9, "line": {"color": "#fff", "width": 2}}, cliponaxis=False,
            hovertemplate="%{customdata}: %{y:" + y_number + "}, %{x:" + x_number + "}<extra></extra>"))
    style_chart(figure, 420)
    figure.update_yaxes(tickformat=y_number, gridcolor=GRID, zeroline=False)
    figure.update_xaxes(tickformat=x_number, showgrid=False, title=x_title)
    return figure.update_layout(
        showlegend=True, legend={"orientation": "h", "y": 1.12, "x": 0}, margin_r=80)


def interval_chart(
    table: pd.DataFrame, label: str, value: str, low: str, high: str, number: str
) -> go.Figure:
    """One dot per row with its interval, and a line at zero."""
    import plotly.graph_objects as go

    names, values = table[label].astype(str), table[value].astype("float64")
    text = [f"{middle:{number}} ({bottom:{number}} to {top:{number}})"
            for middle, bottom, top in zip(values, table[low], table[high])]
    figure = go.Figure(go.Scatter(
        x=values, y=names, mode="markers", customdata=text,
        marker={"color": BLUE, "size": 9},
        error_x={"type": "data", "symmetric": False, "array": table[high] - values,
                 "arrayminus": values - table[low], "color": BLUE, "thickness": 2, "width": 0},
        hovertemplate="%{y}: %{customdata}<extra></extra>",
    ))
    # The values stand in a column of their own, where they cannot cover an interval.
    # Rows are given by position, because a name such as "2015" would be read as a number.
    for position, shown in enumerate(text):
        figure.add_annotation(
            x=1.01, xref="paper", xanchor="left", y=position, text=shown, showarrow=False,
            font={"color": INK})
    figure.update_xaxes(tickformat=number, gridcolor=GRID, zeroline=True, zerolinecolor=MUTED,
                        rangemode="tozero")
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, ticksuffix="  ")
    style_chart(figure, 80 + 26 * max(len(table), 3))
    return figure.update_layout(margin_r=170)


def heatmap(table: pd.DataFrame, number: str) -> go.Figure:
    """One cell per row and column of the table, darker for higher values, each with its value."""
    import plotly.graph_objects as go

    values = table.astype("float64")
    text = [["" if pd.isna(value) else f"{value:{number}}" for value in row]
            for row in values.to_numpy()]
    figure = go.Figure(go.Heatmap(
        x=values.columns.astype(str), y=values.index.astype(str), z=values.to_numpy(), text=text,
        texttemplate="%{text}", colorscale=[[0, "#ffffff"], [1, BLUE]], showscale=False,
        zmin=0, xgap=2, ygap=2, hoverongaps=False,
        hovertemplate="%{y}, %{x}: %{text}<extra></extra>", textfont={"color": INK},
    ))
    figure.update_xaxes(type="category", side="top", showgrid=False)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, ticksuffix="  ")
    return style_chart(figure, 80 + 28 * max(len(table), 3))


def style_chart(figure: go.Figure, height: int) -> go.Figure:
    return figure.update_layout(
        height=height, margin={"l": 10, "r": 50, "t": 30, "b": 30}, showlegend=False,
        paper_bgcolor="#fff", plot_bgcolor="#fff",
        font={"family": "system-ui, sans-serif", "color": MUTED, "size": 13},
        xaxis_automargin=True, yaxis_automargin=True,
    )


def signed_share(share: float) -> str:
    return "0.0%" if abs(share) < 0.0005 else f"{share:+.1%}"


def _compact(amount: float) -> str:
    for size, suffix in ((1e6, "M"), (1e3, "K")):
        if amount >= size:
            return f"{amount / size:.2f}{suffix}" if suffix == "M" else f"{amount / size:.0f}{suffix}"
    return f"{amount:.0f}"


def multi_line_chart(
    table: pd.DataFrame, x: str, y: str, series: str, colors: dict[str, str], number: str
) -> go.Figure:
    """One line per value of `series`, with its fixed color from `colors`."""
    import plotly.graph_objects as go

    figure = go.Figure()
    for name, color in colors.items():
        rows = table[table[series] == name]
        if len(rows):
            figure.add_trace(go.Scatter(
                x=rows[x].astype(str), y=rows[y], name=name, mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 9, "line": {"color": "#fff", "width": 2}},
                hovertemplate="%{y:" + number + "}",
            ))
    style_chart(figure, 360)
    figure.update_yaxes(tickformat=number, gridcolor=GRID, zerolinecolor=MUTED)
    figure.update_xaxes(type="category", showgrid=False)
    return figure.update_layout(
        showlegend=True, hovermode="x unified", legend={"orientation": "h", "y": 1.15, "x": 0})
