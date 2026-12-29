"""The look of the dashboard: colours, styles, logo, cards, tables and charts.

The theme itself is in .streamlit/config.toml. The CSS here only adds what the theme cannot do, and
relies on the classes that Streamlit makes from container keys.
"""

import re
from contextlib import contextmanager
from datetime import date
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from demandiq.dashboard.client import KINDS, Reply, get

TEAL, LIGHT, PALE = "#0F766E", "#99D5CC", "#DDF1EE"
PAGE, CARD, INK, MUTED, GRID = "#F6F3EC", "#FFFFFF", "#1C2526", "#5B6667", "#E8E4DA"
RED, AMBER = "#C0362C", "#D98A1F"  # Red: stockouts and errors. Amber: overstock and caution.
SHADES = [[0, "#F3FAF8"], [0.25, PALE], [0.5, LIGHT], [0.75, "#4FA79D"], [1, TEAL]]
FONT = '"Source Sans", "Source Sans Pro", "Segoe UI", sans-serif'

LOGO = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 176 36" width="176" height="36">
<rect x="0" y="3" width="30" height="30" rx="9" fill="{TEAL}"/>
<path d="M7 24 L13 18 L17 21 L23 12" fill="none" stroke="{CARD}" stroke-width="3"
 stroke-linecap="round" stroke-linejoin="round"/><circle cx="23" cy="12" r="2.6" fill="{LIGHT}"/>
<text x="39" y="26" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="22" font-weight="700"
 letter-spacing="-0.4" fill="{INK}">Demand<tspan fill="{TEAL}">IQ</tspan></text></svg>"""

CSS = f"""<style>
.stApp {{ background: {PAGE}; }}
/* Pages start below the toolbar of Streamlit, which is 3.75rem high and stays in place when scrolling. */
.stMainBlockContainer {{ max-width: 1500px; padding: 4.25rem 2.5rem 3rem; }}
.stAppHeader {{ background: {PAGE}; }}
[class*="st-key-card_"] {{ background: {CARD}; border-radius: 1.1rem; padding: 1rem 1.1rem;
  box-shadow: 0 1px 2px rgba(28, 37, 38, .05), 0 6px 20px rgba(28, 37, 38, .04); }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; opacity: 1; }}
[data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}
[class*="st-key-card_"] h4 {{ padding: 0 0 1rem; }}
[class*="st-key-figure_"] [data-testid="stMarkdown"] p {{ font-size: .875rem; }}
[class*="st-key-figure_"] .stMarkdownBadge {{ font-size: .75rem; }}
[class*="st-key-figure_"] [data-testid="stCaptionContainer"] strong {{ color: {INK}; }}
.st-key-period, .st-key-caution {{ border-radius: .75rem; padding: .35rem .8rem; background: {PALE}; }}
.st-key-caution {{ background: #FDF0DA; }}
.st-key-card_hero {{ background: {TEAL}; }}
.dq-hero {{ color: {CARD}; font-size: .875rem; }} .dq-hero b {{ display: block; font-size: 2.7rem; line-height: 1.2; }}
.dq-hero p {{ margin: 0; font-size: .875rem; line-height: 1.45; }}
.dq-hero i {{ font-style: normal; font-size: .75rem; background: {PALE}; color: {INK};
  border-radius: .5rem; padding: .1rem .5rem; margin-left: .4rem; white-space: nowrap; }}
.dq-meter {{ height: .5rem; border-radius: 1rem; background: #ECEAE3; margin: .3rem 0; overflow: hidden; }}
.dq-meter span {{ display: block; height: 100%; border-radius: 1rem; }}
[data-testid="stSidebarNavLink"] {{ border-radius: .75rem; padding: .4rem .7rem; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {INK}; }}
[data-testid="stSidebarNavLink"][aria-current="page"] * {{ color: {CARD}; }}
@media (max-width: 640px) {{
  .stMainBlockContainer {{ padding: 4.25rem .9rem 2rem; }}
  [class*="st-key-card_"] {{ padding: 1rem; }} .dq-hero b {{ font-size: 2.5rem; }}
  /* Room for the buttons that Streamlit always shows above a table on a touch screen. */
  [data-testid="stDataFrame"] {{ margin-top: 2.4rem; }}
}}
</style>"""


# Text


def number(value, digits: int = 0) -> str:
    return "–" if value is None or pd.isna(value) else f"{value:,.{digits}f}"


def percent(value, digits: int = 0, sign: bool = False) -> str:
    if value is None or pd.isna(value):
        return "–"
    text = f"{value:{'+' if sign else ''},.{digits}%}"
    return text.lstrip("+-") if not float(text.strip("+-%").replace(",", "")) else text


def day(value: str | None, year: bool = True) -> str:
    if not value:
        return "–"
    found = date.fromisoformat(value)
    return f"{found.day} {found:%b %Y}" if year else f"{found.day} {found:%b}"


def words(name: str) -> str:
    """A code such as demand_forecasting or FOODS as text."""
    text = str(name).replace("_", " ")
    return text[:1].upper() + text[1:]


MODELS = {
    "blend_50_50": "Blend", "lightgbm_weekly": "Weekly LightGBM",
    "lightgbm": "LightGBM", "xgboost": "XGBoost", "random_forest": "Random Forest", "lstm": "LSTM",
    "moving_average_28": "28-day average", "seasonal_naive": "Seasonal naive", "naive": "Naive"}


def model_name(name: str) -> str:
    return MODELS.get(name, words(name))


def plain(text: str) -> str:
    """Text from the data, without a meaning in Markdown."""
    return re.sub(r"([\\`*_{}\[\]<>#$~|:])", r"\\\1", str(text))


def tags(*kinds: str) -> str:
    """Small neutral tags, for use beside a title."""
    return " ".join(f":gray-badge[{kind.capitalize()}]" for kind in KINDS if kind in kinds)


# Parts of a page


def strip(key: str, icon: str, text: str, help: str | None = None) -> None:
    """One slim coloured line."""
    with st.container(key=key, width="content"):
        st.markdown(f":material/{icon}: {text}", help=help)


def header(title: str, text: str, dataset: str = "m5") -> None:
    """The title of a page beside the period of its data, which is always in the past."""
    rows = get("/datasets").data
    row = next((row for row in rows if row["name"].split("_")[0] == dataset.split("_")[0]), None)
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute", gap="small"):
        st.title(title, anchor=False, width="content")
        if row and row["last_date"]:
            strip("period", "history", f"**Historical data, not live.** {plain(row['title'])} ends in "
                  f"{date.fromisoformat(row['last_date']):%B %Y}.",
                  f"The data covers {day(row['first_date'])} to {day(row['last_date'])}.")
        elif row:
            strip("period", "history", f"**Historical data, not live.** {plain(row['title'])} has no dates.")
    st.caption(text)


class Card:
    """The title of a card. Tables add the kinds of their columns to it."""

    def __init__(self, title: str | None, kinds: tuple[str, ...], help: str | None):
        self.title, self.kinds, self.help = title, kinds, help
        self.place = st.empty() if title else None
        self.show()

    def add(self, *kinds: str) -> None:
        self.kinds += kinds
        self.show()

    def show(self) -> None:
        if self.place:
            self.place.markdown(f"#### {self.title} {tags(*self.kinds)}".rstrip(), help=self.help)


@contextmanager
def card(title: str | None, *kinds: str, text: str | None = None, help: str | None = None, key: str | None = None,
         **options):
    """A white card. The kinds of its values stand beside the title, and details are in the tooltip."""
    slug = re.sub(r"\W+", "_", key or title).lower()
    with st.container(key=f"card_{slug}", gap="xsmall", **options):
        found = Card(title, kinds, help)
        if text:
            st.caption(text)
        yield found


def figure(label: str, value: str, kind: str, *lines: str, help: str | None = None, meter: float | None = None,
           color: str = TEAL, icon: str = "", key: str | None = None) -> None:
    """One large number with its title and tag, and at most two short lines below."""
    if len(lines) > 2:
        raise ValueError("Put details in the tooltip: a figure has at most two lines")
    slug = re.sub(r"\W+", "_", key or label).lower()
    with st.container(key=f"figure_{slug}", gap="xxsmall"):
        st.markdown(f"{icon} {label} {tags(kind)}".strip(), help=help)
        st.metric(label, value, label_visibility="collapsed")
        if meter is not None:
            share = min(max(meter, 0), 1)
            st.html(f'<div class="dq-meter"><span style="width:{share:.1%};background:{color}"></span></div>')
        if lines:
            st.caption("  \n".join(lines))


def metric(label: str, value: str, kind: str, *lines: str, key: str | None = None, **options) -> None:
    """A figure in a card of its own."""
    slug = re.sub(r"\W+", "_", key or label).lower()
    with st.container(key=f"card_{slug}", height="stretch"):
        figure(label, value, kind, *lines, key=key, **options)


def hero(label: str, value: str, kind: str, first: str, second: str, trend: pd.DataFrame) -> None:
    """The highlighted card, with a small line for the course of the value."""
    with st.container(key="card_hero", height="stretch", gap="xxsmall"):
        st.html(f'<div class="dq-hero">{escape(label)} <i>{escape(kind.capitalize())}</i><b>{escape(value)}</b>'
                f'<p>{escape(first)}<br>{escape(second)}</p></div>')
        line = go.Figure(go.Scatter(
            x=trend["date"], y=trend["value"], mode="lines", line={"color": PALE, "width": 2.5}, cliponaxis=False,
            hovertemplate="%{x|%d %b %Y}: %{y:,.0f} units<extra></extra>"))
        style(line, 44)
        line.update_layout(margin={"l": 3, "r": 3, "t": 4, "b": 4}, paper_bgcolor=TEAL, plot_bgcolor=TEAL)
        line.update_xaxes(visible=False)
        line.update_yaxes(visible=False)
        plot(line, f"{label} by day", key="hero_trend")


def empty(text: str) -> None:
    st.info(text, icon=":material/search_off:")


def simulated_warning(reply: Reply) -> None:
    """The warning of the API about made-up stock, at the top of the page."""
    for note in reply.notes:
        if note.startswith("SIMULATED STOCK"):
            strip("caution", "science", plain(note))


def notes(*replies: Reply) -> None:
    """All notes that came with the values of the page."""
    found = list(dict.fromkeys(note for reply in replies for note in reply.notes))
    if found:
        with card("Notes on these figures", key="notes"):
            st.markdown("\n".join(f"- {plain(note.replace('`', chr(34)))}" for note in found))


NUMBER = {
    "0": {"format": "localized", "step": 1}, "1": {"format": "localized"}, "2": {"format": "%.2f"},
    "3": {"format": "%.3f"}, "%": {"format": "%.1f%%"}, "3%": {"format": "%.3f%%"}}


def frame(rows: list[dict], columns: dict[str, tuple]) -> pd.DataFrame:
    """The chosen fields with their labels. Each column is a label, a number format and a tooltip."""
    table = pd.DataFrame(rows, columns=list(columns))
    for name, (_, style_name, *_) in columns.items():
        if style_name in NUMBER:
            table[name] = pd.to_numeric(table[name])
            if style_name in ("0", "1"):
                table[name] = table[name].round(int(style_name))
            elif style_name.endswith("%"):
                table[name] = table[name] * 100
    return table.rename(columns={name: spec[0] for name, spec in columns.items()})


def table(box: Card, rows: list[dict], columns: dict[str, tuple], reply: Reply, prefix: str = "",
          height="content") -> None:
    """A table in a card. The kind of every column is below the table and in the tooltip of the column."""
    config, found = {}, {}
    for name, (label, style_name, *more) in columns.items():
        kind = found[label] = reply.types[prefix + name]
        text = f"{more[0] if more else label}. {kind.capitalize()} value."
        if style_name in NUMBER:
            config[label] = st.column_config.NumberColumn(help=text, **NUMBER[style_name])
        else:
            config[label] = st.column_config.TextColumn(
                help=text, width=style_name if style_name in ("small", "medium", "large") else None)
    box.add(*found.values())
    st.dataframe(frame(rows, columns), hide_index=True, column_config=config, height=height, placeholder="–",
                 alt=f"{box.title}: {', '.join(found)}")
    groups = {kind: [label for label, value in found.items() if value == kind] for kind in KINDS}
    if len(set(found.values())) > 1:
        st.caption(". ".join(f"**{kind.capitalize()}:** {', '.join(labels)}" for kind, labels in groups.items()
                             if labels))


# Filters


def clean(text: str) -> str | None:
    """A search text as the API accepts it: without control characters and spaces around it."""
    return "".join(letter for letter in text if letter.isprintable()).strip() or None


def product_filters(name: str, extra=None) -> dict:
    """Search and filters shared by the lists of products. Returns the parameters for the API."""
    departments = sorted({row["group"] for row in get("/forecasts/totals", group_by="department").data})
    categories = sorted({row["group"] for row in get("/forecasts/totals", group_by="category").data})
    classes = get("/inventory/summary").data["classes"]
    with card(None, key=f"filters_{name}"):
        columns = st.columns([1.7, 1.3, 1.3, 1, 1] + ([1.9] if extra else []))
        search = columns[0].text_input(
            "Search", max_chars=60, placeholder="Part of a product ID", key=f"{name}_search")
        category = columns[1].selectbox(
            "Category", categories, index=None, placeholder="All", key=f"{name}_category")
        department = columns[2].selectbox(
            "Department", [item for item in departments if not category or item.startswith(category)],
            index=None, placeholder="All", key=f"{name}_department")
        abc = columns[3].selectbox(
            "ABC", sorted({row["abc"] for row in classes}), index=None, placeholder="All", key=f"{name}_abc",
            help="Share of revenue: A products earn the most, C products the least.")
        xyz = columns[4].selectbox(
            "XYZ", sorted({row["xyz"] for row in classes}), index=None, placeholder="All", key=f"{name}_xyz",
            help="How steady sales are: X is steady, Z is irregular.")
        more = extra(columns[5]) if extra else {}
    return {"search": clean(search), "category": category, "department": department, "abc": abc, "xyz": xyz,
            **more}


def paged(path: str, name: str, page_size: int = 15, **params) -> tuple[Reply, callable]:
    """One page of a list, and a function that draws the page buttons."""
    # The filters are part of the key, so a new search starts on page 1.
    key = f"{name}_page_{sorted((item, value) for item, value in params.items() if value is not None)}"
    page = st.session_state.get(key, 1)
    reply = get(path, page=page, page_size=page_size, **params)

    def buttons() -> None:
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            first = (page - 1) * page_size
            st.caption(f"{first + 1:,} to {first + len(reply.data):,} of {reply.total:,}")
            if reply.pages > 1:
                st.pagination(reply.pages, key=key)

    return reply, buttons


# Charts


def style(figure: go.Figure, height: int = 320) -> go.Figure:
    figure.update_layout(
        height=height, margin={"l": 8, "r": 12, "t": 8, "b": 8}, paper_bgcolor=CARD, plot_bgcolor=CARD,
        font={"family": FONT, "size": 14, "color": INK}, dragmode=False, barcornerradius=4,
        hoverlabel={"bgcolor": CARD, "bordercolor": GRID, "font": {"family": FONT, "color": INK, "size": 14}},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": None})
    axis = {"gridcolor": GRID, "linecolor": GRID, "zerolinecolor": GRID, "tickfont": {"color": MUTED},
            "title": {"font": {"color": MUTED, "size": 13}}, "automargin": True, "fixedrange": True}
    figure.update_xaxes(showgrid=False, **axis)
    figure.update_yaxes(**axis)
    return figure


def plot(figure: go.Figure, text: str, key: str | None = None) -> None:
    """Show a chart, with a description for screen readers."""
    st.plotly_chart(figure, theme=None, key=key, alt=text, config={"displayModeBar": False})


def sales_and_forecast(sales: list[dict], forecast: list[dict], height: int = 330) -> go.Figure:
    """Past sales, then the forecast, with ranges if the rows have quantiles."""
    figure = go.Figure()
    days = [row["date"] for row in forecast]
    if forecast and "q95" in forecast[0]:
        for low, high, color, name in (("q05", "q95", PALE, "90% range"), ("q25", "q75", LIGHT, "50% range")):
            figure.add_scatter(x=days, y=[row[low] for row in forecast], mode="lines", line_width=0,
                               showlegend=False, hoverinfo="skip")
            figure.add_scatter(
                x=days, y=[row[high] for row in forecast], mode="lines", line_width=0, fill="tonexty",
                fillcolor=color, name=name, customdata=[row[low] for row in forecast],
                hovertemplate="%{customdata:,.1f} to %{y:,.1f}")
    digits = ",.1f" if forecast and forecast[0]["forecast"] < 1000 else ",.0f"
    figure.add_scatter(x=[row["date"] for row in sales], y=[row["units"] for row in sales], name="Sales",
                       mode="lines", line={"color": INK, "width": 1.6}, hovertemplate="%{y:,.0f}")
    figure.add_scatter(x=days, y=[row["forecast"] for row in forecast], name="Forecast", mode="lines",
                       line={"color": TEAL, "width": 2.6}, hovertemplate=f"%{{y:{digits}}}")
    style(figure, height)
    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(tickformat="%d %b<br>%Y", nticks=7, hoverformat="%a %d %b %Y")
    figure.update_yaxes(title_text="Units per day", rangemode="tozero", tickformat=",")
    return figure


def bars(labels: list, values: list, text: list[str], highlight=None) -> go.Figure:
    """Horizontal bars with the value at the end. `highlight` names the bars in the main colour."""
    colors = [TEAL if highlight is None or label in highlight else LIGHT for label in labels]
    figure = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors, width=0.62, text=text, cliponaxis=False,
        textposition="outside", hovertemplate="%{y}: %{text}<extra></extra>"))
    style(figure, 30 + 30 * max(len(labels), 2))
    figure.update_xaxes(showticklabels=False, range=[0, max(values, default=1) * 1.35])
    figure.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ", tickfont_color=INK, type="category")
    return figure


def ranges(labels: list, values: list, low: list, high: list, text: list[str], hover: list[str]) -> go.Figure:
    """A dot for each value on a line for its range, with the value next to the line."""
    figure = go.Figure()
    for label, start, end in zip(labels, low, high):
        figure.add_scatter(x=[start, end], y=[label, label], mode="lines", line={"color": LIGHT, "width": 7},
                           hoverinfo="skip")
    figure.add_scatter(x=values, y=labels, mode="markers", customdata=hover, cliponaxis=False,
                       marker={"color": TEAL, "size": 12, "line": {"color": CARD, "width": 2}},
                       hovertemplate="%{y}: %{customdata}<extra></extra>")
    # The values stand on the side that is away from zero.
    left, right = min(0, *low), max(0, *high)
    negative = right == 0
    figure.add_scatter(x=low if negative else high, y=labels, mode="text", hoverinfo="skip", cliponaxis=False,
                       text=[f"{item}   " if negative else f"   {item}" for item in text],
                       textposition="middle left" if negative else "middle right")
    style(figure, 30 + 30 * max(len(labels), 2))
    room = right - left
    figure.update_layout(showlegend=False)
    figure.update_xaxes(showticklabels=False, zeroline=True, zerolinecolor=MUTED,
                        range=[left - room * (0.3 if negative else 0.04), right + room * (0.04 if negative else 0.3)])
    figure.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ", tickfont_color=INK, type="category")
    return figure


def columns(labels: list, values: list, text: list[str], title: str) -> go.Figure:
    figure = go.Figure(go.Bar(
        x=labels, y=values, marker_color=TEAL, width=0.5, text=text, textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{text}<extra></extra>"))
    style(figure, 240)
    figure.update_xaxes(tickfont_color=INK, type="category")
    figure.update_yaxes(showticklabels=False, showgrid=False, title_text=title,
                        range=[0, max(values, default=1) * 1.15])
    return figure


def heatmap(values: list[list], x: list, y: list, text: list[list] | None, hover: list[list],
            height: int) -> go.Figure:
    figure = go.Figure(go.Heatmap(
        z=values, x=x, y=y, customdata=hover, colorscale=SHADES, showscale=False, xgap=3, ygap=3,
        hoverongaps=False, hovertemplate="%{customdata}<extra></extra>"))
    style(figure, height)
    figure.update_xaxes(type="category", side="top", tickangle=0, tickfont_size=12)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False, ticksuffix="  ")
    if text:
        # White only on the darkest cells, so every number is easy to read.
        found = [value for line in values for value in line if value is not None]
        limit = min(found) + 0.85 * (max(found) - min(found))
        for name, line, labels in zip(y, values, text):
            for column, value, label in zip(x, line, labels):
                if value is not None:
                    figure.add_annotation(x=column, y=name, text=label, showarrow=False,
                                          font={"size": 13, "color": CARD if value > limit else INK})
    return figure
