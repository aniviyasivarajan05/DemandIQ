"""Sales with and without promotions, from two datasets."""

import re

import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import get

SOURCES = {"Favorita, unit sales": "favorita", "Rossmann, revenue": "rossmann"}

top = st.container()
choice = st.segmented_control("Dataset", list(SOURCES), default=next(iter(SOURCES)), required=True, key="promotions")
dataset = SOURCES[choice]
with top:
    ui.header("Promotions", "How sales differed on days with promotions. These are associations, not proven effects.",
              dataset)
reply = get("/promotions", dataset=dataset)
rows = [row for row in reply.data if row["difference"] is not None]
if not rows:
    ui.empty("There are no promotion results for this dataset.")
    ui.notes(reply)
    st.stop()

kind = reply.kind("difference", "low", "high")
grouping = "Family"
if dataset == "rossmann":
    names = list(dict.fromkeys(row["grouping"] for row in rows))
    grouping = st.segmented_control("Compare by", names, default=names[0], required=True, key="grouping")
chosen = [row for row in rows if row["grouping"] == grouping]
what = "Unit sales" if chosen[0]["outcome"] == "units" else "Revenue"
if dataset == "favorita":
    chosen = sorted(chosen, key=lambda row: -row["difference"])


def name(row: dict) -> str:
    """The families of Favorita are in capitals: HOME AND KITCHEN II becomes Home and kitchen II."""
    if dataset != "favorita":
        return ui.words(row["group_name"])
    text = row["group_name"].capitalize().replace(",", ", ")
    return re.sub(r" i+$", lambda found: found.group().upper(), text)


def describe(row: dict) -> str:
    return (f"{ui.percent(row['difference'], sign=True)}, range {ui.percent(row['low'], sign=True)} to "
            f"{ui.percent(row['high'], sign=True)}")


with ui.card(f"{what} on promotion days", kind,
             text="Difference to days without promotions", help="The bar is the 95% range."):
    # One value far above all others would squeeze them, so it is given in words.
    beyond = []
    while len(chosen) > 2 and dataset == "favorita" and chosen[0]["low"] > 3 * chosen[1]["high"]:
        beyond.append(chosen.pop(0))
    ui.plot(ui.ranges([name(row) for row in chosen], [row["difference"] for row in chosen],
                      [row["low"] for row in chosen], [row["high"] for row in chosen],
                      [ui.percent(row["difference"], sign=True) for row in chosen], [describe(row) for row in chosen]),
            f"Difference in {what.lower()} on promotion days")
    for row in beyond:
        st.markdown(f"**Too large for the chart:** {ui.plain(name(row))}, {describe(row)}.")
    missing = [name(row) for row in reply.data if row["difference"] is None]
    if missing:
        st.caption(f"Too few promotion days: {', '.join(missing)}")

with ui.card("All results", key="promotion_table") as box:
    shown = [{**row, "group_name": name(row), "status": ui.words(row["status"]) if row["status"] else None} for row in reply.data
             if row["grouping"] == grouping]
    fields = {"group_name": ("Group", "text"), "difference": ("Difference", "%"), "low": ("Low", "%", "Low end of the 95% range"),
              "high": ("High", "%", "High end of the 95% range"), "store_days": ("Store days", "0"),
              "promoted_store_days": ("With promotion", "0", "Store days with a promotion")}
    if dataset == "favorita":
        fields |= {"typical_items": ("Items promoted", "0", "Typical number of promoted items on such a day"),
                   "status": ("Status", "text")}
    else:
        fields |= {"mean_without": ("Mean without", "0", "Mean revenue of a store on a day without a promotion"),
                   "mean_with": ("Mean with", "0", "Mean revenue of a store on a day with a promotion")}
    ui.table(box, shown, fields, reply)

ui.notes(reply)
