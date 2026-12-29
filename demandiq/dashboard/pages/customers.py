"""Groups of customers and how many came back."""

import pandas as pd
import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import get

ui.header("Customers", "Who buys, how much they are worth and how many come back.", "online_retail_ii")
reply = get("/customers")
segments = reply.data["segments"]
if not segments:
    ui.empty("There are no customer results.")
    st.stop()

ranked = sorted(segments, key=lambda row: -row["net_value"])
best = ranked[0]
# Rows of single first months. The others are sums over all of them.
retention = [row for row in reply.data["retention"] if row["cohort"][:1].isdigit() and row["is_complete"]]
month = [row for row in retention if row["months_since"] == 1]
back = sum(row["active"] for row in month) / sum(row["customers"] for row in month) if month else None
cards = [
    ("Customers", ui.number(sum(row["customers"] for row in segments)), reply.kind("segments.customers"),
     f"in {len(segments)} segments", None),
    ("Net value", ui.number(sum(row["net_value"] for row in segments)), reply.kind("segments.net_value"),
     "purchases minus returns", "In the currency of the data"),
    (f"Share of {best['name'].lower()}", ui.percent(best["share_of_net_value"]),
     reply.kind("segments.share_of_net_value"), f"from {ui.percent(best['share_of_customers'])} of customers", best["rule"] and ui.words(best["rule"])),
    ("Back one month later", ui.percent(back), reply.kind("retention.active", "retention.customers"),
     "of new customers", "Bought again in the month after their first order")]
for column, (label, value, kind, text, details) in zip(st.columns(4), cards):
    with column:
        ui.metric(label, value, kind, text, help=details)

with ui.card("Segments", reply.kind("segments.customers", "segments.net_value"),
             text="Share of customers and share of net value") as box:
    figure = ui.go.Figure()
    for field, label, color in (("share_of_customers", "Share of customers", ui.LIGHT),
                                ("share_of_net_value", "Share of net value", ui.TEAL)):
        values = [row[field] for row in ranked]
        figure.add_bar(y=[row["name"] for row in ranked], x=values, name=label, orientation="h", marker_color=color,
                       text=[ui.percent(value) for value in values], textposition="outside", cliponaxis=False,
                       hovertemplate="%{x:.1%}")
    ui.style(figure, 80 + 54 * len(ranked))
    figure.update_layout(barmode="group", bargap=0.3, bargroupgap=0.12, hovermode="y unified")
    figure.update_xaxes(showticklabels=False, range=[0, max(
        max(row["share_of_net_value"], row["share_of_customers"]) for row in ranked) * 1.12])
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=ui.INK, ticksuffix="  ")
    ui.plot(figure, "Share of customers and of net value by segment")
    fields = {"name": ("Segment", "text"), "customers": ("Customers", "0"),
              "median_recency": ("Days since last order", "0", "Median of the group"),
              "median_orders": ("Orders", "0", "Median of the group"),
              "median_net_value": ("Net value per customer", "0", "Median of the group")}
    ui.table(box, [{**row, "rule": ui.words(row["rule"])} for row in ranked], {**fields, "rule": ("Rule", "large")}, reply, "segments.")

with ui.card("Customers who came back", reply.kind("retention.retention"),
             text="Share who bought again, by first month and months since then",
             help="The last month of the data is not over, so it is left out."):
    # The last month of the data is not over, so its values are left out.
    rows = pd.DataFrame([row for row in retention if row["months_since"] > 0])
    if rows.empty:
        ui.empty("There are no results on returning customers.")
    else:
        grid = rows.pivot(index="cohort", columns="months_since", values="retention")
        values = [[None if pd.isna(value) else value for value in line] for line in grid.to_numpy().tolist()]
        names = [f"{pd.Timestamp(name):%b %Y}" for name in grid.index]
        ui.plot(ui.heatmap(
            values, [str(name) for name in grid.columns], names, None,
            [["" if value is None else f"First order {name}, {later} months later: {value:.0%} bought again"
              for later, value in zip(grid.columns, line)] for name, line in zip(names, values)],
            70 + 22 * len(names)), "Returning customers by first month")
        st.caption(f"Darker means more came back, up to {rows['retention'].max():.0%}")

if reply.data["clusters"]:
    with ui.card("Clusters", text="Groups found by an algorithm, without rules") as box:
        ui.table(box, reply.data["clusters"], {
            **fields, "name": ("Cluster", "text"), "share_of_customers": ("Share of customers", "%"),
            "share_of_net_value": ("Share of net value", "%")}, reply, "clusters.")

ui.notes(reply)
