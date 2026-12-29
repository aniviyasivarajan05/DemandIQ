"""What to order, how much and why."""

import pandas as pd
import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import get_all

SORTS = {"Avoided lost sales": ("avoided_lost_sales", "desc"), "Order cost": ("order_cost", "desc"),
         "Order units": ("order_units", "desc"), "Product ID": ("product_id", "asc")}
DECISIONS = {"Order": "order", "No order": "no order", "All": None}

ui.header("Recommendations", "What to order, how much and why. For review by a person, not orders to place.")
warning = st.container()


def more(column) -> dict:
    sort, order = SORTS[column.selectbox("Sort by", list(SORTS), key="orders_sort")]
    return {"sort": sort, "order": order}


filters = ui.product_filters("orders", more)
with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    decision = st.segmented_control("Decision", list(DECISIONS), default="Order", required=True, key="decision")
    conflicts = st.toggle("Only products with conflicting rules", key="conflicts",
                          help="For example, when the smallest order is larger than the cover limit")
rows = get_all("/recommendations", decision=DECISIONS[decision], conflicts_only=conflicts or None, **filters)
with warning:
    ui.simulated_warning(rows)
if not rows.data:
    ui.empty("No recommendation matches the search and filters.")
    ui.notes(rows)
    st.stop()

frame = pd.DataFrame(rows.data)
due = frame[frame["order_units"] > 0]
cards = [("Products to order", ui.number(len(due)), "decision", f"of {len(frame):,} in the list",
          "At or below their reorder point"),
         ("Units to order", ui.number(due["order_units"].sum()), "order_units", "in whole packs",
          "Orders are whole packs of the assumed size"),
         ("Order cost", ui.number(due["order_cost"].sum()), "order_cost", "at assumed unit cost",
          "In the currency of the prices"),
         ("Avoided lost sales", ui.number(due["avoided_lost_sales"].sum()), "avoided_lost_sales",
          "until the next chance to order", "Expected, in the currency of the prices")]
for column, (label, value, field, text, details) in zip(st.columns(4), cards):
    with column:
        ui.metric(label, value, rows.kind(field), text, help=details)

with ui.card("Why this decision?", rows.kind("reason")):
    chosen = st.selectbox("Product", frame["product_id"].tolist(), width=320)
    row = next(row for row in rows.data if row["product_id"] == chosen)
    units = f"Order {ui.number(row['order_units'])} units" if row["order_units"] else "No order"
    st.markdown(f"**{units}.** {ui.plain(row['reason'])}")
    if row["conflict"]:
        st.warning(ui.plain(row["conflict"]), icon=":material/warning:")

with ui.card("Recommendations", key="list") as box:
    ui.table(box, [{**row, "decision": ui.words(row["decision"]), "decided_by": ui.words(row["decided_by"]).replace("Reorder point gap", "Reorder gap")}
              for row in rows.data], {
        "product_id": ("Product", "text"), "decision": ("Decision", "text"),
        "order_units": ("Order units", "0"), "order_cost": ("Cost", "0", "At assumed unit cost"),
        "stock_position": ("Stock", "0", "Units on hand and on order"),
        "reorder_point_units": ("Reorder point", "0", "Order when stock falls to this many units"),
        "decided_by": ("Size decided by", "text", "The rule that set the size of the order"),
        "days_of_cover_after": ("Days of cover after", "0", "Days that the stock will last after the order"),
        "avoided_lost_sales": ("Avoided lost sales", "0", "Expected until the next chance to order"),
        "reason": ("Reason", "large")}, rows, height=460)
    st.download_button(f"Download {len(frame):,} rows as CSV", frame.to_csv(index=False), "recommendations.csv",
                       "text/csv", icon=":material/download:", type="primary", on_click="ignore",
                       help="All rows and columns of the current filters. The column stock_source says whether the "
                            "stock is simulated.")

ui.notes(rows)
