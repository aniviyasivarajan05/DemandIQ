"""Stock compared with the order rules."""

import pandas as pd
import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import get, get_all

LOOK = {"out of stock": ("Out of stock", ui.RED, ":red[:material/error:]", "nothing left to sell",
                         "Products with no stock on hand"),
        "at or below reorder point": ("Time to order", ui.TEAL, "", "at or below reorder point",
                                      "Still in stock, but stock on hand and on order has fallen to the reorder point"),
        "within range": ("Within range", ui.TEAL, "", "nothing to do",
                         "Above the reorder point, and not more than the order rules build up"),
        "overstock": ("Overstock", ui.AMBER, ":orange[:material/warning:]", "above the planned maximum",
                      "More stock than the order rules would ever build up")}
SORTS = {"Highest stockout risk": ("stockout_risk_protection", "desc"),
         "Largest overstock value": ("overstock_value", "desc"),
         "Fewest days of cover": ("days_of_cover_on_hand", "asc"),
         "Largest safety stock": ("safety_stock", "desc"), "Product ID": ("product_id", "asc")}

ui.header("Stock Status", "Which products may run out, and which have too much stock.")
summary = get("/inventory/summary")
ui.simulated_warning(summary)

counts = {row["status"]: row["products"] for row in summary.data["statuses"]}
products = sum(counts.values())
order = [*LOOK, *(name for name in counts if name not in LOOK)]
for column, name in zip(st.columns(len(order)), order):
    label, color, icon, text, details = LOOK.get(name, (ui.words(name), ui.TEAL, "", "", None))
    count = counts.get(name, 0)
    with column:
        ui.metric(label, ui.number(count), summary.kind("statuses.products"),
                  f"{ui.percent(count / products if products else None)} of products", text, help=details,
                  meter=count / products if products else 0, color=color, icon=icon, key=f"status_{name}")

left, right = st.columns([1.2, 1])
with left, ui.card("ABC-XYZ classes", summary.kind("classes.products", "classes.revenue"), height="stretch",
                   help="A products earn the most revenue, C the least. X products sell steadily, Z irregularly."):
    value = st.segmented_control("Show", ["Products", "Revenue"], default="Products", required=True, key="abc_value",
                                 label_visibility="collapsed")
    classes = {(row["abc"], row["xyz"]): row[value.lower()] for row in summary.data["classes"]}
    abc, xyz = sorted({key[0] for key in classes}), sorted({key[1] for key in classes}, key=lambda name: (len(name), name))
    values = [[classes.get((row, column)) for column in xyz] for row in abc]
    ui.plot(ui.heatmap(
        values, xyz, abc, [["" if item is None else ui.number(item) for item in line] for line in values],
        [[f"Class {row}, {column}: {ui.number(item)} {'products' if value == 'Products' else 'revenue in 52 weeks'}"
          for column, item in zip(xyz, line)] for row, line in zip(abc, values)], 250),
        f"{value} by ABC and XYZ class")
with right:
    for column, (label, field, text, details) in zip(st.columns(2), (
            ("Safety stock", "safety_stock", "units", "Extra units for uncertain demand, for all products"),
            ("Overstock value", "overstock_value", "at assumed cost", "In the currency of the prices"))):
        with column:
            ui.metric(label, ui.number(summary.data[field]), summary.kind(field), text, help=details)
    with ui.card("Assumptions", summary.kind("assumptions.amount"), help="Choices, not data"):
        st.dataframe([{"Assumption": row["label"], "Value": "none" if row["amount"] is None else f"{row['amount']:g}",
                       "Meaning": ui.words(row["meaning"])} for row in summary.data["assumptions"]], hide_index=True,
                     height=178, alt="Assumptions with their values and meanings")


def more(column) -> dict:
    status = column.selectbox("Status", list(counts), index=None, placeholder="All", format_func=ui.words,
                              key="stock_status")
    return {"status": status}


filters = ui.product_filters("stock", more)
with ui.card("Products") as box:
    sort, direction = SORTS[st.selectbox("Sort by", list(SORTS), key="stock_sort", width=280)]
    rows, buttons = ui.paged("/inventory", "stock", sort=sort, order=direction, **filters)
    if rows.data:
        ui.table(box, [{**row, "status": ui.words(row["status"])} for row in rows.data], {
            "product_id": ("Product", "text"), "status": ("Status", "text"), "abc": ("ABC", "text"),
            "xyz": ("XYZ", "text"), "on_hand": ("On hand", "0", "Units in stock"),
            "on_order": ("On order", "0", "Units ordered but not delivered"),
            "daily_demand": ("Daily demand", "1", "Expected units a day"),
            "days_of_cover_on_hand": ("Days of cover", "0", "Days until the stock on hand is used up"),
            "reorder_point_units": ("Reorder point", "0", "Order when stock falls to this many units"),
            "safety_stock": ("Safety stock", "0", "Extra units for uncertain demand"),
            "stockout_risk_protection": ("Stockout risk", "%", "Chance of running out before the next order arrives"),
            "overstock_value": ("Overstock value", "0", "At assumed unit cost")}, rows)
        buttons()
        with st.container(horizontal=True):
            if st.toggle("Prepare a CSV of all matching products", key="stock_csv"):
                found = get_all("/inventory", sort=sort, order=direction, **filters)
                st.download_button(
                    f"Download {found.total:,} products", pd.DataFrame(found.data).to_csv(index=False),
                    "stock_status.csv", "text/csv", icon=":material/download:", on_click="ignore")
    else:
        ui.empty("No product matches the search and filters.")

ui.notes(summary)
