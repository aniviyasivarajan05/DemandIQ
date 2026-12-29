"""Where the figures come from, and what they cannot say."""

import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import get

ui.header("Datasets", "The sources of all figures, their limits and the assumptions added to them.")
datasets, overview, summary = get("/datasets"), get("/overview"), get("/inventory/summary")

for start in range(0, len(datasets.data), 3):
    for column, row in zip(st.columns(3), datasets.data[start:start + 3]):
        fields = [name for name in ("source_rows", "stores", "products", "first_date", "last_date")
                  if row[name] is not None]
        with column, ui.card(ui.plain(row["title"]), datasets.kind(*fields), key=f"dataset_{row['name']}",
                             height="stretch"):
            period = (f"{ui.day(row['first_date'])} to {ui.day(row['last_date'])}" if row["last_date"]
                      else "The data has no dates")
            size = [f"{ui.number(row['source_rows'])} rows"]
            size += [f"{ui.number(row[name])} {name if row[name] != 1 else name[:-1]}"
                     for name in ("stores", "products") if row[name] is not None]
            uses = ", ".join(name.replace("_", " ").replace("rfm", "RFM") for name in row["analyses"])
            store = f", store {ui.plain(row['store_id'])}" if row["store_id"] else ""
            st.markdown("  \n".join([
                f"**Size:** {', '.join(size)}", f"**Period:** {period}",
                f"**One row:** {ui.plain(row['row_meaning'])}{store}", f"**Used for:** {uses}",
                "**Quality checks:** " + ("passed" if row["passed_checks"] else ":red[some failed]")]))

with ui.card("What the tags mean"):
    meanings = {
        "real": "Recorded in a dataset, or calculated from recorded values only",
        "forecast": "Made by a forecasting model, or a measure of its error",
        "assumed": "A cost, time, rule or target that no dataset records, or a result that needs one",
        "simulated": "Made up, or calculated from made-up stock or demand"}
    st.markdown("| Tag | Meaning |\n| --- | --- |\n" + "\n".join(
        f"| {ui.tags(kind)} | {text} |" for kind, text in meanings.items()))

with ui.card("Assumptions", summary.kind("assumptions.amount"),
             text="Used for stock, orders and simulations. Choices, not data."):
    st.dataframe([{"Assumption": row["label"], "Value": "none" if row["amount"] is None else f"{row['amount']:g}",
                   "Meaning": ui.words(row["meaning"])} for row in summary.data["assumptions"]], hide_index=True, height="content")

ui.notes(datasets, overview, get("/sales", interval="month"), get("/forecasts", page_size=1), get("/prices/departments"),
         get("/promotions"), get("/customers"), get("/baskets", page_size=1))
