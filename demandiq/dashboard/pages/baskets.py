"""Products that were bought together."""

import streamlit as st

from demandiq.dashboard import ui

SORTS = {"Strongest link": "lift", "Most orders together": "orders_both"}
AISLES = {"Different aisles": False, "Same aisle": True}

ui.header("Baskets", "Products that were bought together more often than by chance.", "instacart")
with ui.card(None, key="filters_pairs"):
    first, second, third, fourth = st.columns([2, 1.2, 1.2, 1.2])
    search = first.text_input("Search", max_chars=60, placeholder="Part of a product name", key="pairs_search")
    aisle = second.selectbox("Aisles", list(AISLES), index=None, placeholder="All", key="pairs_aisle")
    lift = third.number_input("Lowest lift", 0.0, 1_000_000.0, 0.0, step=1.0, format="%.0f", key="pairs_lift",
                              help="Lift 3 means that the products share an order 3 times as often as by chance.")
    sort = fourth.selectbox("Sort by", list(SORTS), index=1, key="pairs_sort")
    confirmed = st.toggle("Only pairs confirmed in separate orders", value=True, key="pairs_confirmed",
                          help="The link was found again in orders that were not used to find it.")

rows, buttons = ui.paged(
    "/baskets", "pairs", search=ui.clean(search), same_aisle=AISLES.get(aisle), min_lift=lift or None,
    confirmed_only=confirmed or None, sort=SORTS[sort])
if not rows.data:
    ui.empty("No pair matches the search and filters.")
    ui.notes(rows)
    st.stop()

with ui.card("One pair", rows.kind("name_a", "name_b", "confidence_a_to_b", "confidence_b_to_a", "lift")):
    index = st.selectbox("Pair", range(len(rows.data)), label_visibility="collapsed",
                         format_func=lambda number: f"{rows.data[number]['name_a']} + {rows.data[number]['name_b']}",
                         key=f"pair_{rows.data[0]['product_a']}_{rows.data[0]['product_b']}_{len(rows.data)}")
    pair = rows.data[index]
    a, b = ui.plain(pair["name_a"]), ui.plain(pair["name_b"])
    st.markdown(
        f"**{ui.percent(pair['confidence_a_to_b'])}** of orders with *{a}* also had *{b}*.  \n"
        f"**{ui.percent(pair['confidence_b_to_a'])}** of orders with *{b}* also had *{a}*.  \n"
        f"They were in the same order **{ui.number(pair['lift'], 1)} times** as often as by chance, in "
        f"{ui.number(pair['orders_both'])} orders.")

with ui.card("Pairs", text=f"{rows.total:,} pairs match") as box:
    ui.table(box, [{**row, "check_result": ui.words(row["check_result"]),
               "same_aisle": None if row["same_aisle"] is None else "Yes" if row["same_aisle"] else "No"}
              for row in rows.data], {
        "name_a": ("Product", "text"), "name_b": ("Bought with", "text"),
        "orders_both": ("Orders with both", "0"), "lift": ("Lift", "1", "How many times as often as by chance"),
        "support": ("Share of orders", "3%", "Share of all orders that have both products"),
        "same_aisle": ("Same aisle", "text"),
        "check_result": ("Check", "text", "Whether the link was found again in separate orders")}, rows)
    buttons()

ui.notes(rows)
