"""How sales moved with prices, and a what-if for the products whose data allows one."""

import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import ApiRejected, get, get_all

ui.header("Pricing", "How unit sales moved when prices changed. These are associations, not proven effects.")

departments, reliable = get("/prices/departments"), get_all("/prices/products", status="reliable")
everything = get("/prices/products", page_size=1)
notes = [departments, reliable]

left, right = st.columns([1, 1])
with left, ui.card("What if the price changed?", height="stretch",
                   help="Only for products whose past prices say enough for an estimate") as box:
    if reliable.data:
        st.caption(f"Possible for {reliable.total:,} of {everything.total:,} products")
        rows = {row["product_id"]: row for row in reliable.data}
        chosen = st.selectbox("Product", list(rows), key="price_product")
        row = rows[chosen]
        current = row["current_price"]
        # The same range as in the API: prices seen before, and changes no larger than those seen.
        low = max(row["lowest_price"], current * (1 + row["largest_cut"]))
        high = min(row["highest_price"], current * (1 + row["largest_rise"]))
        low, high = round(low, 2), max(round(high, 2), round(low, 2))
        price = st.number_input(
            # Start at the end of the range that is further from the price now.
            "New price", low, high, low if current - low >= high - current else high, step=0.01,
            key=f"price_{chosen}",
            help=f"From {low:.2f} to {high:.2f}, because the data covers no other prices. Press Enter to apply.")
        try:
            effect = get("/prices/what-if", product_id=chosen, price=price)
        except ApiRejected as exc:
            st.error(ui.plain(exc), icon=":material/error:")
        else:
            notes.append(effect)
            facts = effect.data
            box.add(effect.kind("current_price", "recent_weekly_units"))
            st.caption(f"Price now "
                        f"{ui.number(facts['current_price'], 2)}, about {ui.number(facts['recent_weekly_units'])} "
                        "units a week")
            for column, name, label in zip(st.columns(2), ("units", "revenue"), ("Unit sales", "Revenue")):
                kind = effect.kind(*(f"{name}_change{end}" for end in ("", "_low", "_high")))
                box.add(kind)
                with column:
                    ui.figure(label, ui.percent(facts[f"{name}_change"], 1, sign=True), kind,
                              f"{ui.percent(facts[f'{name}_change_low'], 1, sign=True)} to "
                              f"{ui.percent(facts[f'{name}_change_high'], 1, sign=True)}",
                              help="Difference seen in past sales with such a price, and its 95% range")
    else:
        ui.empty("No product has enough price changes for an estimate.")
with right, ui.card("Price sensitivity by department", departments.kind("elasticity", "low", "high"),
                    text="Change in unit sales for a 1% higher price", help="The bar is the 95% range.",
                    height="stretch"):
    rows = sorted((row for row in departments.data if row["elasticity"] is not None),
                  key=lambda row: row["elasticity"])
    if rows:
        ui.plot(ui.ranges([row["department"] for row in rows], [row["elasticity"] for row in rows],
                          [row["low"] for row in rows], [row["high"] for row in rows],
                          [f"{row['elasticity']:.1f}%" for row in rows],
                          [f"{row['elasticity']:.1f}%, range {row['low']:.1f}% to {row['high']:.1f}%" for row in rows]), "Price elasticity by department")
        unstable = [row["department"] for row in rows if not row["is_stable"]]
        if unstable:
            st.caption(f"Less certain: {', '.join(unstable)}", help="Different in the two halves of the data")
    else:
        ui.empty("No department has enough price changes for an estimate.")

with ui.card("Products") as box:
    first, second = st.columns([2, 1])
    search = first.text_input("Search", max_chars=60, placeholder="Part of a product ID", key="price_search")
    options = ["reliable", "not enough data", "not precise", "not stable", "wrong sign", "extreme", "not checked"]
    status = second.selectbox("Estimate", options, index=None, placeholder="All", format_func=ui.words,
                              key="price_status", help="Only a reliable estimate allows a what-if.")
    rows, buttons = ui.paged("/prices/products", "prices", search=ui.clean(search), status=status)
    if rows.data:
        ui.table(box, [{**row, "status": ui.words(row["status"])} for row in rows.data], {
            "product_id": ("Product", "text"), "status": ("Estimate", "text"), "current_price": ("Price", "2"),
            "lowest_price": ("Lowest", "2", "Lowest price seen"), "highest_price": ("Highest", "2", "Highest price seen"),
            "price_changes": ("Price changes", "0"),
            "elasticity": ("Elasticity", "2", "Change in unit sales in % when the price is 1% higher")}, rows)
        buttons()
    else:
        ui.empty("No product matches the search and filter.")

ui.notes(*notes)
