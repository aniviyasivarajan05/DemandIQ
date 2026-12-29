"""Try other assumptions, and see the saved scenarios."""

import pandas as pd
import streamlit as st

from demandiq.dashboard import ui
from demandiq.dashboard.client import ApiRejected, ApiUnavailable, get, simulate

# The limits of the API. A test compares them with its documentation.
LIMITS = {"product_limit": (1, 50), "lead_time_days": (1, 21), "service_level": (0.5, 0.99),
          "demand_change": (-0.5, 1.0), "holding_rate": (0.01, 1.0), "order_budget": (0, 1_000_000)}
POLICIES = {"proposed": "Proposed policy", "fixed cover": "Simple policy"}
COSTS = {"holding_cost": ("Holding stock", ui.TEAL), "ordering_cost": ("Ordering", "#4FA79D"),
         "lost_margin": ("Lost margin", ui.LIGHT)}

ui.header("Simulator", "Compare the proposed order policy with a simple one when costs or demand change.")
summary = get("/inventory/summary")
ui.simulated_warning(summary)
replies = [summary]
saved = {row["name"]: row["amount"] for row in summary.data["assumptions"]}


def costs(cases: list[tuple[str, dict]]):
    """Stacked bars with the parts of the total cost of each case."""
    figure = ui.go.Figure()
    names = [name for name, _ in cases]
    for field, (label, color) in COSTS.items():
        figure.add_bar(y=names, x=[row[field] for _, row in cases], name=label, orientation="h", marker_color=color,
                       marker_line={"color": ui.CARD, "width": 1.5}, width=0.6,
                       hovertemplate="%{x:,.0f}")
    totals = [row["total_cost"] for _, row in cases]
    figure.add_scatter(y=names, x=totals, mode="text", text=[f"  {ui.number(value)}" for value in totals],
                       textposition="middle right", showlegend=False, hoverinfo="skip", cliponaxis=False)
    ui.style(figure, 110 + 34 * len(cases))
    figure.update_layout(legend_traceorder="normal")
    figure.update_layout(barmode="stack", hovermode="y unified", barcornerradius=0)
    figure.update_xaxes(showticklabels=False, range=[0, max(totals, default=1) * 1.18])
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=ui.INK, ticksuffix="  ")
    return figure


own, scenarios_tab = st.tabs(["Your assumptions", "Saved scenarios"], key="simulator_tabs")
with own:
    with st.form("simulator", border=False), ui.card(
            "Assumptions", summary.kind("assumptions.amount"), key="assumptions",
            help="The sliders start at the saved assumptions. Nothing you try here is stored."):
        left, middle, right = st.columns(3, gap="large")
        departments = sorted({row["group"] for row in get("/forecasts/totals", group_by="department").data})
        department = left.selectbox("Products from", departments, index=None, placeholder="All departments")
        products = left.slider("Number of products", *LIMITS["product_limit"], 20,
                               help="Those with the most revenue")
        lead_time = middle.slider("Lead time", *LIMITS["lead_time_days"], int(saved["lead_time_days"]),
                                  format="%d days", help="Days from order to delivery")
        low, high = LIMITS["service_level"]
        service = middle.slider("Service level", int(low * 100), int(high * 100), round(saved["service_level"] * 100),
                                format="%d%%", help="Wanted chance of no stockout until the next delivery")
        low, high = LIMITS["demand_change"]
        demand = right.slider("Demand change", int(low * 100), int(high * 100), 0, step=5, format="%+d%%",
                              help="A change that neither policy expects")
        low, high = LIMITS["holding_rate"]
        holding = right.slider("Holding rate", int(low * 100), int(high * 100), round(saved["holding_rate"] * 100),
                               format="%d%%", help="Cost of keeping stock for a year, as a share of its unit cost")
        budget = left.number_input(
            "Order budget", *map(float, LIMITS["order_budget"]), value=None, step=100.0, placeholder="No limit",
            help="Money for all orders of these products at each review. Leave it empty for no limit.")
        pressed = st.form_submit_button("Run simulation", type="primary", icon=":material/play_arrow:")
    if pressed:
        # Only changed values are sent. The API uses its saved assumptions for the others.
        inputs = {"product_limit": products, "demand_change": demand / 100}
        given = {"department": department, "order_budget": budget}
        given["lead_time_days"] = lead_time if lead_time != int(saved["lead_time_days"]) else None
        given["service_level"] = service / 100 if service != round(saved["service_level"] * 100) else None
        given["holding_rate"] = holding / 100 if holding != round(saved["holding_rate"] * 100) else None
        st.session_state["simulation"] = inputs | {name: value for name, value in given.items() if value is not None}
    # A simulation that failed runs again only when the reader asks for it.
    if st.session_state.get("retry") and "failed_simulation" in st.session_state:
        st.session_state["simulation"] = st.session_state["failed_simulation"]
    st.session_state.pop("failed_simulation", None)
    if "simulation" not in st.session_state:
        ui.empty("Choose assumptions and run the simulation to see results here.")
    else:
        try:
            result = simulate(st.session_state["simulation"])
        except ApiRejected as exc:
            st.error(ui.plain(exc), icon=":material/error:")
            st.stop()
        except ApiUnavailable:
            st.session_state["failed_simulation"] = st.session_state.pop("simulation")
            raise
        cases = {name: {row["policy"]: row for row in result.data[name]["results"]} for name in ("base", "changed")}
        inputs = result.data["changed"]["inputs"]
        limit = "no budget limit" if inputs["order_budget"] is None else f"budget {ui.number(inputs['order_budget'])}"
        st.markdown(f"#### Results {ui.tags(result.kind('changed.inputs.lead_time_days'), result.kind('runs'))}",
                    help=f"Mean of {result.data['runs']} runs of {result.data['days']} days, for the proposed policy")
        st.caption(
            f"{len(result.data['product_ids'])} products, lead time {inputs['lead_time_days']} days, service level {ui.percent(inputs['service_level'])}, "
            f"demand {ui.percent(inputs['demand_change'], sign=True)}, holding rate "
            f"{ui.percent(inputs['holding_rate'])}, {limit}")
        before, after = cases["base"]["proposed"], cases["changed"]["proposed"]
        cards = [
            ("Demand filled", "fill_rate", lambda value: ui.percent(value, 1), "Share of demand that stock could meet"),
            ("Days out of stock", "stockout_days", lambda value: ui.percent(value, 1), "Share of product days"),
            ("Average stock", "average_stock", ui.number, "Units"),
            ("Total cost", "total_cost", ui.number, "Holding, ordering and lost margin")]
        for column, (label, field, show, help_text) in zip(st.columns(4), cards):
            with column:
                ui.metric(label, show(after[field]), result.kind(f"changed.results.{field}"),
                          f"{show(before[field])} with saved assumptions", help=help_text)
        with ui.card("Total cost", result.kind("changed.results.total_cost"),
                     text="By part, in the currency of the prices", key="cost_chart"):
            ui.plot(costs([(f"{POLICIES.get(policy, policy)}, {name}", row)
                           for policy in cases["base"]
                           for name, row in (("saved", cases["base"][policy]), ("yours", cases["changed"][policy]))]),
                    "Total cost of both policies with the saved and with your assumptions")
        with ui.card("All results", key="simulation_table") as box:
            rows = [{"case": name, **row, "policy": POLICIES.get(row["policy"], row["policy"])}
                    for name, key in (("Saved", "base"), ("Yours", "changed"))
                    for row in result.data[key]["results"]]
            types = {name.removeprefix("changed.results."): kind for name, kind in result.types.items()}
            ui.table(box, rows, {
                "case": ("Assumptions", "text"), "policy": ("Policy", "text"), "fill_rate": ("Demand filled", "%"),
                "stockout_days": ("Days out of stock", "%", "Share of product days"),
                "average_stock": ("Average stock", "0", "Units"), "orders": ("Orders", "0"),
                "holding_cost": ("Holding cost", "0"), "ordering_cost": ("Ordering cost", "0"),
                "lost_margin": ("Lost margin", "0"), "total_cost": ("Total cost", "0")},
                ui.Reply(rows, {**types, "case": result.kind("changed.inputs.lead_time_days")}))
            st.download_button("Download results as CSV", pd.DataFrame(rows).to_csv(index=False), "simulation.csv",
                               "text/csv", icon=":material/download:", on_click="ignore")
        replies.append(result)

with scenarios_tab:
    scenarios = get("/scenarios")
    if not scenarios.data:
        ui.empty("There are no saved scenarios.")
    else:
        with ui.card("Total cost by scenario", key="saved_scenarios",
                     help="All products of the store. Both policies meet the same demand.") as box:
            names = list(dict.fromkeys(row["scenario"] for row in scenarios.data))
            chosen = st.selectbox("Scenario", names, width=360)
            rows = [row for row in scenarios.data if row["scenario"] in (names[0], chosen)]
            st.caption("In the currency of the prices"
                       + (f". {ui.words(ui.plain(rows[-1]['note']))}." if rows[-1]["note"] else ""))
            ui.plot(costs([(f"{POLICIES.get(row['policy'], row['policy'])}, {row['scenario'].lower()}", row)
                           for row in sorted(rows, key=lambda row: row["policy"], reverse=True)]),
                    "Total cost of both policies in the chosen scenario")
            ui.table(box, [{**row, "policy": POLICIES.get(row["policy"], row["policy"])} for row in scenarios.data], {
                "scenario": ("Scenario", "text"), "policy": ("Policy", "text"), "fill_rate": ("Demand filled", "%"),
                "stockout_days": ("Days out of stock", "%", "Share of product days"),
                "average_stock": ("Average stock", "0", "Units"), "orders": ("Orders", "0"),
                "total_cost": ("Total cost", "0"), "note": ("Note", "large")}, scenarios)
        replies.append(scenarios)

ui.notes(*replies)
