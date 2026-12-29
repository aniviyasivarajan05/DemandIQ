"""The dashboard, with the real API on the test database behind it."""

import io
import re
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import httpx2
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from demandiq.config import PROJECT_ROOT, load_settings
from demandiq.dashboard import client as api
from demandiq.dashboard import ui
from demandiq.dashboard.app import PAGES
from demandiq.errors import ConfigurationError
from tests.test_api import client, engine, everything, get, loaded, saved, settings  # noqa: F401  (fixtures)
from tests.test_holdout import finished, prepared  # noqa: F401  (fixtures)
from tests.test_inventory import ready  # noqa: F401  (fixture)

NAMES = [name for pages in PAGES.values() for name, _, _ in pages]
TITLES = {name: title for pages in PAGES.values() for name, title, _ in pages}


@pytest.fixture(autouse=True)
def fresh():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """A clock for the client that moves only when it waits, so that no test does."""
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = clock.perf_counter = lambda: clock.now

    def sleep(seconds):
        clock.now += seconds

    clock.sleep = sleep
    monkeypatch.setattr(api, "time", clock)
    return clock


@pytest.fixture
def connected(client, monkeypatch):  # noqa: F811
    """Send the requests of the dashboard to the API, and record them."""
    sent = []

    class Recorder:
        def request(self, method, path, **options):
            options.pop("timeout", None)  # The test client has none.
            sent.append((method, path.removeprefix("/api/v1"), options))
            return client.request(method, path, **options)

    monkeypatch.setattr(api, "connect", lambda address: Recorder())
    return sent


def answer_with(monkeypatch, handler) -> None:
    """Replace the API by a function from a request to a response."""
    http = httpx2.Client(base_url="http://api.test", transport=httpx2.MockTransport(handler))
    monkeypatch.setattr(api, "connect", lambda address: http)


def pass_on(monkeypatch, client, change) -> None:  # noqa: F811
    """Send the requests to the API, and change its answers."""
    def handler(request):
        reply = client.request(request.method, request.url.raw_path.decode()).json()
        change(request.url.path.removeprefix("/api/v1"), reply)
        return httpx2.Response(200, json=reply)

    answer_with(monkeypatch, handler)


def show(name: str) -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=60).run()
    return app if name == "overview" else app.switch_page(f"demandiq/dashboard/pages/{name}.py").run()


def text(app: AppTest) -> str:
    found = [item.value for kind in ("title", "markdown", "caption", "info", "warning", "error")
             for item in app.get(kind)]
    found += [item.proto.body for item in app.get("html")]
    return "\n".join(str(item) for item in found).replace("\\", "")


def metrics(app: AppTest) -> dict:
    return {item.label.split("] ")[-1]: item.value for item in app.metric}


def healthy(app: AppTest) -> AppTest:
    assert not app.exception and not app.error, text(app)
    return app


def tables(app: AppTest) -> list[pd.DataFrame]:
    return [item.value for item in app.dataframe]


@pytest.fixture
def downloads(monkeypatch):
    """The files behind the download buttons, by name."""
    files, original = {}, st.download_button

    def record(label, data, file_name=None, *args, **options):
        files[file_name] = pd.read_csv(io.StringIO(data))
        return original(label, data, file_name, *args, **options)

    monkeypatch.setattr(st, "download_button", record)
    return files


# Every page


@pytest.mark.parametrize("name", NAMES)
def test_page_shows_values_with_their_kinds_and_notes(connected, name):
    app = healthy(show(name))
    shown = text(app)
    assert app.title[0].value == TITLES[name]
    assert "Historical data, not live." in shown
    assert any(f":gray-badge[{kind.capitalize()}]" in shown for kind in api.KINDS)
    assert "Notes on these figures" in shown
    assert "nan" not in shown.lower().split() and "None" not in shown


@pytest.mark.parametrize("name", ["stock", "recommendations", "simulator"])
def test_made_up_stock_is_announced(connected, name):
    assert any("SIMULATED STOCK, not real" in item.value for item in show(name).markdown)


def test_period_of_the_data_comes_from_the_api(connected, client):  # noqa: F811
    row = next(row for row in get(client, "/datasets")["data"] if row["store_id"])
    shown = next(item for item in show("overview").markdown if "Historical data" in item.value)
    assert f"{pd.Timestamp(row['last_date']):%B %Y}" in shown.value and ui.day(row["first_date"]) in shown.help


@pytest.mark.parametrize("name", NAMES)
def test_tags_stand_beside_titles_and_text_is_short(connected, name):
    app = show(name)
    for item in [*app.markdown, *app.caption]:
        if "-badge[" in item.value and not item.value.startswith("| Tag |"):
            title, *rest = item.value.split(" :gray-badge[")
            assert all(part.rstrip("] ") in {kind.capitalize() for kind in api.KINDS} for part in rest), item.value
            assert len(title) < 60 and "." not in title, item.value
    for item in app.caption:
        assert item.value.count("\n") < 2, item.value


@pytest.mark.parametrize("name", NAMES)
def test_errors_are_never_called_accuracy(connected, name):
    app = show(name)
    shown = "\n".join([text(app), *metrics(app), *(item.help or "" for item in app.markdown)])
    assert "accura" not in shown.lower().replace("m5 forecasting - accuracy", "")
    if name in ("overview", "models"):
        assert "lower is better" in shown


def test_pages_start_below_the_toolbar():
    """The toolbar of Streamlit is 3.75rem high. Hosting adds buttons to it, which must not cover the page."""
    tops = [float(top) for top in re.findall(r"\.stMainBlockContainer {[^}]*padding: ([\d.]+)rem", ui.CSS)]
    assert len(tops) == 2 and min(tops) > 3.75
    assert re.findall(r"\.stAppHeader {([^}]*)}", ui.CSS) == [f" background: {ui.PAGE}; "]


def test_figure_has_at_most_two_lines():
    with pytest.raises(ValueError, match="two lines"):
        ui.figure("Label", "1", "real", "one", "two", "three")


# Displayed values against the API


def test_overview(connected, client):  # noqa: F811
    app, facts = healthy(show("overview")), get(client, "/overview")["data"]
    assert f"<b>{facts['forecast_units']:,.0f}</b>" in text(app)
    errors = {row["model"]: row["rmsse"] for row in get(client, "/models/final-test")["data"]["results"]
              if row["grouping"] == "overall"}
    less = 1 - errors[facts["forecast_model"]] / errors["seasonal_naive"]
    assert metrics(app) == {"Forecast improvement": f"{less:.0%} less error",
                            "Out of stock": f"{facts['out_of_stock']:,}", "Overstock": f"{facts['overstock']:,}"}
    assert f"than repeating last week  \nRMSSE {facts['test_rmsse']:.2f}, lower is better" in text(app)
    assert f"**{facts['at_or_below_reorder_point']:,}** more at or below reorder point" in text(app)
    orders = everything(client, "/recommendations", decision="order", sort="avoided_lost_sales", order="desc")
    table = tables(app)[0]
    assert table["Product"].tolist() == [row["product_id"] for row in orders][:8]
    assert table["Order units"].tolist() == [round(row["order_units"]) for row in orders][:8]


@pytest.mark.parametrize("error, wanted", [(1.5, "50% more error"), (0.5, "50% less error"), (None, "–")])
def test_forecast_improvement_is_calculated(client, monkeypatch, error, wanted):  # noqa: F811
    def change(path, reply):
        if path == "/overview":
            reply["data"]["test_rmsse"] = error or 1
        if path == "/models/final-test":
            for row in reply["data"]["results"]:
                row["rmsse"] = 1
                if error is None and row["model"] == "seasonal_naive":
                    row["model"] = "other"

    pass_on(monkeypatch, client, change)
    assert metrics(healthy(show("overview")))["Forecast improvement"] == wanted


def test_forecasts(connected, client):  # noqa: F811
    app = healthy(show("forecasts"))
    rows = everything(client, "/forecasts", days=28, sort="forecast", order="desc")
    table = tables(app)[0]
    assert table["Product"].tolist() == [row["product_id"] for row in rows]
    assert table["High"].tolist() == [round(row["q95"], 1) for row in rows]
    app.selectbox[-1].select("P03").run()
    totals = {row["days"]: row for row in get(client, "/forecasts/P03")["data"]["totals"]}
    assert metrics(healthy(app)) == {
        f"Total of {days} days": f"{totals[days]['forecast']:,.0f} units" for days in (7, 14, 28)}
    app.get_by_key("history").set_value(4).run()
    assert connected[-1][1:] == ("/products/P03/sales", {"params": (("days", 28),)})


def test_forecast_search_filters_and_sorting(connected):
    app = show("forecasts")
    app.text_input(key="forecasts_search").set_value(" p0 ").run()
    assert len(tables(healthy(app))[0]) == 6
    app.selectbox(key="forecasts_department").select("D1").run()
    app.selectbox(key="forecasts_sort").select("Product ID").run()
    table = tables(healthy(app))[0]
    assert set(table["Department"]) == {"D1"} and table["Product"].is_monotonic_increasing
    for odd in ("' OR 1=1 --", "%", "\x00\n<b>", "[x](y)"):
        app.text_input(key="forecasts_search").set_value(odd).run()
        assert not app.error and not app.exception
    app.text_input(key="forecasts_search").set_value("NOPE").run()
    assert "No product matches" in text(healthy(app))
    app.text_input(key="forecasts_search").set_value("").run()
    assert len(tables(healthy(app))[0]) == 3


def test_pages_of_a_list(connected, client):  # noqa: F811
    app = show("baskets")
    app.toggle(key="pairs_confirmed").set_value(False).run()
    wanted = everything(client, "/baskets", sort="orders_both")
    seen = tables(app)[0]["Product"].tolist()
    assert app.get("pagination")[0].num_pages == 2 and "1 to 15 of 25" in text(app)
    app.get("pagination")[0].set_value(2).run()
    assert "16 to 25 of 25" in text(healthy(app))
    assert seen + tables(app)[0]["Product"].tolist() == [row["name_a"] for row in wanted]
    # A new search starts on the first page.
    app.text_input(key="pairs_search").set_value("Milk 1").run()
    assert len(tables(healthy(app))[0]) == len(everything(client, "/baskets", search="Milk 1"))


@pytest.mark.parametrize("measure, field, scale", [("RMSSE", "rmsse", 1), ("WAPE", "wape", 100)])
def test_models(connected, client, measure, field, scale):  # noqa: F811
    app = show("models")
    app.get_by_key("measure").set_value(measure).run()
    rows = [row for row in get(client, "/models/final-test")["data"]["results"] if row["grouping"] == "overall"]
    rows.sort(key=lambda row: row[field])
    table = tables(healthy(app))[-1]
    assert table["Model"].tolist() == [ui.model_name(row["model"]) for row in rows]
    assert table[measure].tolist() == pytest.approx([row[field] * scale for row in rows])
    for group in ("Sales volume", "Forecast week"):
        healthy(app.get_by_key("group").set_value(group).run())


def test_stock(connected, client, downloads):  # noqa: F811
    app = healthy(show("stock"))
    counts = {row["status"]: row["products"] for row in get(client, "/inventory/summary")["data"]["statuses"]}
    shown = metrics(app)
    assert shown["Out of stock"] == str(counts.get("out of stock", 0))
    assert shown["Time to order"] == str(counts.get("at or below reorder point", 0))
    assert sum(int(shown[name]) for name in ("Out of stock", "Time to order", "Within range", "Overstock")) == 6
    app.get_by_key("abc_value").set_value("Revenue").run()
    status = max(counts, key=counts.get)
    app.selectbox(key="stock_status").select(status).run()
    app.selectbox(key="stock_sort").select("Product ID").run()
    app.toggle(key="stock_csv").set_value(True).run()
    wanted = client.get("/api/v1/inventory", params={"status": status}).json()["data"]
    assert tables(healthy(app))[-1]["Product"].tolist() == [row["product_id"] for row in wanted]
    assert tables(app)[-1]["Stockout risk"].tolist() == pytest.approx(
        [row["stockout_risk_protection"] * 100 for row in wanted])
    assert downloads["stock_status.csv"]["product_id"].tolist() == [row["product_id"] for row in wanted]
    assert set(downloads["stock_status.csv"]["stock_source"]) == {"simulated"}


def test_recommendations(connected, client, downloads):  # noqa: F811
    app = healthy(show("recommendations"))
    orders = everything(client, "/recommendations", decision="order", sort="avoided_lost_sales", order="desc")
    assert metrics(app) == {
        "Products to order": str(len(orders)), "Units to order": f"{sum(row['order_units'] for row in orders):,.0f}",
        "Order cost": f"{sum(row['order_cost'] for row in orders):,.0f}",
        "Avoided lost sales": f"{sum(row['avoided_lost_sales'] for row in orders):,.0f}"}
    assert orders[0]["reason"] in text(app)
    pd.testing.assert_frame_equal(downloads["recommendations.csv"], pd.read_csv(
        io.StringIO(pd.DataFrame(orders).to_csv(index=False))))
    app.get_by_key("decision").set_value("All").run()
    app.selectbox(key="orders_sort").select("Product ID").run()
    assert tables(healthy(app))[0]["Reason"].tolist() == [
        row["reason"] for row in everything(client, "/recommendations")]
    app.toggle(key="conflicts").set_value(True).run()
    found = everything(client, "/recommendations", conflicts_only=True)
    assert len(tables(app)[0]) == len(found) if found else "No recommendation matches" in text(app)


def test_simulator(connected, client, downloads):  # noqa: F811
    app = healthy(show("simulator"))
    assert "Choose assumptions" in text(app) and not app.metric
    app.selectbox[0].select("D1")
    for label, value in (("Number of products", 2), ("Lead time", 14), ("Service level", 98), ("Demand change", 20),
                         ("Holding rate", 40)):
        next(item for item in app.slider if item.label == label).set_value(value)
    app.number_input[0].set_value(500.0)
    next(item for item in app.button if item.label == "Run simulation").click().run()
    body = {"department": "D1", "product_limit": 2, "lead_time_days": 14, "service_level": 0.98,
            "demand_change": 0.2, "holding_rate": 0.4, "order_budget": 500.0}
    assert next(options["json"] for method, _, options in connected if method == "POST") == body
    result = client.post("/api/v1/simulation/run", json=body).json()["data"]
    proposed = next(row for row in result["changed"]["results"] if row["policy"] == "proposed")
    assert metrics(healthy(app)) == {
        "Demand filled": f"{proposed['fill_rate']:.1%}", "Days out of stock": f"{proposed['stockout_days']:.1%}",
        "Average stock": f"{proposed['average_stock']:,.0f}", "Total cost": f"{proposed['total_cost']:,.0f}"}
    assert "lead time 14 days, service level 98%, demand +20%, holding rate 40%, budget 500" in text(app)
    wanted = [row["total_cost"] for case in ("base", "changed") for row in result[case]["results"]]
    assert downloads["simulation.csv"]["total_cost"].tolist() == pytest.approx(wanted)


def test_too_many_simulations_are_explained(client, monkeypatch):  # noqa: F811
    message = "Too many simulations were requested. Try again in 9 seconds"

    def handler(request):
        if request.method == "POST":
            return httpx2.Response(429, json=error_body("too_many_requests", message))
        return httpx2.Response(200, json=client.get(request.url.raw_path.decode()).json())

    answer_with(monkeypatch, handler)
    app = show("simulator")
    next(item for item in app.button if item.label == "Run simulation").click().run()
    assert message in text(app) and not app.exception and "Choose assumptions" not in text(app)


def test_simulator_limits_are_those_of_the_api(connected, client):  # noqa: F811
    fields = client.get("/openapi.json").json()["components"]["schemas"]["SimulationRequest"]["properties"]
    limits = {}
    for name, field in fields.items():
        choices = [field, *field.get("anyOf", [])]
        found = next((item for item in choices if "minimum" in item and "maximum" in item), None)
        if found and name not in ("runs", "days"):
            limits[name] = (found["minimum"], found["maximum"])
    source = (PROJECT_ROOT / "demandiq/dashboard/pages/simulator.py").read_text(encoding="utf-8")
    space = {}
    exec(source[source.index("LIMITS = "):source.index("POLICIES = ")], space)
    assert space["LIMITS"] == limits


def test_saved_scenarios(connected, client):  # noqa: F811
    app, rows = show("simulator"), get(client, "/scenarios")["data"]
    app.selectbox[1].select("Demand +20%").run()
    assert tables(healthy(app))[-1]["Total cost"].tolist() == [round(row["total_cost"]) for row in rows]


def test_price_what_if_is_offered_only_where_the_data_allows(connected, client):  # noqa: F811
    app = healthy(show("pricing"))
    assert app.selectbox(key="price_product").options == ["P01"]
    price = app.number_input[0]
    assert (price.min, price.max) == (2.4, 3.75)
    price.set_value(3.3).run()
    effect = get(client, "/prices/what-if", product_id="P01", price=3.3)["data"]
    assert metrics(healthy(app)) == {"Unit sales": f"{effect['units_change']:+.1%}",
                                     "Revenue": f"{effect['revenue_change']:+.1%}"}
    app.selectbox(key="price_status").select("reliable").run()
    assert tables(app)[0]["Product"].tolist() == ["P01"]


def test_promotions(connected, client):  # noqa: F811
    app = healthy(show("promotions"))
    assert "August 2017" not in text(app) and "Books" in text(app)
    assert tables(app)[0]["Difference"].dropna().tolist() == pytest.approx([9.0])
    app.get_by_key("promotions").set_value("Rossmann, revenue").run()
    rows = [row for row in get(client, "/promotions", dataset="rossmann")["data"] if row["grouping"] == "All"]
    assert tables(healthy(app))[0]["Mean with"].tolist() == [round(row["mean_with"]) for row in rows]
    app.get_by_key("grouping").set_value("Weekday").run()
    assert tables(healthy(app))[0]["Group"].tolist() == ["Monday"]


def test_customers(connected, client):  # noqa: F811
    app, data = healthy(show("customers")), get(client, "/customers")["data"]
    assert metrics(app)["Customers"] == str(sum(row["customers"] for row in data["segments"]))
    assert metrics(app)["Net value"] == f"{sum(row['net_value'] for row in data['segments']):,.0f}"


def test_baskets_filters(connected, client):  # noqa: F811
    app = show("baskets")
    app.selectbox(key="pairs_aisle").select("Different aisles").run()
    app.number_input(key="pairs_lift").set_value(3.0).run()
    app.selectbox(key="pairs_sort").select("Strongest link").run()
    wanted = everything(client, "/baskets", same_aisle=False, min_lift=3, confirmed_only=True)
    assert wanted and tables(healthy(app))[0]["Lift"].tolist() == [round(row["lift"], 1) for row in wanted]
    assert f"**{wanted[0]['confidence_a_to_b']:.0%}** of orders" in text(app)


def test_datasets(connected, client):  # noqa: F811
    shown = text(healthy(show("datasets")))
    for row in get(client, "/datasets")["data"]:
        assert row["title"] in shown and f"{row['source_rows']:,} rows" in shown
    assert len(tables(show("datasets"))[0]) == len(get(client, "/inventory/summary")["data"]["assumptions"])


# Failures and empty results


@pytest.mark.parametrize("name", NAMES)
def test_api_that_cannot_be_reached_and_retry(connected, monkeypatch, name):
    working = api.connect

    def refuse(request):
        raise httpx2.ConnectError("secret address")

    answer_with(monkeypatch, refuse)
    app = show(name)
    assert "The API cannot be reached" in app.error[0].value and not app.exception
    assert "DEMANDIQ_API_URL" in text(app) and "secret" not in text(app)
    monkeypatch.setattr(api, "connect", working)
    app.button(key="retry").click().run()
    assert healthy(app).title[0].value == TITLES[name] and len(app.main.children) > 2


def error_body(code, message):
    return {"error": {"code": code, "message": message, "problems": []}}


@pytest.mark.parametrize("response, message", [
    (httpx2.Response(503, json=error_body("unavailable", "No results are loaded yet")), "No results are loaded yet"),
    (httpx2.Response(500, json=error_body("internal_error", "The request failed")), "The request failed"),
    (httpx2.Response(502, text="<html>Bad gateway</html>"), "The API is not working at the moment"),
    (httpx2.Response(200, text="not json"), "does not understand"),
    (httpx2.Response(200, json=["wrong"]), "does not understand"),
    (httpx2.Response(200, json={"data": []}), "does not understand"),
    (httpx2.Response(404, json=error_body("not_found", "There is nothing here")), "There is nothing here")])
def test_bad_answers_are_explained(monkeypatch, response, message):
    answer_with(monkeypatch, lambda request: response)
    app = show("overview")
    assert message in app.error[0].value and not app.exception and app.button(key="retry")


def test_slow_api_is_explained(monkeypatch):
    def slow(request):
        raise httpx2.ReadTimeout("slow")

    answer_with(monkeypatch, slow)
    assert "took too long" in show("overview").error[0].value


# An API that sleeps


WAITING_PAGE = {"text": "<html>Your service is waking up</html>", "headers": {"content-type": "text/html"}}


def refused(request):
    raise httpx2.ConnectError("refused")


def held(request):
    raise httpx2.ReadTimeout("held")


@pytest.fixture
def sleeping(client, clock, monkeypatch):  # noqa: F811
    """An API that gives another answer until it has started. Records the requests and the messages while waiting."""
    state = SimpleNamespace(sent=[], shown=[], ready=0, asleep=refused, answers=None)

    def handler(request):
        path = request.url.path.removeprefix("/api/v1")
        state.sent.append((request.method, path))
        if clock.now < state.ready:
            return state.asleep(request)
        if state.answers and (answer := state.answers(request)):
            return answer
        reply = client.request(request.method, request.url.raw_path.decode(), content=request.content,
                               headers={"content-type": "application/json"})
        return httpx2.Response(reply.status_code, json=reply.json())

    spinner = st.spinner
    monkeypatch.setattr(st, "spinner", lambda text, **options: (state.shown.append(text), spinner(text, **options))[1])
    answer_with(monkeypatch, handler)
    return state


def posts(state) -> int:
    return sum(method == "POST" for method, _ in state.sent)


def press_run(app: AppTest) -> AppTest:
    return next(item for item in app.button if item.label == "Run simulation").click().run()


@pytest.mark.parametrize("asleep", [
    refused, held, lambda request: httpx2.Response(502, text="<html>Bad gateway</html>"),
    lambda request: httpx2.Response(503, **WAITING_PAGE), lambda request: httpx2.Response(504, json={"message": "?"}),
    lambda request: httpx2.Response(200, **WAITING_PAGE)],
    ids=["refused", "held", "502", "503 page", "504 json", "200 page"])
def test_page_loads_by_itself_when_the_api_has_started(sleeping, clock, asleep):
    sleeping.ready, sleeping.asleep = 60, asleep
    app = healthy(show("overview"))
    assert metrics(app) and not [item for item in app.button if item.key == "retry"]
    assert sleeping.shown == ["Starting the service, this can take about a minute"] and 60 <= clock.now < 65
    early = sleeping.sent[:sleeping.sent.index(("GET", "/live"))]
    assert len(early) == 1 and sleeping.sent.count(early[0]) == 2  # Only /live is asked while waiting.


def test_api_that_never_starts_is_explained_after_two_minutes(sleeping, clock):
    sleeping.ready = 1e9
    app = show("overview")
    assert "The API cannot be reached" in app.error[0].value and app.button(key="retry")
    assert 110 <= clock.now <= 120 and len(sleeping.sent) - sleeping.sent.count(("GET", "/live")) == 1
    waited, sleeping.ready = clock.now, 0
    healthy(app.button(key="retry").click().run())
    assert clock.now == waited


def test_page_does_not_wait_when_the_api_is_awake(sleeping, clock):
    healthy(show("overview"))
    assert clock.now == 0 and not sleeping.shown and ("GET", "/live") not in sleeping.sent


def test_api_without_its_database_is_not_starting(sleeping, clock):
    sleeping.answers = lambda request: httpx2.Response(503, json=error_body("unavailable", "The database is away"))
    assert "The database is away" in show("overview").error[0].value
    assert clock.now == 0 and not sleeping.shown


def test_slow_answer_of_an_awake_api_gets_more_time(sleeping, clock):
    limits = []

    def slow(request):
        if request.url.path != "/api/v1/live":
            limits.append(request.extensions["timeout"]["read"])
            if limits[-1] < 10:
                raise httpx2.ReadTimeout("slow")

    sleeping.answers = slow
    healthy(show("datasets"))
    assert limits[:2] == [5, 20] and clock.now == 0


def test_simulation_waits_for_the_api_and_is_sent_once(sleeping, clock):
    app = healthy(show("simulator"))
    sleeping.ready = 60
    healthy(press_run(app))
    assert posts(sleeping) == 1 and sleeping.sent[-1][0] == "POST" and clock.now >= 60


def test_simulation_is_not_sent_to_an_api_that_never_starts(sleeping):
    app = show("simulator")
    sleeping.ready = 1e9
    app = press_run(app)
    assert "The API cannot be reached" in app.error[0].value and posts(sleeping) == 0
    sleeping.ready = 0
    healthy(app.button(key="retry").click().run())
    assert posts(sleeping) == 1 and "Results" in text(app)


@pytest.mark.parametrize("failure", [refused, held, lambda request: httpx2.Response(502, **WAITING_PAGE)],
                         ids=["refused", "held", "502"])
def test_failed_simulation_is_repeated_only_by_a_click(sleeping, clock, failure):
    app = show("simulator")
    sleeping.answers = lambda request: failure(request) if request.method == "POST" else None
    app = press_run(app)
    assert app.error and app.button(key="retry") and posts(sleeping) == 1 and clock.now == 0
    app.button(key="retry").click().run()
    assert app.error and posts(sleeping) == 2  # One for each click.
    healthy(app.switch_page("demandiq/dashboard/pages/datasets.py").run())
    healthy(app.switch_page("demandiq/dashboard/pages/simulator.py").run())
    assert posts(sleeping) == 2


def test_unexpected_errors_have_no_details(connected, monkeypatch, capsys):
    monkeypatch.setattr(ui, "hero", lambda *args: 1 / 0)
    app = show("overview")
    assert "Something went wrong" in app.error[0].value and "division" not in text(app)
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_wrong_address_is_explained(monkeypatch):
    monkeypatch.setenv("DEMANDIQ_API_URL", "somewhere")
    assert "DEMANDIQ_API_URL must look like" in text(show("overview"))


@pytest.mark.parametrize("name", NAMES)
def test_empty_lists(connected, client, monkeypatch, name):  # noqa: F811
    """Every list that may be empty is, and no page fails."""
    lists = ("/recommendations", "/products", "/forecasts", "/inventory", "/prices/", "/promotions", "/baskets",
             "/scenarios", "/customers", "/models/")

    class Emptied:
        def request(self, method, path, **options):
            response = client.request(method, path, **options)
            place, body = path.removeprefix("/api/v1"), response.json()
            if method == "GET" and place.startswith(lists) and place != "/inventory/summary" and (
                    "totals" not in place):
                body["data"] = [] if isinstance(body["data"], list) else {
                    key: [] if isinstance(value, list) else value for key, value in body["data"].items()}
                if body["page"]:
                    body["page"] |= {"total": 0, "pages": 0}
            return httpx2.Response(response.status_code, json=body)

    monkeypatch.setattr(api, "connect", lambda address: Emptied())
    app = healthy(show(name))
    if name not in ("stock", "datasets"):
        assert any(item.proto.icon == ":material/search_off:" for item in app.info)


def test_refused_simulation_keeps_the_form(connected, monkeypatch):
    app = show("simulator")

    def refuse(body):
        raise api.ApiRejected("The input is not valid. lead_time_days: too long")

    monkeypatch.setattr(api, "simulate", refuse)
    next(item for item in app.button if item.label == "Run simulation").click().run()
    assert "lead_time_days: too long" in text(app) and app.slider and not app.exception


# The client


def test_answers_are_kept_until_data_is_reloaded(connected):
    app = show("overview")
    count = len(connected)
    app.run()
    assert len(connected) == count
    app.button(key="reload").click().run()
    assert len(connected) == 2 * count


def test_failures_are_not_kept(monkeypatch):
    answers = [httpx2.Response(503, json=error_body("unavailable", "Down")),
               httpx2.Response(200, json={"data": [1], "value_types": {}, "notes": [], "page": None})]
    answer_with(monkeypatch, lambda request: answers.pop(0))
    with pytest.raises(api.ApiUnavailable, match="Down"):
        api.get("/x")
    assert api.get("/x").data == [1] == api.get("/x").data


def test_incomplete_lists_are_refused(monkeypatch):
    body = {"data": [1, 2], "value_types": {}, "notes": [], "page": {"total": 3, "pages": 1}}
    answer_with(monkeypatch, lambda request: httpx2.Response(200, json=body))
    with pytest.raises(api.ApiUnavailable, match="changed while"):
        api.get_all("/x")


def test_parameters_and_paths(monkeypatch):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx2.Response(200, json={"data": [], "value_types": {}, "notes": [], "page": None})

    answer_with(monkeypatch, handler)
    api.get(api.product_path("a/b ?", "sales"), flag=True, none=None, search="50% & more")
    assert seen == ["http://api.test/api/v1/products/a%2Fb%20%3F/sales?flag=true&search=50%25%20%26%20more"] or (
        seen == ["http://api.test/api/v1/products/a%2Fb%20%3F/sales?flag=true&search=50%25+%26+more"])


def test_requests_have_a_time_limit():
    timeout = api.connect.__wrapped__("http://api.test").timeout
    assert 0 < timeout.connect <= 5 and 0 < timeout.read <= 30


def test_last_kind_wins():
    reply = api.Reply([], {"a": "real", "b": "assumed", "c": "forecast"})
    assert (reply.kind("a"), reply.kind("a", "c"), reply.kind("c", "b", "a")) == ("real", "forecast", "assumed")


# Settings and rules of the project


def test_api_address(monkeypatch, tmp_path):
    missing = tmp_path / "missing.env"
    assert load_settings(missing).api_url == "http://127.0.0.1:8000"
    monkeypatch.setenv("DEMANDIQ_API_URL", "https://api.example/ ")
    assert load_settings(missing).api_url == "https://api.example"
    for wrong in ("api.example", "ftp://api.example", "http://", "http://x:port", "http://user:hunter2@api.example"):
        monkeypatch.setenv("DEMANDIQ_API_URL", wrong)
        with pytest.raises(ConfigurationError, match="DEMANDIQ_API_URL must look like") as caught:
            load_settings(missing)
        assert "hunter2" not in str(caught.value)


def test_dashboard_uses_only_the_api():
    """It loads no database driver or model library, and reads no result files."""
    code = ("import sys, demandiq.dashboard.app; "
            "print([name for name in ('sqlalchemy', 'psycopg', 'torch', 'lightgbm') if name in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert done.stdout.strip() == "[]", done.stderr
    for path in (PROJECT_ROOT / "demandiq" / "dashboard").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not any(word in source for word in ("read_csv", "read_parquet", "open(", "data_dir", "demandiq.database"))


def test_theme_has_the_colours_of_the_design():
    theme = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert (theme["primaryColor"], theme["textColor"]) == (ui.TEAL, ui.INK) == ("#0F766E", "#1C2526")
    assert (ui.LIGHT, ui.PALE, ui.PAGE, ui.CARD) == ("#99D5CC", "#DDF1EE", "#F6F3EC", "#FFFFFF")


@pytest.mark.parametrize("value, digits, sign, expected", [
    (0.1234, 1, True, "+12.3%"), (-0.0001, 0, True, "0%"), (0, 1, True, "0.0%"), (None, 0, False, "–"),
    (-0.601, 1, True, "-60.1%"), (12.5, 0, True, "+1,250%")])
def test_percentages(value, digits, sign, expected):
    assert ui.percent(value, digits, sign) == expected


def test_text_from_the_data_has_no_formatting():
    assert ui.plain("a*b_[c](d)$") == r"a\*b\_\[c\](d)\$"
