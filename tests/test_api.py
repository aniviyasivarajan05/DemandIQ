"""The database, the loader and the API, on the test database only.

These tests are in one file because they share the database and one set of saved results. The
results come from the real commands on small synthetic data, apart from the reports on other
datasets, which are written by hand.
"""

import json
import shutil
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import DBAPIError

from demandiq import pipeline
from demandiq.__main__ import main
from demandiq.analytics.pricing import price_what_if
from demandiq.api import routes, schemas
from demandiq.api.app import MAX_BODY_BYTES, create_app
from demandiq.api.database import RequestLimit, TooMany
from demandiq.config import PROJECT_ROOT, load_settings
from demandiq.database import load
from demandiq.database import models as m
from demandiq.database.load import loaded_version
from demandiq.database.engine import is_test_database, make_engine, migrate
from demandiq.errors import ConfigurationError, DatabaseError, DatasetError, ReconciliationError
from tests.test_backtest import SALES, configure
from tests.test_holdout import finished, prepared  # noqa: F401  (fixtures)
from tests.test_inventory import ready  # noqa: F401  (fixture)

API = "/api/v1"
TEST_LOCK = 7_215_002
RELIABLE = "P01"
SAVED = {"DEMANDIQ_SIMULATION_RUNS": "10", "DEMANDIQ_SIMULATION_DAYS": "28"}


# The test database


def require_test_database(engine) -> None:
    """Refuse to delete anything unless both the address and the server name a test database."""
    if not is_test_database(engine.url.render_as_string(hide_password=False)):
        raise ConfigurationError("Tests delete data, so the database name must contain 'test'")
    with engine.connect() as connection:
        if "test" not in connection.scalar(text("SELECT current_database()")).lower():
            raise ConfigurationError("The server opened a database that is not a test database")


def empty(engine) -> None:
    require_test_database(engine)
    with engine.begin() as connection:
        m.Base.metadata.drop_all(connection)
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))


@pytest.fixture(scope="module")
def engine():
    url = load_settings().test_database_url
    if not url:
        pytest.skip("DEMANDIQ_TEST_DATABASE_URL is not set")
    engine = make_engine(url)
    require_test_database(engine)
    with engine.connect() as guard:
        # A second test run at the same time waits here.
        guard.execute(select(func.pg_advisory_lock(TEST_LOCK)))
        guard.commit()
        empty(engine)
        yield engine
        empty(engine)
        guard.execute(select(func.pg_advisory_unlock(TEST_LOCK)))
        guard.commit()
    engine.dispose()


# Saved results


def write_market(data):
    """Small results of the other datasets, in the format of the real files."""
    reports = data / "reports"
    for name, stores, products, first in (
        ("m5_S1", 1, 6, "2030-01-01"), ("favorita", 54, 33, "2013-01-01"), ("rossmann", 1115, None, "2013-01-01"),
        ("online_retail_ii", None, None, "2009-12-01"), ("instacart", None, None, None)):
        (data / "processed" / f"{name}_quality.json").write_text(json.dumps({
            "rows": 1234, "stores": stores, "products": products, "passed": True,
            "first_date": f"{SALES['date'].min():%Y-%m-%d}" if name == "m5_S1" else first,
            "last_date": f"{SALES['date'].max():%Y-%m-%d}" if name == "m5_S1" else first}))

    def write(path, rows):
        (reports / path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(reports / path, index=False)

    write("favorita/promotions/families.csv", [
        {"family": family, "store_days": 900, "promoted_store_days": days, "typical_items": items,
         "status": status, "difference": value, "low": low, "high": high, "difference_same_date": value}
        for family, days, items, status, value, low, high in (
            ("BREAD", 400, 3.0, "estimated", 0.09, 0.05, 0.13),
            ("BOOKS", 2, None, "not enough data", None, None, None))])
    write("rossmann/promotions/revenue.csv", [
        {"grouping": grouping, "group": group, "open_days": 700, "promotion_days": 300,
         "revenue_without": 5900.5, "revenue_with": 8200.25, "difference": 0.389, "low": 0.36, "high": 0.419}
        for grouping, group in (("All", "All open days"), ("Weekday", "Monday"))])
    group = {"customers": 10, "share_of_customers": 0.5, "median_recency": 15.0, "median_orders": 4.0,
             "median_net_value": 100.5, "net_value": 2000.75, "share_of_net_value": 0.6}
    write("online_retail_ii/segments/segments.csv", [
        {"segment": name, **group, "rule": f"rule of {name}"} for name in ("New", "Champions")])
    write("online_retail_ii/segments/clusters.csv", [{"cluster": number, **group} for number in (1, 2)])
    write("online_retail_ii/retention/cohorts.csv", [
        {"cohort": cohort, "customers": 20, "months_since": month, "active": 20 - 8 * month,
         "retention": 1 - 0.4 * month, "is_complete": month == 0}
        for cohort in ("2009-12", "2010-01") for month in (0, 1)])
    for name in ("average", "average_without_first_cohort"):
        write(f"online_retail_ii/retention/{name}.csv", [
            {"months_since": 0, "cohorts": 2, "customers": 40, "active": 40, "retention": 1.0}])
    write("instacart/baskets/pairs.csv", [
        {"product_a": number, "name_a": f"Milk {number}%", "product_b": number + 100, "name_b": "Oat_Bread",
         "orders_both": 50 + number % 3, "orders_a": 200, "orders_b": 300, "support": 0.01,
         "confidence_a_to_b": 0.25, "confidence_b_to_a": 0.17, "lift": 1 + number % 4, "check_lift": 1.5,
         "check": "confirmed" if number % 2 else "not confirmed",
         "same_aisle": [True, False, None][number % 3]} for number in range(1, 26)])


@pytest.fixture(scope="module")
def saved(ready, tmp_path_factory):  # noqa: F811
    """A data directory with every result that the loader needs."""
    data = shutil.copytree(ready, tmp_path_factory.mktemp("saved") / "data")
    with pytest.MonkeyPatch.context() as patch:
        settings = configure(patch, data)
        for name, value in {"DEMANDIQ_M5_STORES": "S1", "DEMANDIQ_DATABASE_URL": "", **SAVED}.items():
            patch.setenv(name, value)
        write_market(data)
        for command in (["explore"], ["recommend"], ["simulate"], ["scenarios"],
                        ["elasticity", "--dataset", "m5"]):
            assert main(command) == 0
        # The synthetic prices never change, so one product gets an estimate by hand.
        path = settings.reports_dir / "m5_S1" / "elasticity" / "products.csv"
        table = pd.read_csv(path)
        row = table["product_id"] == RELIABLE
        for name, value in {"status": "reliable", "current_price": 3.0, "lowest_price": 2.0,
                            "highest_price": 4.0, "largest_cut": -0.2, "largest_rise": 0.25,
                            "elasticity": -2.0, "low": -3.0, "high": -1.0}.items():
            table[name] = table[name].astype(object) if name == "status" else table[name].astype("float64")
            table.loc[row, name] = value
        table.to_csv(path, index=False)
        return load_settings()


@pytest.fixture(scope="module")
def settings(saved, engine):
    return replace(
        saved, database_url=engine.url.render_as_string(hide_password=False), simulations_per_minute=10_000)


@pytest.fixture(scope="module")
def loaded(settings):
    return load.load_database(settings)


@pytest.fixture(scope="module")
def client(settings, loaded):
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def private(settings, tmp_path):
    """Settings with a copy of the results that a test may damage."""
    return replace(settings, data_dir=shutil.copytree(settings.data_dir, tmp_path / "data"))


def get(client, path, status=200, **query):
    response = client.get(API + path, params=query or None)
    assert response.status_code == status, response.text
    return response.json()


def everything(client, path, **query):
    return get(client, path, page_size=200, **query)["data"]


def fingerprints(engine):
    """A checksum of the contents of every table, apart from the time of the load."""
    with engine.connect() as connection:
        return {table.name: connection.scalar(text(
            "SELECT md5(string_agg(line, chr(10) ORDER BY line)) "
            f'FROM (SELECT t::text line FROM "{table.name}" t) x'))
            for table in m.Base.metadata.sorted_tables if table.name != "load_records"}


def assert_rows_match(rows, source, columns, key):
    """Compare API rows with a saved file; `columns` maps API names to those of the file."""
    found = pd.DataFrame(rows).set_index(key)
    names = {name: name for name in columns} if not isinstance(columns, dict) else columns
    source = source.set_index([names.get(name, name) for name in key])
    assert len(found) == len(source) and set(found.index) == set(source.index)
    source = source.loc[found.index]
    for name, original in names.items():
        left, right = found[name], source[original]
        if pd.api.types.is_numeric_dtype(right) and right.dtype != bool:
            np.testing.assert_allclose(left.astype("float64"), right.astype("float64"), rtol=1e-12, err_msg=name)
        else:
            assert left.astype(object).where(left.notna(), None).tolist() == (
                right.astype(object).where(right.notna(), None).tolist()), name


# Protection of real data


@pytest.mark.parametrize("url, expected", [
    ("postgresql+psycopg://u:p@h/demandiq_test", True), ("postgresql+psycopg://u:p@h/Test", True),
    ("postgresql+psycopg://test:test@test.example/demandiq", False), ("postgresql+psycopg://u:p@h", False),
    (None, False)])
def test_only_the_database_name_makes_a_test_database(url, expected):
    assert is_test_database(url) is expected


def test_destructive_tests_refuse_other_databases():
    other = make_engine("postgresql+psycopg://test:secret@test.invalid/demandiq")
    with pytest.raises(ConfigurationError, match="must contain 'test'") as caught:
        empty(other)
    assert "secret" not in str(caught.value)


def test_tests_never_see_the_real_database():
    assert load_settings().database_url is None


# Configuration


def test_addresses_are_checked_but_never_shown(tmp_path, monkeypatch):
    missing = tmp_path / "missing.env"
    for scheme in ("postgres", "postgresql", "postgresql+psycopg"):
        monkeypatch.setenv("DEMANDIQ_DATABASE_URL", f"{scheme}://u:hunter2@h/db")
        settings = load_settings(missing)
        assert settings.database_url == "postgresql+psycopg://u:hunter2@h/db"
        assert "hunter2" not in repr(settings)
    for wrong in ("mysql://u:hunter2@h/db", "hunter2"):
        monkeypatch.setenv("DEMANDIQ_DATABASE_URL", wrong)
        with pytest.raises(ConfigurationError, match="DEMANDIQ_DATABASE_URL must look like") as caught:
            load_settings(missing)
        assert "hunter2" not in str(caught.value)


def test_origins(tmp_path, monkeypatch):
    missing = tmp_path / "missing.env"
    assert load_settings(missing).cors_origins == ("http://localhost:8501",)
    monkeypatch.setenv("DEMANDIQ_CORS_ORIGINS", "https://a.example/, https://b.example")
    assert load_settings(missing).cors_origins == ("https://a.example", "https://b.example")
    monkeypatch.setenv("DEMANDIQ_CORS_ORIGINS", "")
    assert load_settings(missing).cors_origins == ()
    for wrong in ("*", "https://*.example.com", "example.com"):
        monkeypatch.setenv("DEMANDIQ_CORS_ORIGINS", wrong)
        with pytest.raises(ConfigurationError, match="DEMANDIQ_CORS_ORIGINS"):
            load_settings(missing)


def test_example_has_dummy_addresses():
    values = dotenv_values(PROJECT_ROOT / ".env.example")
    assert "user:password@localhost" in values["DEMANDIQ_DATABASE_URL"]
    assert is_test_database(values["DEMANDIQ_TEST_DATABASE_URL"])
    assert not is_test_database(values["DEMANDIQ_DATABASE_URL"])


def test_missing_address_is_explained(monkeypatch, capsys):
    assert main(["load-database"]) == 1
    assert "DEMANDIQ_DATABASE_URL is not set" in capsys.readouterr().err
    with pytest.raises(ConfigurationError, match="is not set"):
        create_app(load_settings())


# Migrations and loading


def test_migrations_make_exactly_the_models_and_can_be_undone(engine):
    for _ in range(2):
        migrate(engine)
        with engine.connect() as connection:
            assert set(inspect(connection).get_table_names()) == {
                *m.Base.metadata.tables, "alembic_version"}
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            assert compare_metadata(context, m.Base.metadata) == []
        migrate(engine)  # Nothing to do.
        migrate(engine, "base")
        with engine.connect() as connection:
            assert inspect(connection).get_table_names() == ["alembic_version"]


def test_loading_twice_gives_the_same_tables(settings, loaded, engine):
    first = fingerprints(engine)
    again = load.load_database(settings)
    assert again["rows"] == loaded["rows"] and fingerprints(engine) == first
    assert again["bytes"] <= loaded["bytes"] * 1.05
    with engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(m.LoadRecord)) == 1
        assert connection.scalar(select(m.LoadRecord.row_counts)) == loaded["rows"]


def test_row_counts_match_the_files(settings, loaded):
    rows, data = loaded["rows"], settings.data_dir
    products = SALES["product_id"].nunique()
    last = SALES["date"].max()
    recent = SALES[(SALES["date"] > last - pd.Timedelta(days=180)) & SALES["is_listed"]]
    assert rows["products"] == rows["inventory"] == rows["recommendations"] == products
    assert rows["product_sales"] == len(recent) < len(SALES)
    assert rows["daily_totals"] == SALES[SALES["is_listed"]].groupby("department")["date"].nunique().sum()
    assert rows["forecasts"] == products * 28 * 2
    assert rows["past_totals"] == products * 6
    assert rows["scenario_results"] == len(pd.read_csv(data / "inventory/m5_S1/scenarios/scenarios.csv"))
    assert rows["product_pairs"] == 25 and rows["datasets"] == 5
    assert set(rows) == set(m.Base.metadata.tables) - {"load_records"}


def test_failed_load_changes_nothing(settings, loaded, engine, monkeypatch):
    before, copy = fingerprints(engine), load.copy

    def lose_a_row(connection, table):
        if table.model is m.Forecast:
            table = replace(table, rows=table.rows.iloc[1:])
        copy(connection, table)

    monkeypatch.setattr(load, "copy", lose_a_row)
    with pytest.raises(ReconciliationError, match="Table forecasts has 335 rows, but its source has 336"):
        load.load_database(settings)
    assert fingerprints(engine) == before

    def change_a_value(connection, table):
        if table.model is m.ProductSales:
            table = replace(table, rows=table.rows.assign(units=table.rows["units"] + 1))
        copy(connection, table)

    monkeypatch.setattr(load, "copy", change_a_value)
    with pytest.raises(ReconciliationError, match="units in product sales"):
        load.load_database(settings)
    assert fingerprints(engine) == before


def test_results_that_do_not_belong_together_are_refused(private, loaded):
    path = private.inventory_dir / "m5_S1" / "recommendations" / "recommendations.csv"
    original = pd.read_csv(path)
    original.assign(assumed_service_level=0.9).to_csv(path, index=False)
    with pytest.raises(ReconciliationError, match="other stock, forecasts or assumptions"):
        load.collect(private)
    original.to_csv(path, index=False)
    daily = private.reports_dir / "m5_S1" / "daily.csv"
    pd.read_csv(daily).assign(units=1).to_csv(daily, index=False)
    with pytest.raises(ReconciliationError, match="explore` again"):
        load.collect(private)
    shutil.rmtree(private.inventory_dir / "m5_S1" / "scenarios")
    with pytest.raises((DatasetError, ReconciliationError)):
        load.collect(private)


def test_changed_forecast_files_are_refused(private, loaded):
    path = private.forecasts_dir / "m5_S1" / "future" / "daily_quantiles.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path)
    with pytest.raises(ReconciliationError, match="incomplete or was changed"):
        load.collect(private)


def test_missing_results_name_the_command(private, loaded):
    (private.reports_dir / "instacart" / "baskets" / "pairs.csv").unlink()
    with pytest.raises(DatasetError, match="baskets --dataset instacart"):
        load.collect(private)


def test_command_reports_rows_but_not_the_address(settings, loaded, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "S1")
    monkeypatch.setenv("DEMANDIQ_DATABASE_URL", settings.database_url)
    assert main(["load-database"]) == 0
    output = "".join(capsys.readouterr())
    assert "product_sales" in output and "Database size" in output
    assert settings.database_url not in output and "://" not in output


def test_load_without_a_server_is_explained(settings, monkeypatch):
    away = replace(settings, database_url="postgresql+psycopg://someone:hunter2@127.0.0.1:1/x_test")
    with pytest.raises(DatabaseError) as caught:
        load.load_database(away)
    assert not {"hunter2", "someone", "127.0.0.1"} & set(str(caught.value).split())
    assert "hunter2" not in str(caught.value) and "127.0.0.1" not in str(caught.value)


# API values against the saved files


def test_every_endpoint_answers_and_labels_every_value(client):
    urls = {
        "/live": "", "/health": "", "/datasets": "", "/datasets/{name}": "/datasets/m5_S1", "/overview": "", "/products": "",
        "/products/{product_id}": "/products/P01", "/products/{product_id}/sales": "/products/P01/sales",
        "/sales": "", "/forecasts": "", "/forecasts/totals": "", "/forecasts/{product_id}": "/forecasts/P01",
        "/models/comparison": "", "/models/final-test": "", "/inventory": "", "/inventory/summary": "",
        "/recommendations": "", "/simulation": "", "/scenarios": "", "/prices/departments": "",
        "/prices/products": "", "/prices/what-if": "/prices/what-if?product_id=P01&price=3.3",
        "/promotions": "", "/customers": "", "/baskets": ""}
    documented = client.get("/openapi.json").json()["paths"]
    assert {path.removeprefix(API) for path in documented} == {*urls, "/simulation/run"}

    def leaves(value, prefix=""):
        if isinstance(value, list):
            return set().union(*(leaves(item, prefix) for item in value)) if value and isinstance(
                value[0], dict) else {prefix}
        if isinstance(value, dict):
            return set().union(*(leaves(item, f"{prefix}.{name}".lstrip(".")) for name, item in value.items()))
        return {prefix}

    answers = [get(client, url or path) for path, url in urls.items() if path not in ("/live", "/health")]
    answers.append(client.post(f"{API}/simulation/run", json={}).json())
    for answer in answers:
        assert answer["data"] and leaves(answer["data"]) == set(answer["value_types"])
        assert set(answer["value_types"].values()) <= {"real", "forecast", "assumed", "simulated"}
    for path in documented.values():
        for operation in path.values():
            assert operation["summary"] and {"404", "422", "503"} <= set(operation["responses"])


def test_health(client):
    body = get(client, "/health")
    assert body["status"] == body["database"] == "ok" and body["data_loaded_at"]


def test_products_and_inventory_match_the_file(client, settings):
    source = pd.read_csv(settings.inventory_dir / "m5_S1" / "products.csv")
    assert_rows_match(everything(client, "/products"), source, {
        "department": "department", "category": "category", "abc": "abc", "xyz": "xyz", "price": "price",
        "revenue_52_weeks": "revenue", "units_52_weeks": "units"}, ["product_id"])
    columns = [column.name for column in m.InventoryItem.__table__.columns if column.name != "product"]
    assert len(columns) > 20
    assert_rows_match(everything(client, "/inventory"), source, columns, ["product_id"])
    summary = get(client, "/inventory/summary")["data"]
    assert summary["safety_stock"] == pytest.approx(source["safety_stock"].sum())
    assert {row["status"]: row["products"] for row in summary["statuses"]} == (
        source["status"].value_counts().to_dict())
    assumptions = pd.read_csv(settings.inventory_dir / "m5_S1" / "recommendations" / "assumptions.csv")
    assert [row["label"] for row in summary["assumptions"]] == assumptions["assumption"].tolist()
    np.testing.assert_allclose(
        np.array([row["amount"] for row in summary["assumptions"]], dtype=float), assumptions["value"])


def test_recommendations_match_the_files(client, settings):
    folder = settings.inventory_dir / "m5_S1" / "recommendations"
    source = pd.read_csv(folder / "recommendations.csv")
    rows = everything(client, "/recommendations")
    assert_rows_match(rows, source, [
        "decision", "order_units", "order_packs", "order_cost", "decided_by", "cover_limit_units", "above_limit",
        "below_point", "days_of_cover_after", "avoided_lost_units", "avoided_lost_sales", "reason", "conflict",
        "stock_position", "reorder_point_units"], ["product_id"])
    assert_rows_match(rows, pd.read_csv(folder / "newsvendor.csv"), {
        "single_period_units": "units", "single_period_probability": "critical_ratio"}, ["product_id"])
    wanted = everything(client, "/recommendations", decision="order")
    assert {row["product_id"] for row in wanted} == set(source.loc[source["decision"] == "order", "product_id"])


def test_forecasts_match_the_files(client, settings):
    folder = settings.forecasts_dir / "m5_S1" / "future"
    quantiles = ["forecast", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q99"]
    daily = pd.read_parquet(folder / "daily_quantiles.parquet")
    total = pd.read_parquet(folder / "total_quantiles.parquet")
    for product in ("P00", "P05"):
        body = get(client, f"/forecasts/{product}")["data"]
        for name, source in (("daily", daily.assign(days=daily["day"])), ("totals", total)):
            assert_rows_match(
                body[name], source[source["product_id"] == product], quantiles, ["days"])
    for days in (7, 28):
        rows = everything(client, "/forecasts", days=days)
        assert_rows_match(rows, total[total["days"] == days], quantiles, ["product_id"])
    store = get(client, "/forecasts/totals")["data"]
    np.testing.assert_allclose(
        [row["forecast"] for row in store], daily.groupby("date")["forecast"].sum().to_numpy())


def test_sales_match_the_source(client):
    listed = SALES[SALES["is_listed"]].assign(revenue=lambda rows: rows["units_sold"] * rows["price"])
    for group, interval in (("department", "day"), ("category", "month"), ("store", "week")):
        rows = pd.DataFrame(get(client, "/sales", group_by=group, interval=interval)["data"])
        assert rows["units"].sum() == listed["units_sold"].sum()
        assert rows["revenue"].sum() == pytest.approx(listed["revenue"].sum())
        assert not rows.duplicated(["period", "group"]).any()
        if group != "store":
            assert rows.groupby("group")["units"].sum().to_dict() == (
                listed.groupby(group, observed=True)["units_sold"].sum().to_dict())
    month = listed["date"].max().strftime("%Y-%m-01")
    rows = get(client, "/sales", start=month)["data"]
    assert len(rows) == 1 and rows[0]["units"] == listed.loc[listed["date"] >= month, "units_sold"].sum()
    days = get(client, "/products/P03/sales", days=30)["data"]
    source = listed[listed["product_id"] == "P03"].tail(30)
    assert [row["units"] for row in days] == source["units_sold"].tolist()
    assert [row["date"] for row in days] == source["date"].dt.strftime("%Y-%m-%d").tolist()


def test_model_results_match_the_files(client, settings):
    folder = settings.backtests_dir / "m5_S1"
    metrics = ["mae", "rmse", "wape", "mase", "rmsse", "weighted_rmsse", "bias", "bias_share"]
    for scope in ("all_products", "sample"):
        body = get(client, "/models/comparison", scope=scope)["data"]
        summary = pd.read_csv(folder / "lstm" / "summary.csv")
        assert_rows_match(body["summary"], summary[summary["scope"] == scope], [
            "rmsse_mean", "rmsse_std", "weighted_rmsse_mean", "wape_mean", "wins", "window_count"],
            ["windows", "model"])
        windows = pd.read_csv(folder / "lstm" / "metrics_by_window.csv")
        assert_rows_match(body["windows"], windows[windows["scope"] == scope].rename(
            columns={"window": "start_date"}), metrics, ["start_date", "model"])
    assert body["default_model"] == "blend_50_50"
    test = get(client, "/models/final-test")["data"]
    rows = pd.DataFrame(test["results"])
    assert_rows_match(rows[rows["grouping"] == "overall"], pd.read_csv(
        folder / "holdout" / "metrics.csv"), metrics, ["model"])
    groups = pd.read_csv(folder / "holdout" / "metrics_by_group.csv").rename(columns={"group": "group_name"})
    assert_rows_match(rows[rows["grouping"] != "overall"], groups, metrics, ["model", "grouping", "group_name"])
    coverage = pd.read_csv(folder / "holdout" / "interval_comparison.csv").rename(
        columns={"group": "group_name"})
    assert_rows_match(test["coverage"], coverage, ["coverage_50", "coverage_90", "pinball"],
                      ["kind", "grouping", "group_name"])


def test_simulations_match_the_files(client, settings):
    folder = settings.inventory_dir / "m5_S1"
    metrics = ["fill_rate", "stockout_days", "average_stock", "orders", "total_cost"]
    body = get(client, "/simulation")["data"]
    rows = pd.DataFrame(body["results"])
    comparison = pd.read_csv(folder / "simulation" / "comparison.csv")
    assert_rows_match(rows[rows["part"] == "comparison"], comparison, metrics, ["demand", "policy"])
    tradeoff = pd.read_csv(folder / "simulation" / "tradeoff.csv")
    assert_rows_match(rows[rows["part"] == "trade-off"], tradeoff, metrics, ["demand", "policy", "setting"])
    assert_rows_match(body["differences"], pd.read_csv(folder / "simulation" / "difference.csv"),
                      ["difference", "low", "high"], ["demand", "metric"])
    assert_rows_match(get(client, "/scenarios")["data"], pd.read_csv(folder / "scenarios" / "scenarios.csv"),
                      [*metrics, "note", "fill_rate_low", "total_cost_high"], ["scenario", "policy"])


def test_market_results_match_the_files(client, settings):
    reports = settings.reports_dir
    pairs = pd.read_csv(reports / "instacart/baskets/pairs.csv")
    assert_rows_match(everything(client, "/baskets"), pairs, {
        "lift": "lift", "support": "support", "orders_both": "orders_both", "check_result": "check",
        "same_aisle": "same_aisle"}, ["product_a", "product_b"])
    families = pd.read_csv(reports / "favorita/promotions/families.csv").rename(
        columns={"family": "group_name"})
    assert_rows_match(get(client, "/promotions", dataset="favorita")["data"], families,
                      ["difference", "low", "high", "status", "typical_items"], ["group_name"])
    revenue = get(client, "/promotions", dataset="rossmann")["data"]
    assert [row["mean_with"] for row in revenue] == [8200.25] * 2 and revenue[0]["outcome"] == "revenue"
    assert len(get(client, "/promotions")["data"]) == 4
    customers = get(client, "/customers")["data"]
    assert [row["name"] for row in customers["segments"]] == ["New", "Champions"]
    assert [row["name"] for row in customers["clusters"]] == ["1", "2"]
    assert len(customers["retention"]) == 6
    departments = pd.read_csv(reports / "m5_S1/elasticity/departments.csv")
    assert_rows_match(get(client, "/prices/departments")["data"], departments,
                      ["elasticity", "products"], ["department"])


def test_price_what_if_is_the_existing_calculation(client, settings):
    table = pd.read_csv(settings.reports_dir / "m5_S1" / "elasticity" / "products.csv")
    effect = price_what_if(table, RELIABLE, 3.3)
    body = get(client, "/prices/what-if", product_id=RELIABLE, price=3.3)["data"]
    assert body["units_change"] == pytest.approx(1.1**-2 - 1) == pytest.approx(effect.units[0])
    assert (body["units_change_low"], body["units_change_high"]) == pytest.approx(effect.units[1:])
    assert body["revenue_change"] == pytest.approx(effect.revenue[0])
    assert "from 2.40 to 3.75" in get(
        client, "/prices/what-if", 422, product_id=RELIABLE, price=9)["error"]["message"]
    assert "no reliable elasticity" in get(
        client, "/prices/what-if", 422, product_id="P00", price=3)["error"]["message"]
    get(client, "/prices/what-if", 404, product_id="P99", price=3)


def test_overview_adds_up(client, settings):
    body = get(client, "/overview")["data"]
    source = pd.read_csv(settings.inventory_dir / "m5_S1" / "products.csv")
    orders = pd.read_csv(settings.inventory_dir / "m5_S1" / "recommendations" / "recommendations.csv")
    daily = pd.read_parquet(settings.forecasts_dir / "m5_S1" / "future" / "daily_quantiles.parquet")
    comparison = pd.read_csv(settings.inventory_dir / "m5_S1" / "simulation" / "comparison.csv")
    assert body["units"] == SALES.loc[SALES["is_listed"], "units_sold"].sum()
    assert body["forecast_units"] == pytest.approx(daily["forecast"].sum())
    assert body["overstock"] == (source["status"] == "overstock").sum()
    assert body["orders_recommended"] == (orders["decision"] == "order").sum()
    assert body["order_cost"] == pytest.approx(orders["order_cost"].sum())
    assert body["simulated_fill_rate"] == pytest.approx(comparison["fill_rate"].iloc[0])


# Kinds of values


def test_made_up_stock_is_simulated_and_actual_stock_is_not():
    made_up = schemas.value_types(list[schemas.InventoryRow], True)
    actual = schemas.value_types(list[schemas.InventoryRow], False)
    assert made_up["on_hand"] == made_up["status"] == "simulated"
    assert (actual["on_hand"], actual["status"]) == ("real", "assumed")
    for kinds in (made_up, actual):
        assert (kinds["price"], kinds["daily_demand"], kinds["order_quantity"]) == ("real", "forecast", "assumed")


def test_responses_state_the_kinds(client):
    inventory = get(client, "/inventory")
    assert inventory["value_types"]["on_hand"] == "simulated"
    assert any("SIMULATED STOCK" in note for note in inventory["notes"])
    assert set(get(client, "/sales")["value_types"].values()) == {"real"}
    forecast = get(client, "/forecasts/P01")["value_types"]
    assert forecast["daily.q95"] == "forecast"
    assert get(client, "/simulation")["value_types"]["results.fill_rate"] == "simulated"


# Searching, filtering and paging


@pytest.mark.parametrize("path, sort, key", [
    ("/products", "price", "product_id"), ("/inventory", "stockout_risk_protection", "product_id"),
    ("/recommendations", "order_units", "product_id"), ("/forecasts", "forecast", "product_id"),
    ("/baskets", "lift", "product_a"), ("/prices/products", None, "product_id")])
def test_pages_cover_everything_once(client, path, sort, key):
    query = {"sort": sort} if sort else {}
    whole = everything(client, path, **query)
    size, seen, number = 4, [], 1
    while True:
        body = get(client, path, page=number, page_size=size, **query)
        assert body["page"] == {"page": number, "page_size": size, "total": len(whole),
                                "pages": -(-len(whole) // size)}
        if not body["data"]:
            break
        seen += [row[key] for row in body["data"]]
        number += 1
    assert number - 1 == -(-len(whole) // size)
    assert seen == [row[key] for row in whole] and len(set(seen)) == len(seen)
    if sort:
        values = [row[sort] for row in whole if row[sort] is not None]
        assert values == sorted(values, reverse=path == "/baskets")


def test_filters(client):
    assert [row["product_id"] for row in everything(client, "/products", search="p0")] == [
        f"P{number:02d}" for number in range(6)]
    assert [row["product_id"] for row in everything(client, "/products", search="03")] == ["P03"]
    rows = everything(client, "/products", department="D1", category="C1")
    assert {row["department"] for row in rows} == {"D1"} and len(rows) == 3
    assert everything(client, "/products", department="D1", category="C0") == []
    assert {row["check_result"] for row in everything(client, "/baskets", confirmed_only=True)} == {"confirmed"}
    assert all(row["lift"] >= 3 for row in everything(client, "/baskets", min_lift=3))
    assert {row["same_aisle"] for row in everything(client, "/baskets", same_aisle=False)} == {False}


@pytest.mark.parametrize("path", ["/products", "/baskets"])
def test_search_is_literal(client, path):
    assert everything(client, path, search="' OR 1=1 --") == []
    assert everything(client, path, search="P%0") == []
    # In the baskets, % and _ are part of the names and must match themselves only.
    assert len(everything(client, "/baskets", search="7%")) == 2
    assert everything(client, "/baskets", search="OatxBread") == []
    assert len(everything(client, "/baskets", search="t_b")) == 25


# Bad input


@pytest.mark.parametrize("path, field", [
    ("/products?page=0", "page"), ("/products?page=x", "page"), ("/products?page_size=201", "page_size"),
    ("/products?sort=key", "sort"), ("/products?order=down", "order"), ("/products?abc=D", "abc"),
    ("/products?search=", "search"), ("/products?search=" + "x" * 61, "search"),
    ("/products?search=%00", "search"), ("/products?store=%0A", "store"), ("/products/%00", "product_id"),
    ("/products/P01/sales?days=181", "days"), ("/forecasts?days=29", "days"), ("/sales?start=2030-02-31", "start"),
    ("/sales?interval=year", "interval"), ("/sales?group_by=product", "group_by"),
    ("/models/comparison?scope=all", "scope"), ("/prices/what-if?product_id=P01", "price"),
    ("/prices/what-if?product_id=P01&price=0", "price"), ("/prices/what-if?product_id=P01&price=nan", "price"),
    ("/prices/what-if?product_id=P01&price=inf", "price"), ("/promotions?dataset=m5", "dataset"),
    ("/baskets?min_lift=-1", "min_lift"), ("/baskets?same_aisle=maybe", "same_aisle")])
def test_bad_queries(client, path, field):
    response = client.get(API + path)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_input" and [item["field"] for item in error["problems"]] == [field]
    assert "x" * 61 not in response.text


def test_start_after_end(client):
    assert "start" in get(client, "/sales", 422, start="2030-03-01", end="2030-01-01")["error"]["message"]


@pytest.mark.parametrize("path", [
    "/products/NOPE", "/products/NOPE/sales", "/forecasts/NOPE", "/datasets/nope",
    "/products?store=XX_9", "/nope"])
def test_unknown_items(client, path):
    response = client.get(API + path)
    assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize("body, field", [
    ({"lead_time_days": 0}, "lead_time_days"), ({"lead_time_days": 22}, "lead_time_days"),
    ({"lead_time_days": 3.5}, "lead_time_days"), ({"service_level": 0.995}, "service_level"),
    ({"service_level": 0.4}, "service_level"), ({"demand_change": -0.6}, "demand_change"),
    ({"demand_change": 1.1}, "demand_change"), ({"holding_rate": 0}, "holding_rate"),
    ({"order_budget": -1}, "order_budget"), ({"order_budget": 1e9}, "order_budget"),
    ({"runs": 101}, "runs"), ({"days": 85}, "days"), ({"product_limit": 51}, "product_limit"),
    ({"product_ids": []}, "product_ids"), ({"product_ids": [f"P{n}" for n in range(51)]}, "product_ids"),
    ({"product_ids": ["a;b"]}, "product_ids.0"), ({"unknown": 1}, "unknown"),
    ({"product_ids": ["P01"], "category": "C0"}, "body")])
def test_simulator_limits(client, body, field):
    response = client.post(f"{API}/simulation/run", json=body)
    assert response.status_code == 422
    assert [item["field"] for item in response.json()["error"]["problems"]] == [field]


def test_malformed_and_oversized_bodies(client):
    url = f"{API}/simulation/run"
    headers = {"Content-Type": "application/json"}
    for content in (b"{", b"[]", b'{"demand_change": NaN}', b'{"demand_change": 1e999}'):
        assert client.post(url, content=content, headers=headers).status_code == 422
    assert client.post(url, content=b" " * (MAX_BODY_BYTES + 1), headers=headers).status_code == 413
    assert client.post(url, content=iter([b"{}"]), headers=headers).status_code == 411
    assert client.get(url).status_code == 405


# The simulator


def test_simulator_repeats_the_saved_scenarios(client, settings):
    saved = pd.read_csv(settings.inventory_dir / "m5_S1" / "scenarios" / "scenarios.csv")
    selection = {"product_limit": 50, "runs": 10, "days": 28}
    for change, name in (
        ({"demand_change": 0.2}, "Demand +20%"), ({"service_level": 0.99}, "Service level 99%"),
        ({"holding_rate": 0.5}, "Holding cost doubled"), ({"lead_time_days": 14}, "Lead time 14 days, planned")):
        response = client.post(f"{API}/simulation/run", json={**selection, **change})
        assert response.status_code == 200, response.text
        body = response.json()["data"]
        assert len(body["product_ids"]) == SALES["product_id"].nunique()
        for case, scenario in (("base", "Base"), ("changed", name)):
            source = saved[saved["scenario"] == scenario]
            assert_rows_match(body[case]["results"], source, [
                "fill_rate", "stockout_days", "average_stock", "orders", "holding_cost", "ordering_cost",
                "lost_margin", "total_cost", "fill_rate_low", "total_cost_high"], ["policy"])


def test_simulator_selection_and_budget(client):
    url = f"{API}/simulation/run"
    chosen = client.post(url, json={"product_ids": ["P05", "P01"], "order_budget": 0}).json()["data"]
    assert chosen["product_ids"] == ["P01", "P05"]
    assert chosen["changed"]["inputs"]["order_budget"] == 0
    assert all(row["orders"] == 0 for row in chosen["changed"]["results"])
    assert any(row["orders"] > 0 for row in chosen["base"]["results"])
    top = client.post(url, json={"category": "C1", "product_limit": 1}).json()["data"]
    assert top["product_ids"] == ["P05"]  # The best seller of the category.
    assert client.post(url, json={"product_ids": ["P01", "NOPE"]}).status_code == 404
    assert client.post(url, json={"category": "NOPE"}).status_code == 404


def test_busy_simulator_and_later_recovery(client, monkeypatch):
    limit = client.app.state.simulations
    assert limit.acquire()
    monkeypatch.setattr(type(limit), "acquire", lambda self, timeout=None: False)
    response = client.post(f"{API}/simulation/run", json={})
    assert response.status_code == 503 and response.headers["Retry-After"]
    monkeypatch.undo()
    limit.release()
    assert client.post(f"{API}/simulation/run", json={}).status_code == 200


def test_simulations_per_minute_are_limited(settings, loaded):
    url = f"{API}/simulation/run"
    with TestClient(create_app(replace(settings, simulations_per_minute=2))) as client:
        assert client.post(url, json={}).status_code == 200
        assert client.post(url, json={"runs": 0}).status_code == 422  # Counted as well.
        refused = client.post(url, json={}, headers={"X-Forwarded-For": "203.0.113.9"})
        assert refused.status_code == 429 and refused.json()["error"]["code"] == "too_many_requests"
        assert 1 <= int(refused.headers["Retry-After"]) <= 60
        assert client.get(f"{API}/scenarios").status_code == 200


def test_request_limit_by_address_and_time():
    limit = RequestLimit(2)
    for now in (0, 30):
        limit.check("a", now)
    with pytest.raises(TooMany) as refused:
        limit.check("a", 50)
    assert refused.value.wait == 10
    limit.check("b", 50)
    limit.check("a", 60)  # The first request is a minute old.
    limit.check("c", 1_000)
    assert set(limit._times) == {"c"}


# Failures


def test_api_loads_no_training_or_chart_libraries():
    """The small image and its memory limit depend on this."""
    heavy = ("torch", "sklearn", "scipy", "statsmodels", "lightgbm", "xgboost", "plotly", "alembic", "mlflow",
             "prefect", "streamlit")
    code = f"import sys, demandiq.api.app; print([name for name in {heavy} if name in sys.modules])"
    found = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "[]"


def test_pipeline_loads_only_new_results(private, loaded, engine):
    assert loaded_version(private)
    assert pipeline.load_results(private) == "run"
    version = loaded_version(private)
    assert pipeline.load_results(private) == "skip" and loaded_version(private) == version
    path = private.reports_dir / "instacart/baskets/pairs.csv"
    pd.read_csv(path).iloc[:-1].to_csv(path, index=False)
    assert pipeline.load_results(private) == "run" and loaded_version(private) != version
    load.load_database(private)  # Somebody else loaded, so the record is no longer true.
    assert pipeline.load_results(private) == "run"


SECRETS = ("hunter2", "someone", "127.0.0.1", "SELECT", "psycopg", "sqlalchemy", "Traceback")


def test_no_database_gives_503_without_details(settings, monkeypatch, capsys):
    away = replace(settings, database_url="postgresql+psycopg://someone:hunter2@127.0.0.1:1/x_test")
    with TestClient(create_app(away)) as client:
        assert get(client, "/live") == {"status": "ok"}  # A restart would not help.
        for path in ("/health", "/products", "/overview", "/customers"):
            response = client.get(API + path)
            assert response.status_code == 503 and response.headers["Retry-After"]
            assert response.json()["error"]["message"] == "The database is not available"
            assert not any(secret in response.text for secret in SECRETS)
        # Without a query, input is still checked and the documentation still opens.
        assert client.get("/docs").status_code == 200
    log = capsys.readouterr().err
    assert "The database is not available" in log and "GET /api/v1/health 503" in log
    assert not any(secret in log for secret in ("hunter2", "someone", "127.0.0.1", "SELECT"))


def test_connections_lost_while_running_are_replaced(client, engine):
    with client.app.state.engine.connect() as connection:
        process = connection.scalar(text("SELECT pg_backend_pid()"))
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT pg_terminate_backend(:process)"), {"process": process})
    assert get(client, "/health")["status"] == "ok"


def test_unexpected_errors_have_no_details(client, monkeypatch):
    monkeypatch.setattr(client.app.state.past_errors, "get", lambda *args: 1 / 0)
    response = client.post(f"{API}/simulation/run", json={})
    monkeypatch.undo()
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_error", "message": "The request failed. It has been logged", "problems": []}
    assert client.post(f"{API}/simulation/run", json={}).status_code == 200


def test_the_api_cannot_write(client, engine):
    from demandiq.api.database import get_session

    class Request:
        app = client.app

    sessions = get_session(Request)
    with pytest.raises(DBAPIError, match="read-only"):
        next(sessions).execute(text("DELETE FROM products"))
    sessions.close()


def test_only_listed_websites_may_call(client):
    allowed = client.get(f"{API}/health", headers={"Origin": "http://localhost:8501"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:8501"
    other = client.get(f"{API}/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    asked = client.options(f"{API}/simulation/run", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert asked.status_code == 400


def test_empty_and_unprepared_databases_give_503(client, settings, engine):
    """Last, because it removes the loaded results; it puts them back."""
    require_test_database(engine)
    try:
        with engine.begin() as connection:
            connection.execute(text("TRUNCATE " + ", ".join(m.Base.metadata.tables)))
        for path in ("/health", "/products", "/datasets", "/baskets", "/customers"):
            assert get(client, path, 503)["error"]["message"] == "No results are loaded yet"
        migrate(engine, "base")
        assert get(client, "/products", 503)["error"]["message"] == "The database has not been prepared"
    finally:
        load.load_database(settings)
    assert get(client, "/health")["status"] == "ok"


def test_routes_are_documented_with_known_tags():
    known = {tag["name"] for tag in routes.TAGS}
    assert {tag for route in routes.router.routes for tag in route.tags} == known
