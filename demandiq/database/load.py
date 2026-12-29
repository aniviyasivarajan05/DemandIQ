"""Load the saved results into PostgreSQL, replacing what an earlier load left.

Everything is read and checked first. One transaction then empties the tables, copies the rows and
compares them with the source files, so a failed load changes nothing and the API never sees half
of one. Running it twice gives the same tables.

Product sales are limited to the last 180 days, and older sales are stored as daily totals. Files
are read by column and period, so the raw rows are never loaded.
"""

import datetime as dt
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from sqlalchemy import Engine, func, insert, select, text
from sqlalchemy.exc import SQLAlchemyError

from demandiq.config import Assumptions, Settings
from demandiq.database import models as m
from demandiq.database.engine import LOAD_LOCK, database_url, make_engine, migrate, reason
from demandiq.errors import DatabaseError, DatasetError, ReconciliationError
from demandiq.evaluation.backtest import is_finished, load_settings_used
from demandiq.forecasting.quantiles import NAMES
from demandiq.ingestion.analyses import supported_analyses
from demandiq.storage import processed_path

logger = logging.getLogger(__name__)

PRODUCT_SALES_DAYS = 180
SUMMARY_METRICS = ("mae", "rmse", "wape", "mase", "rmsse", "weighted_rmsse", "bias_share")
# Name: title, meaning of one row.
SOURCES = {
    "m5": ("M5 Forecasting - Accuracy", "Units of a product sold on a day"),
    "favorita": ("Store Sales - Favorita", "Units of a product family sold in a store on a day"),
    "rossmann": ("Rossmann Store Sales", "Revenue of a store on a day"),
    "online_retail_ii": ("Online Retail II", "An invoice line"),
    "instacart": ("Instacart Market Basket Analysis", "An order"),
}


@dataclass
class Table:
    """Rows for one table, and the number of rows that the source files say there must be."""

    model: type[m.Base]
    rows: pd.DataFrame
    expected: int


@dataclass
class Content:
    tables: list[Table] = field(default_factory=list)
    totals: list[tuple] = field(default_factory=list)  # Name, query and the total of the source.

    def add(self, model: type[m.Base], rows: pd.DataFrame, expected: int) -> None:
        self.tables.append(Table(model, rows, int(expected)))


def load_database(settings: Settings) -> dict:
    """Create or update the tables and load everything; return row counts, size and seconds."""
    started = time.perf_counter()
    engine = make_engine(database_url(settings))
    try:
        content = collect(settings)
        logger.info("Read the saved results in %.1f seconds", time.perf_counter() - started)
        migrate(engine)
        counts = write(engine, content)
        with engine.connect() as connection:
            size = connection.scalar(text("SELECT pg_database_size(current_database())"))
    except (SQLAlchemyError, psycopg.Error) as exc:
        raise DatabaseError(f"The database refused the load ({reason(exc)}). Nothing was changed") from None
    finally:
        engine.dispose()
    return {"rows": counts, "bytes": size, "seconds": time.perf_counter() - started}



def loaded_version(settings: Settings) -> str | None:
    """The time of the last load, which identifies the version of the results. None without one."""
    engine = make_engine(database_url(settings))
    try:
        with engine.connect() as connection:
            if connection.scalar(select(func.to_regclass(m.LoadRecord.__tablename__))) is None:
                return None
            found = connection.scalar(select(func.max(m.LoadRecord.loaded_at)))
            return found.isoformat() if found else None
    except SQLAlchemyError as exc:
        raise DatabaseError(f"The database is not available ({reason(exc)})") from None
    finally:
        engine.dispose()


# Reading


def collect(settings: Settings) -> Content:
    content = Content()
    datasets, first_key = [], 1
    for store in settings.m5_stores:
        datasets.append(describe(settings, f"m5_{store}", "m5", store))
        first_key = collect_store(content, settings, store, first_key)
    for name in list(SOURCES)[1:]:
        datasets.append(describe(settings, name, name, None))
    content.add(m.Dataset, pd.DataFrame(datasets), len(settings.m5_stores) + len(SOURCES) - 1)
    collect_market(content, settings)
    number_rows(content)
    # Parents before children.
    order = {table.name: position for position, table in enumerate(m.Base.metadata.sorted_tables)}
    content.tables.sort(key=lambda table: order[table.model.__tablename__])
    return content


def read_result(path: Path, command: str, **options) -> pd.DataFrame:
    if not path.is_file():
        raise DatasetError(f"Saved results not found: {path}. Run `python -m demandiq {command}` first")
    try:
        if path.suffix == ".parquet":
            return pd.read_parquet(path, **options)
        return pd.read_csv(path, **options)
    except (OSError, ValueError) as exc:
        raise DatasetError(f"Cannot read {path}: {exc}") from exc


def describe(settings: Settings, name: str, source: str, store: str | None) -> dict:
    command = "ingest-m5" if store else f"ingest --dataset {source}"
    path = settings.processed_dir / f"{name}_quality.json"
    if not path.is_file():
        raise DatasetError(f"Quality report not found: {path}. Run `python -m demandiq {command}` first")
    report = json.loads(path.read_text(encoding="utf-8"))
    title, meaning = SOURCES[source]
    return {
        "name": name, "title": title, "store_id": store, "row_meaning": meaning,
        "source_rows": report["rows"], "stores": report["stores"], "products": report["products"],
        "first_date": as_date(report["first_date"]), "last_date": as_date(report["last_date"]),
        "passed_checks": report["passed"], "analyses": list(supported_analyses(source))}


def as_date(value) -> dt.date | None:
    return None if pd.isna(value) else pd.Timestamp(value).date()


def collect_store(content: Content, settings: Settings, store: str, first_key: int) -> int:
    """Add everything about one M5 store; return the next free product key."""
    name = f"m5_{store}"
    inventory_dir = settings.inventory_dir / name
    inventory = read_result(inventory_dir / "products.csv", "inventory")
    products = inventory[["product_id", "department", "category", "abc", "xyz", "volume", "price"]].assign(
        key=range(first_key, first_key + len(inventory)), dataset=name, store_id=store,
        revenue_52_weeks=inventory["revenue"], units_52_weeks=inventory["units"])
    content.add(m.Product, products, len(inventory))
    keys = products.set_index("product_id")["key"]
    if not keys.index.is_unique:
        raise ReconciliationError(f"{inventory_dir / 'products.csv'} repeats a product")

    collect_sales(content, settings, store, keys)
    run = collect_models(content, settings, store)
    collect_forecasts(content, settings, store, keys, run)
    collect_inventory(content, inventory_dir, store, keys, inventory)
    collect_simulations(content, inventory_dir, store)
    collect_prices(content, settings.reports_dir / name / "elasticity", store, keys)
    return first_key + len(inventory)


def with_keys(rows: pd.DataFrame, keys: pd.Series, source: str) -> pd.DataFrame:
    """Replace product_id by the key of the product. Every product must be known."""
    found = rows["product_id"].astype(str).map(keys)
    if found.isna().any():
        unknown = rows.loc[found.isna(), "product_id"].iloc[0]
        raise ReconciliationError(
            f"{source} contains product {unknown}, which is not in the inventory results. Run "
            "`python -m demandiq inventory` again")
    return rows.assign(product=found.astype("int64")).drop(columns="product_id")


def collect_sales(content: Content, settings: Settings, store: str, keys: pd.Series) -> None:
    path = processed_path(settings, f"m5_{store}")
    if not path.is_file():
        raise DatasetError(f"Processed data not found: {path}. Run `python -m demandiq ingest-m5` first")
    columns = ["date", "department", "category", "units_sold", "price", "is_listed"]
    sales = pq.read_table(path, columns=columns).to_pandas(categories=["department", "category"])
    listed = sales[sales["is_listed"].astype(bool)]
    listed = listed.assign(revenue=listed["units_sold"] * listed["price"])
    last = sales["date"].max()
    del sales
    daily = listed.groupby(["date", "department", "category"], observed=True).agg(
        units=("units_sold", "sum"), revenue=("revenue", "sum"),
        products_on_sale=("units_sold", "size")).reset_index()
    check_daily(daily, read_result(
        settings.reports_dir / f"m5_{store}" / "daily.csv", "explore", parse_dates=["date"]))
    days = listed.groupby("department", observed=True)["date"].nunique().sum()
    del listed
    content.add(m.DailyTotal, daily.assign(store_id=store), days)
    content.totals.append((
        "units in daily totals",
        select(func.sum(m.DailyTotal.units)).where(m.DailyTotal.store_id == store), daily["units"].sum()))

    start = last - pd.Timedelta(days=PRODUCT_SALES_DAYS)
    recent = read_result(
        path, "ingest-m5", columns=["date", "product_id", "units_sold", "price", "is_listed"],
        filters=[("date", ">", start)])
    recent = recent[recent["is_listed"].astype(bool)]
    if (recent["units_sold"] % 1 != 0).any():
        raise ReconciliationError(f"{path} has fractional units")
    # Counted again by another reader.
    condition = (pc.field("date") > pc.scalar(start.to_pydatetime())) & pc.field("is_listed")
    rows = ds.dataset(path).count_rows(filter=condition)
    recent = with_keys(recent, keys, str(path)).rename(columns={"units_sold": "units"})
    content.add(m.ProductSales, recent, rows)
    content.totals.append((
        "units in product sales",
        select(func.sum(m.ProductSales.units)).join(m.Product).where(m.Product.store_id == store),
        daily.loc[daily["date"] > start, "units"].sum()))


def check_daily(daily: pd.DataFrame, saved: pd.DataFrame) -> None:
    """The totals by department must add up to the saved totals of the store."""
    found = daily.groupby("date")[["units", "revenue", "products_on_sale"]].sum()
    saved = saved.set_index("date")[["units", "revenue", "listed_products"]]
    if not found.index.equals(saved.index) or not np.allclose(
            found.to_numpy("float64"), saved.to_numpy("float64"), rtol=1e-9):
        raise ReconciliationError(
            "Daily sales do not match the saved daily totals. Run `python -m demandiq explore` again")


def collect_models(content: Content, settings: Settings, store: str) -> tuple[str, int]:
    """Add the runs and their metrics; return the store and number of the forecast after the data."""
    folder = settings.backtests_dir / f"m5_{store}"
    windows = read_result(folder / "lstm" / "metrics_by_window.csv", "backtest-lstm")
    test = read_result(folder / "holdout" / "metrics.csv", "evaluate-holdout")
    groups = read_result(folder / "holdout" / "metrics_by_group.csv", "evaluate-holdout")
    future = load_record(settings, store)
    _, tuning = load_settings_used(settings, f"m5_{store}")
    horizon, day = pd.Timedelta(days=future["horizon"]), pd.Timedelta(days=1)

    start = pd.to_datetime(windows["window"])
    backtest = windows.assign(
        evaluation="backtest", start_date=start, used_for_tuning=windows["window"] == tuning)
    test_start = pd.Timestamp(future["error_windows"][-1])
    final = test.assign(
        evaluation="final test", scope="all_products", start_date=test_start, used_for_tuning=False)
    after = pd.DataFrame([{
        "evaluation": "after the data", "model": future["model"], "scope": "all_products",
        "start_date": pd.Timestamp(future["start"]), "used_for_tuning": False}])
    runs = pd.concat([backtest, final, after], ignore_index=True)
    runs = runs.assign(
        store_id=store, origin=runs["start_date"] - day, end_date=runs["start_date"] + horizon - day,
        id=runs.index.to_numpy())
    content.add(m.ModelRun, runs, len(windows) + len(test) + 1)

    overall = runs[runs["evaluation"] != "after the data"].assign(grouping="overall", group_name="all")
    overall = overall.rename(columns={"id": "run"})
    tests = runs[runs["evaluation"] == "final test"].set_index("model")["id"]
    detail = groups.rename(columns={"group": "group_name"}).assign(run=groups["model"].map(tests))
    content.add(m.ModelMetric, pd.concat([overall, detail], ignore_index=True).assign(store_id=store),
                len(windows) + len(test) + len(groups))

    summary = read_result(folder / "lstm" / "summary.csv", "backtest-lstm")
    content.add(m.ModelSummary, summary.assign(store_id=store), len(summary))
    coverage = read_result(folder / "holdout" / "interval_comparison.csv", "evaluate-holdout")
    coverage = coverage.rename(columns={"group": "group_name"}).assign(store_id=store)
    content.add(m.IntervalCoverage, coverage, len(coverage))
    return store, int(runs["id"].iloc[-1])


def load_record(settings: Settings, store: str) -> dict:
    """The record of the forecast after the data, whose files must be complete and unchanged."""
    folder = settings.forecasts_dir / f"m5_{store}" / "future"
    path = folder / "window.json"
    if not path.is_file():
        raise DatasetError(f"Saved forecast not found: {path}. Run `python -m demandiq inventory` first")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not is_finished(folder, record.get("fingerprint")):
        raise ReconciliationError(
            f"The forecast in {folder} is incomplete or was changed. Run `python -m demandiq inventory` again")
    return record


def collect_forecasts(
    content: Content, settings: Settings, store: str, keys: pd.Series, run: tuple[str, int]
) -> None:
    folder = settings.forecasts_dir / f"m5_{store}" / "future"
    parts, expected = [], 0
    for kind, days in (("daily", "day"), ("total", "days")):
        path = folder / f"{kind}_quantiles.parquet"
        rows = read_result(path, "inventory")
        rows = rows[["product_id", "last_date", "forecast", *NAMES]].assign(kind=kind, days=rows[days])
        parts.append(with_keys(rows, keys, str(path)).rename(columns={"last_date": "date"}))
        expected += pq.read_metadata(path).num_rows
        content.totals.append((
            f"units in {kind} forecasts",
            select(func.sum(m.Forecast.forecast)).join(m.Product).where(
                m.Product.store_id == store, m.Forecast.kind == kind), rows["forecast"].sum()))
    content.add(m.Forecast, pd.concat(parts, ignore_index=True).assign(run=run[1], store_id=store), expected)

    path = folder / "past_totals.parquet"
    past = read_result(path, "inventory").sort_values(["product_id", "window", "days"])
    horizon = past["days"].max()
    grouped = past.groupby(["product_id", "window"], sort=False)
    packed = grouped.agg(category=("category", "first"), volume=("volume", "first"),
                         forecast=("forecast", list), units=("units_sold", list)).reset_index()
    if len(past) != len(packed) * horizon:
        raise ReconciliationError(f"{path} does not have {horizon} days for every product and period")
    packed = with_keys(packed, keys, str(path)).assign(start_date=pd.to_datetime(packed["window"]))
    content.add(m.PastTotals, packed, pq.read_metadata(path).num_rows / horizon)


def collect_inventory(
    content: Content, folder: Path, store: str, keys: pd.Series, inventory: pd.DataFrame
) -> None:
    content.add(m.InventoryItem, with_keys(inventory, keys, "inventory"), len(inventory))
    orders_dir = folder / "recommendations"
    orders = read_result(orders_dir / "recommendations.csv", "recommend")
    single = read_result(orders_dir / "newsvendor.csv", "recommend")
    # Both files must come from the same stock, forecast and assumptions.
    shared = ["on_hand", "on_order", "reorder_point_units", *(
        name for name in inventory if name.startswith("assumed_") and name in orders)]
    left, right = (table.set_index("product_id")[shared].sort_index() for table in (inventory, orders))
    if not left.index.equals(right.index) or not np.allclose(
            left.to_numpy("float64"), right.to_numpy("float64"), equal_nan=True):
        raise ReconciliationError(
            "The recommendations were made with other stock, forecasts or assumptions than the inventory "
            "results. Run `python -m demandiq inventory`, `recommend`, `simulate` and `scenarios` again")
    merged = orders.merge(
        single[["product_id", "units", "critical_ratio"]].rename(columns={
            "units": "single_period_units", "critical_ratio": "single_period_probability"}),
        on="product_id", validate="one_to_one")
    content.add(m.Recommendation, with_keys(merged, keys, "recommendations"), len(orders))
    content.totals.append((
        "units to order",
        select(func.sum(m.Recommendation.order_units)).join(m.Product).where(m.Product.store_id == store),
        orders["order_units"].sum()))

    # The tables follow the order of the fields of Assumptions.
    table = read_result(orders_dir / "assumptions.csv", "recommend")
    names = list(asdict(Assumptions()))
    if len(table) != len(names):
        raise ReconciliationError(f"{orders_dir / 'assumptions.csv'} does not list {len(names)} assumptions")
    used = orders[[f"assumed_{name}" for name in names]].iloc[0].to_numpy("float64")
    if not np.allclose(table["value"].to_numpy("float64"), used, equal_nan=True):
        raise ReconciliationError("The saved assumptions do not match the recommendations")
    for part in ("simulation", "scenarios"):
        other = read_result(folder / part / "assumptions.csv", "simulate" if part == "simulation" else part)
        if not np.allclose(other["value"].to_numpy("float64"), used, equal_nan=True):
            raise ReconciliationError(
                f"The {part} results use other assumptions than the recommendations. Run the commands again")
    content.add(m.Assumption, table.rename(columns={"assumption": "label", "value": "amount"}).assign(
        name=names, store_id=store, position=range(len(table))), len(table))


def collect_simulations(content: Content, folder: Path, store: str) -> None:
    def read(name):
        return read_result(folder / "simulation" / f"{name}.csv", "simulate")

    comparison, category, tradeoff = read("comparison"), read("by_category"), read("tradeoff")
    pauses, periods = read("replay_pauses"), read("replay_periods")
    replayed = tradeoff["demand"].iloc[-1]
    parts = [
        comparison.assign(part="comparison", setting="all"),
        category.assign(part="by category", setting=category["category"]),
        tradeoff.assign(part="trade-off"),
        pauses.assign(part="replay by sales pattern", setting=pauses["products"], demand=replayed)]
    policies = [name.removesuffix(": fill rate") for name in periods if name.endswith(": fill rate")]
    for policy in policies:
        parts.append(pd.DataFrame({
            "part": "replay by window", "demand": replayed, "policy": policy, "setting": periods["window"],
            "fill_rate": periods[f"{policy}: fill rate"],
            "average_stock": periods[f"{policy}: average stock"]}))
    content.add(m.SimulationResult, pd.concat(parts, ignore_index=True).assign(store_id=store), sum(
        map(len, (comparison, category, tradeoff, pauses))) + len(policies) * len(periods))
    difference = read("difference")
    content.add(m.SimulationDifference, difference.rename(columns={"range": "range_meaning"}).assign(
        store_id=store), len(difference))
    scenarios = read_result(folder / "scenarios" / "scenarios.csv", "scenarios")
    content.add(m.ScenarioResult, scenarios.assign(
        store_id=store, position=range(len(scenarios))), len(scenarios))


def collect_prices(content: Content, folder: Path, store: str, keys: pd.Series) -> None:
    command = "elasticity --dataset m5"
    products = read_result(folder / "products.csv", command)
    content.add(m.ProductPrice, with_keys(products, keys, "elasticity"), len(products))
    departments = read_result(folder / "departments.csv", command)
    content.add(m.DepartmentPrice, departments.assign(store_id=store), len(departments))


def collect_market(content: Content, settings: Settings) -> None:
    reports = settings.reports_dir
    families = read_result(reports / "favorita/promotions/families.csv", "promotions --dataset favorita")
    revenue = read_result(
        reports / "rossmann/promotions/revenue.csv", "promotion-revenue --dataset rossmann")
    promotions = pd.concat([
        families.rename(columns={"family": "group_name"}).assign(
            dataset="favorita", grouping="Family", outcome="units", position=range(len(families))),
        revenue.rename(columns={
            "group": "group_name", "open_days": "store_days", "promotion_days": "promoted_store_days",
            "revenue_without": "mean_without", "revenue_with": "mean_with"}).assign(
            dataset="rossmann", outcome="revenue", position=range(len(revenue)),
            status=np.where(revenue["difference"].notna(), "estimated", "not enough data"))],
        ignore_index=True)
    content.add(m.PromotionResult, promotions, len(families) + len(revenue))

    retail, command = reports / "online_retail_ii", "segment-customers --dataset online_retail_ii"
    segments = read_result(retail / "segments/segments.csv", command)
    clusters = read_result(retail / "segments/clusters.csv", command)
    groups = pd.concat([
        segments.rename(columns={"segment": "name"}).assign(kind="segment", position=range(len(segments))),
        clusters.rename(columns={"cluster": "name"}).assign(kind="cluster", position=range(len(clusters)))],
        ignore_index=True)
    content.add(m.CustomerGroup, groups.assign(dataset="online_retail_ii"), len(segments) + len(clusters))

    command = "retention --dataset online_retail_ii"
    cohorts = read_result(retail / "retention/cohorts.csv", command)
    parts = [cohorts]
    for label, file in (("all", "average"), ("all but the first", "average_without_first_cohort")):
        path = retail / "retention" / f"{file}.csv"
        if file == "average" or path.is_file():  # The second needs more than one cohort.
            parts.append(read_result(path, command).assign(cohort=label, is_complete=True))
    content.add(m.CustomerRetention, pd.concat(parts, ignore_index=True).assign(
        dataset="online_retail_ii"), sum(map(len, parts)))

    pairs = read_result(reports / "instacart/baskets/pairs.csv", "baskets --dataset instacart")
    content.add(m.ProductPair, pairs.rename(columns={"check": "check_result"}).assign(
        dataset="instacart"), len(pairs))


def number_rows(content: Content) -> None:
    """Make the numbers of runs, metrics and simulation rows unique over all stores."""
    runs = [table for table in content.tables if table.model is m.ModelRun]
    offsets, start = {}, 1
    for table in runs:
        offsets[table.rows["store_id"].iloc[0]] = start
        table.rows["id"] += start
        start += len(table.rows)
    for table in content.tables:
        if table.model in (m.ModelMetric, m.Forecast):
            table.rows["run"] += offsets[table.rows["store_id"].iloc[0]]
    for model in (m.ModelMetric, m.SimulationResult):
        start = 1
        for table in (table for table in content.tables if table.model is model):
            table.rows["id"] = range(start, start + len(table.rows))
            start += len(table.rows)


# Writing


def write(engine: Engine, content: Content) -> dict[str, int]:
    """Replace the contents of all tables in one transaction; return the row counts."""
    expected = {}
    for table in content.tables:
        name = table.model.__tablename__
        expected[name] = expected.get(name, 0) + table.expected
    with engine.begin() as connection:
        # Waits for running requests and for another load, but not for ever.
        connection.execute(text("SET LOCAL lock_timeout = '30s'"))
        connection.execute(select(func.pg_advisory_xact_lock(LOAD_LOCK)))
        names = ", ".join(table.name for table in m.Base.metadata.sorted_tables)
        # Unlike DELETE, this leaves no dead rows, so repeated loads do not make the database grow.
        connection.execute(text(f"TRUNCATE {names}"))
        for table in content.tables:
            copy(connection, table)
        counts = {name: connection.scalar(select(func.count()).select_from(
            m.Base.metadata.tables[name])) for name in expected}
        for name, count in counts.items():
            if count != expected[name]:
                raise ReconciliationError(
                    f"Table {name} has {count:,} rows, but its source has {expected[name]:,}. "
                    "Nothing was changed")
        for name, query, total in content.totals:
            found = float(connection.scalar(query) or 0)
            if not np.isclose(found, float(total), rtol=1e-9, atol=1e-6):
                raise ReconciliationError(
                    f"The {name} are {found:,.2f}, but {total:,.2f} in the source. Nothing was changed")
        connection.execute(insert(m.LoadRecord).values(
            loaded_at=func.clock_timestamp(), row_counts=counts))
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        connection.execute(text("ANALYZE"))
    logger.info("Loaded %d tables with %d rows", len(counts), sum(counts.values()))
    return counts


def copy(connection, table: Table) -> None:
    """Copy the rows with COPY, which is far faster than INSERT."""
    columns = [column for column in table.model.__table__.columns if column.name in table.rows]
    missing = [column.name for column in table.model.__table__.columns
               if column.name not in table.rows and not column.nullable]
    if missing:
        raise ReconciliationError(
            f"The source of {table.model.__tablename__} lacks {', '.join(missing)}")
    values = [plain(table.rows[column.name], column) for column in columns]
    names = ", ".join(f'"{column.name}"' for column in columns)
    cursor = connection.connection.cursor()
    with cursor.copy(f'COPY "{table.model.__tablename__}" ({names}) FROM STDIN') as output:
        for row in zip(*values):
            output.write_row(row)


def plain(values: pd.Series, column) -> list:
    """Python values of the column's type. Missing and infinite numbers become NULL."""
    kind = column.type.python_type
    if kind is list or column.name == "analyses":
        return values.tolist()
    if kind is dt.date:
        dates = pd.to_datetime(values)
        return dates.dt.date.astype(object).where(dates.notna(), None).tolist()
    if kind is float:
        numbers = values.astype("float64")
        return numbers.astype(object).where(np.isfinite(numbers), None).tolist()
    if kind is int and (values.dropna() % 1 != 0).any():
        raise ReconciliationError(f"{column} must have whole numbers")
    return [None if missing else kind(value) for value, missing in zip(values, values.isna())]
