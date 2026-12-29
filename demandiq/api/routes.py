"""The endpoints, all below /api/v1."""

import datetime as dt
import time
from dataclasses import replace
from typing import Annotated, Literal

import pandas as pd
from fastapi import APIRouter, Depends, Path, Query, Request
from sqlalchemy import Select, func, literal, or_, select
from sqlalchemy.orm import Session

from demandiq import __version__
from demandiq.analytics.notes import GROCERY_NOTE, PRICE_NOTE, PROMOTION_NOTE, RETAIL_NOTE
from demandiq.analytics.pricing import price_what_if
from demandiq.api import schemas as s
from demandiq.api.database import (
    NotFound, Refused, Store, Unavailable, fetch, get_session, loaded_at, paged, read_assumptions,
    reply, rows_of, simulator_inputs,
)
from demandiq.config import Assumptions
from demandiq.database import models as m
from demandiq.errors import DatasetError
from demandiq.inventory.pipeline import NOTE
from demandiq.inventory.planning import ASSUMED, MODEL_CASE, PROPOSED
from demandiq.inventory.simulator import simulate_selection

TAGS = [
    {"name": "status", "description": "Health and datasets"},
    {"name": "sales", "description": "Overview, products and past sales of an M5 store"},
    {"name": "forecasts", "description": "Forecasts with quantiles, and how accurate the models are"},
    {"name": "inventory", "description": "Stock figures, orders, simulations and scenarios"},
    {"name": "prices and promotions", "description": "Associations between prices, promotions and sales"},
    {"name": "customers and baskets", "description": "Customer groups and products bought together"},
]
FAILURES = {
    404: {"model": s.ErrorReply, "description": "It does not exist"},
    422: {"model": s.ErrorReply, "description": "The input is not valid"},
    503: {"model": s.ErrorReply, "description": "The database or its data is not available"},
}
SIMULATED_STOCK = "SIMULATED STOCK, not real: stock on hand and on order was made up."
FORECAST_NOTE = (
    "Quantiles are for one product and one period. Never add up daily quantiles; use the totals instead. "
    "Events and prices of the forecast days were known to the model.")
SUM_NOTE = "Sums of expected units. Quantiles cannot be added up, so none are given."
METRIC_NOTE = (
    "Errors of forecasts against recorded sales of one store. RMSSE counts every product equally; WAPE and "
    "the weighted RMSSE give more weight to products that sell more.")
TEST_NOTE = (
    "The final test period was used once, after all choices were made. It must not be used to choose or tune "
    "a model.")
SIMULATOR_NOTE = (
    "Only the selected products are simulated, so the figures are not those of the whole store. The budget is "
    "for the selected products as well. Demand is built around the forecast, which favours the proposed policy.")
SALES_NOTE = "Sales are not demand: a product that was out of stock could not be sold."
KEPT_NOTE = "Sales of single products are stored for the last 180 days only."

router = APIRouter(responses=FAILURES)
Database = Annotated[Session, Depends(get_session)]
# Control characters are refused: PostgreSQL cannot store some of them.
Text = Annotated[str, Query(min_length=1, max_length=60, pattern=r"^[^\x00-\x1f\x7f]+$")]
ProductId = Annotated[str, Path(min_length=1, max_length=60, pattern=r"^[^\x00-\x1f\x7f]+$")]
PageNumber = Annotated[int, Query(ge=1, le=100_000)]
PageSize = Annotated[int, Query(ge=1, le=s.MAX_PAGE_SIZE)]
Order = Annotated[Literal["asc", "desc"], Query(description="Sorting direction")]
Group = Annotated[Literal["store", "category", "department"], Query(description="How to add up")]


def get_store(
    session: Database,
    store: Annotated[Text | None, Query(description="Store; the first one if left out")] = None,
) -> Store:
    return Store(session, store)


ChosenStore = Annotated[Store, Depends(get_store)]


class ProductFilters:
    """Filters that every list of products accepts."""

    def __init__(
        self,
        search: Annotated[Text | None, Query(description="Part of the product ID")] = None,
        category: Text | None = None, department: Text | None = None,
        abc: Literal["A", "B", "C"] | None = None,
        xyz: Annotated[Text | None, Query(description="X, Y, Z, New or No sales")] = None,
    ):
        self.search = search
        self.equal = {"category": category, "department": department, "abc": abc, "xyz": xyz}

    def apply(self, query: Select, store: Store) -> Select:
        query = query.where(m.Product.store_id == store.id)
        if self.search:
            query = query.where(m.Product.product_id.icontains(self.search, autoescape=True))
        for name, wanted in self.equal.items():
            if wanted is not None:
                query = query.where(getattr(m.Product, name) == wanted)
        return query


Filters = Annotated[ProductFilters, Depends()]


def ordered(query: Select, column, order: str, *unique) -> Select:
    """Sort with empty values last; the unique columns keep pages from overlapping."""
    column = column.desc() if order == "desc" else column.asc()
    return query.order_by(column.nulls_last(), *unique)


def stock_notes(store: Store) -> list[str]:
    return [SIMULATED_STOCK] if store.simulated else []


def default_model(session: Session, store: Store) -> m.ModelRun:
    return session.scalars(select(m.ModelRun).where(
        m.ModelRun.store_id == store.id, m.ModelRun.evaluation == "after the data")).one()


# Status


@router.get("/live", tags=["status"], summary="Whether the API itself runs, without asking the database")
async def live() -> s.Live:
    """For process monitors: restarting the API does not help when the database is away."""
    return s.Live(status="ok")


@router.get("/health", tags=["status"], summary="Whether the API and its database work")
def health(session: Database) -> s.Health:
    return s.Health(status="ok", version=__version__, database="ok", data_loaded_at=loaded_at(session))


@router.get("/datasets", tags=["status"], summary="The datasets and what each one allows")
def datasets(session: Database) -> s.Reply[list[s.DatasetRow]]:
    loaded_at(session)
    return reply(
        list[s.DatasetRow], fetch(session, s.DatasetRow, lambda query: query.order_by(m.Dataset.name)),
        "The datasets are unrelated: products, stores and customers of one do not appear in another.")


@router.get("/datasets/{name}", tags=["status"], summary="One dataset")
def dataset(session: Database, name: ProductId) -> s.Reply[s.DatasetRow]:
    loaded_at(session)
    found = fetch(session, s.DatasetRow, lambda query: query.where(m.Dataset.name == name))
    if not found:
        raise NotFound(f"Dataset {name} does not exist")
    return reply(s.DatasetRow, found[0])


# Sales


@router.get("/overview", tags=["sales"], summary="Key figures of the store")
def overview(session: Database, store: ChosenStore) -> s.Reply[s.Overview]:
    totals, last = m.DailyTotal, store.dataset.last_date
    recent = totals.date > last - dt.timedelta(days=28)
    sales = session.execute(select(
        func.sum(totals.units), func.sum(totals.revenue), func.sum(totals.units).filter(recent),
        func.sum(totals.revenue).filter(recent)).where(totals.store_id == store.id)).one()
    run = default_model(session, store)
    forecast = session.scalar(
        select(func.sum(m.Forecast.forecast)).where(m.Forecast.run == run.id, m.Forecast.kind == "daily"))
    test = session.execute(
        select(m.ModelMetric.rmsse, m.ModelMetric.wape).join(m.ModelRun).where(
            m.ModelRun.store_id == store.id, m.ModelRun.evaluation == "final test",
            m.ModelRun.model == run.model, m.ModelMetric.grouping == "overall")).first()
    coverage = session.scalar(select(m.IntervalCoverage.coverage_90).where(
        m.IntervalCoverage.store_id == store.id, m.IntervalCoverage.kind == "daily",
        m.IntervalCoverage.grouping == "overall"))
    status = dict(session.execute(
        select(m.InventoryItem.status, func.count()).join(m.Product)
        .where(m.Product.store_id == store.id).group_by(m.InventoryItem.status)).all())
    orders = session.execute(
        select(func.count(), func.coalesce(func.sum(m.Recommendation.order_units), 0),
               func.coalesce(func.sum(m.Recommendation.order_cost), 0)).join(m.Product)
        .where(m.Product.store_id == store.id, m.Recommendation.decision == "order")).one()
    fill_rate = session.scalar(select(m.SimulationResult.fill_rate).where(
        m.SimulationResult.store_id == store.id, m.SimulationResult.part == "comparison",
        m.SimulationResult.demand == MODEL_CASE, m.SimulationResult.policy == PROPOSED))
    return reply(s.Overview, s.Overview(
        store_id=store.id, first_date=store.dataset.first_date, last_date=last,
        products=store.dataset.products, units=sales[0], revenue=sales[1], units_last_28_days=sales[2] or 0,
        revenue_last_28_days=sales[3] or 0, forecast_start=run.start_date, forecast_end=run.end_date,
        forecast_units=forecast, forecast_model=run.model, test_rmsse=test and test[0],
        test_wape=test and test[1], test_coverage_90=coverage, out_of_stock=status.get("out of stock", 0),
        at_or_below_reorder_point=status.get("at or below reorder point", 0),
        overstock=status.get("overstock", 0), orders_recommended=orders[0], order_units=orders[1],
        order_cost=orders[2], simulated_fill_rate=fill_rate),
        *stock_notes(store), ASSUMED, SALES_NOTE, simulated_stock=store.simulated)


@router.get("/products", tags=["sales"], summary="Search and filter products")
def products(
    session: Database, store: ChosenStore, filters: Filters,
    sort: Literal["product_id", "price", "revenue_52_weeks", "units_52_weeks"] = "product_id",
    order: Order = "asc", page: PageNumber = 1, page_size: PageSize = 50,
) -> s.Reply[list[s.ProductRow]]:
    query = filters.apply(select(*s.columns_of(s.ProductRow)), store)
    rows, info = paged(session, s.ProductRow, ordered(
        query, getattr(m.Product, sort), order, m.Product.product_id), page, page_size)
    return reply(list[s.ProductRow], rows, page=info)


@router.get("/products/{product_id}", tags=["sales"], summary="One product with its key results")
def product(session: Database, store: ChosenStore, product_id: ProductId) -> s.Reply[s.ProductDetail]:
    found = store.product(session, product_id)
    query = (
        select(*s.columns_of(s.ProductRow), m.InventoryItem.daily_demand, m.InventoryItem.status,
               m.Recommendation.decision, m.Recommendation.order_units,
               m.ProductPrice.status.label("elasticity_status"),
               select(func.sum(m.Forecast.forecast)).where(
                   m.Forecast.product == found.key, m.Forecast.kind == "daily"
               ).scalar_subquery().label("forecast_units"))
        .outerjoin(m.InventoryItem, m.InventoryItem.product == m.Product.key)
        .outerjoin(m.Recommendation, m.Recommendation.product == m.Product.key)
        .outerjoin(m.ProductPrice, m.ProductPrice.product == m.Product.key)
        .where(m.Product.key == found.key))
    return reply(s.ProductDetail, rows_of(session, s.ProductDetail, query)[0], *stock_notes(store),
                 simulated_stock=store.simulated)


@router.get("/products/{product_id}/sales", tags=["sales"], summary="Daily sales of one product")
def product_sales(
    session: Database, store: ChosenStore, product_id: ProductId,
    days: Annotated[int, Query(ge=1, le=180, description="Days up to the last day of the data")] = 180,
) -> s.Reply[list[s.SalesDay]]:
    found = store.product(session, product_id)
    start = store.dataset.last_date - dt.timedelta(days=days)
    rows = fetch(session, s.SalesDay, lambda query: query.where(
        m.ProductSales.product == found.key, m.ProductSales.date > start).order_by(m.ProductSales.date))
    return reply(list[s.SalesDay], rows, KEPT_NOTE, SALES_NOTE)


def grouped(table, group: str):
    """The column to add up by: a department, a category or the whole store."""
    return literal("store") if group == "store" else getattr(table, group)


@router.get("/sales", tags=["sales"], summary="Sales over time by store, category or department")
def sales(
    session: Database, store: ChosenStore, group_by: Group = "store",
    interval: Literal["day", "week", "month"] = "month",
    start: Annotated[dt.date | None, Query(description="First day; all by default")] = None,
    end: Annotated[dt.date | None, Query(description="Last day; all by default")] = None,
) -> s.Reply[list[s.SalesTotal]]:
    if start and end and start > end:
        raise Refused("start must not be after end")
    totals = m.DailyTotal
    period = totals.date if interval == "day" else func.date_trunc(interval, totals.date)
    period = func.date(period).label("period")
    group = grouped(totals, group_by).label("group")
    query = select(
        period, group, func.sum(totals.units).label("units"), func.sum(totals.revenue).label("revenue")
    ).where(totals.store_id == store.id)
    if start:
        query = query.where(totals.date >= start)
    if end:
        query = query.where(totals.date <= end)
    rows = rows_of(session, s.SalesTotal, query.group_by(period, group).order_by(period, group))
    return reply(
        list[s.SalesTotal], rows, SALES_NOTE,
        "Weeks begin on Monday. The first and last week or month may be incomplete.")


# Forecasts


@router.get("/forecasts", tags=["forecasts"], summary="Expected units of every product over some days")
def forecasts(
    session: Database, store: ChosenStore, filters: Filters,
    days: Annotated[int, Query(ge=1, le=28, description="Total over the first days")] = 28,
    sort: Literal["product_id", "forecast"] = "product_id", order: Order = "asc",
    page: PageNumber = 1, page_size: PageSize = 50,
) -> s.Reply[list[s.ForecastRow]]:
    query = select(*s.columns_of(s.ForecastRow)).join(
        m.Forecast, m.Forecast.product == m.Product.key).where(
        m.Forecast.kind == "total", m.Forecast.days == days)
    column = m.Forecast.forecast if sort == "forecast" else m.Product.product_id
    rows, info = paged(session, s.ForecastRow, ordered(
        filters.apply(query, store), column, order, m.Product.product_id), page, page_size)
    return reply(list[s.ForecastRow], rows, FORECAST_NOTE, page=info)


@router.get("/forecasts/totals", tags=["forecasts"], summary="Expected daily units by group")
def forecast_totals(
    session: Database, store: ChosenStore, group_by: Group = "store",
) -> s.Reply[list[s.ForecastTotal]]:
    group = grouped(m.Product, group_by).label("group")
    query = (
        select(m.Forecast.date, group, func.sum(m.Forecast.forecast).label("forecast"))
        .join(m.Product, m.Product.key == m.Forecast.product)
        .where(m.Product.store_id == store.id, m.Forecast.kind == "daily")
        .group_by(m.Forecast.date, group).order_by(m.Forecast.date, group))
    return reply(list[s.ForecastTotal], rows_of(session, s.ForecastTotal, query), SUM_NOTE)


@router.get("/forecasts/{product_id}", tags=["forecasts"], summary="Daily and total forecast of a product")
def product_forecast(
    session: Database, store: ChosenStore, product_id: ProductId
) -> s.Reply[s.ProductForecast]:
    found, run = store.product(session, product_id), default_model(session, store)
    rows = fetch(session, s.ForecastPoint, lambda query: query.where(
        m.Forecast.product == found.key).order_by(m.Forecast.kind, m.Forecast.days))
    return reply(s.ProductForecast, s.ProductForecast(
        product_id=found.product_id, model=run.model, origin=run.origin,
        daily=[row for row in rows if row.kind == "daily"],
        totals=[row for row in rows if row.kind == "total"]), FORECAST_NOTE)


def model_runs(session: Session, store: Store, evaluation: str, *conditions) -> list[s.RunRow]:
    return fetch(session, s.RunRow, lambda query: query.join(
        m.ModelMetric, m.ModelMetric.run == m.ModelRun.id).where(
        m.ModelRun.store_id == store.id, m.ModelRun.evaluation == evaluation, *conditions
    ).order_by(m.ModelRun.start_date, m.ModelMetric.id))


@router.get("/models/comparison", tags=["forecasts"], summary="All models over the backtest windows")
def model_comparison(
    session: Database, store: ChosenStore,
    scope: Annotated[Literal["all_products", "sample"], Query(
        description="The sample also has ETS and ARIMA, which are too slow for all products")] = "all_products",
) -> s.Reply[s.ModelComparison]:
    summary = fetch(session, s.SummaryRow, lambda query: query.where(
        m.ModelSummary.store_id == store.id, m.ModelSummary.scope == scope
    ).order_by(m.ModelSummary.windows, m.ModelSummary.rmsse_mean))
    windows = model_runs(session, store, "backtest", m.ModelRun.scope == scope)
    return reply(s.ModelComparison, s.ModelComparison(
        default_model=default_model(session, store).model, summary=summary, windows=windows), METRIC_NOTE,
        "Compare models with the rows `without tuning window`: settings were chosen on the other window.")


@router.get("/models/final-test", tags=["forecasts"], summary="Results of the final test period")
def final_test(session: Database, store: ChosenStore) -> s.Reply[s.FinalTest]:
    coverage = fetch(session, s.CoverageRow, lambda query: query.where(
        m.IntervalCoverage.store_id == store.id).order_by(
        m.IntervalCoverage.kind, m.IntervalCoverage.grouping, m.IntervalCoverage.group_name))
    return reply(s.FinalTest, s.FinalTest(
        default_model=default_model(session, store).model,
        results=model_runs(session, store, "final test"), coverage=coverage), TEST_NOTE, METRIC_NOTE)


# Inventory


@router.get("/inventory", tags=["inventory"], summary="Stock figures of every product")
def inventory(
    session: Database, store: ChosenStore, filters: Filters,
    status: Annotated[Text | None, Query(description="For example: out of stock")] = None,
    sort: Literal[
        "product_id", "stockout_risk_protection", "days_of_cover_on_hand", "overstock_value",
        "safety_stock"] = "product_id",
    order: Order = "asc", page: PageNumber = 1, page_size: PageSize = 50,
) -> s.Reply[list[s.InventoryRow]]:
    item = m.InventoryItem
    query = filters.apply(select(*s.columns_of(s.InventoryRow)).join(item, item.product == m.Product.key), store)
    if status:
        query = query.where(item.status == status)
    column = m.Product.product_id if sort == "product_id" else getattr(item, sort)
    rows, info = paged(
        session, s.InventoryRow, ordered(query, column, order, m.Product.product_id), page, page_size)
    return reply(list[s.InventoryRow], rows, *stock_notes(store), ASSUMED, NOTE,
                 simulated_stock=store.simulated, page=info)


@router.get("/inventory/summary", tags=["inventory"], summary="Stock status, classes and assumptions")
def inventory_summary(session: Database, store: ChosenStore) -> s.Reply[s.InventorySummary]:
    item, count = m.InventoryItem, func.count().label("products")
    here = m.Product.store_id == store.id
    totals = session.execute(select(func.sum(item.safety_stock), func.sum(item.overstock_value)).join(
        m.Product).where(here)).one()
    statuses = rows_of(session, s.StatusCount, select(item.status, count).join(m.Product).where(
        here).group_by(item.status).order_by(item.status))
    classes = rows_of(session, s.ClassCount, select(
        m.Product.abc, m.Product.xyz, count, func.sum(m.Product.revenue_52_weeks).label("revenue")
    ).where(here).group_by(m.Product.abc, m.Product.xyz).order_by(m.Product.abc, m.Product.xyz))
    assumptions = fetch(session, s.AssumptionRow, lambda query: query.where(
        m.Assumption.store_id == store.id).order_by(m.Assumption.position))
    return reply(s.InventorySummary, s.InventorySummary(
        safety_stock=totals[0], overstock_value=totals[1], statuses=statuses, classes=classes,
        assumptions=assumptions), *stock_notes(store), ASSUMED, NOTE, simulated_stock=store.simulated)


@router.get("/recommendations", tags=["inventory"], summary="What to order, how much and why")
def recommendations(
    session: Database, store: ChosenStore, filters: Filters,
    decision: Annotated[Text | None, Query(description="For example: order")] = None,
    conflicts_only: Annotated[bool, Query(description="Only products whose rules contradict")] = False,
    sort: Literal["product_id", "order_cost", "order_units", "avoided_lost_sales"] = "product_id",
    order: Order = "asc", page: PageNumber = 1, page_size: PageSize = 50,
) -> s.Reply[list[s.RecommendationRow]]:
    item = m.Recommendation
    query = select(*s.columns_of(s.RecommendationRow)).join(
        item, item.product == m.Product.key).join(
        m.InventoryItem, m.InventoryItem.product == m.Product.key)
    query = filters.apply(query, store)
    if decision:
        query = query.where(item.decision == decision)
    if conflicts_only:
        query = query.where(item.conflict.is_not(None))
    column = m.Product.product_id if sort == "product_id" else getattr(item, sort)
    rows, info = paged(
        session, s.RecommendationRow, ordered(query, column, order, m.Product.product_id), page, page_size)
    return reply(list[s.RecommendationRow], rows, *stock_notes(store), ASSUMED, NOTE,
                 simulated_stock=store.simulated, page=info)


@router.get("/simulation", tags=["inventory"], summary="Saved comparison of two order policies")
def simulation(session: Database, store: ChosenStore) -> s.Reply[s.Simulation]:
    results = fetch(session, s.SimulationRow, lambda query: query.where(
        m.SimulationResult.store_id == store.id).order_by(m.SimulationResult.id))
    differences = fetch(session, s.DifferenceRow, lambda query: query.where(
        m.SimulationDifference.store_id == store.id).order_by(
        m.SimulationDifference.demand, m.SimulationDifference.metric))
    return reply(
        s.Simulation, s.Simulation(results=results, differences=differences), *stock_notes(store), ASSUMED,
        "Replayed sales are real past sales, run with assumed stock, costs and lead times.",
        simulated_stock=store.simulated)


def limit_simulations(request: Request) -> None:
    request.app.state.request_limit.check(request.client.host if request.client else "", time.monotonic())


@router.post("/simulation/run", tags=["inventory"], summary="Simulate some products with other assumptions",
             dependencies=[Depends(limit_simulations)],
             responses={429: {"model": s.ErrorReply, "description": "Too many simulations in a minute"}})
def run_simulation(
    session: Database, store: ChosenStore, request: Request, wanted: s.SimulationRequest,
) -> s.Reply[s.SimulatorReply]:
    base = read_assumptions(session, store)
    horizon = session.scalar(select(func.max(m.Forecast.days)))
    changes = {name: getattr(wanted, name) for name in (
        "lead_time_days", "service_level", "holding_rate", "order_budget")}
    changed = replace(base, **{name: value for name, value in changes.items() if value is not None})
    if changed.protection_days > horizon:
        raise Refused(
            f"lead_time_days must be at most {horizon - base.review_period_days}: lead time and the review "
            f"period of {base.review_period_days} days may not exceed the {horizon} days of the forecast")
    chosen = select_products(session, store, wanted)
    limit = request.app.state.simulations
    if not limit.acquire(timeout=5):
        raise Unavailable("Too many simulations are running. Try again in a few seconds")
    try:
        products, totals = simulator_inputs(session, store, list(chosen))
        past = request.app.state.past_errors.get(session, store)
        session.close()  # Frees the connection for other requests during the calculation.
        cases = [
            simulator_case(products, totals, past, assumptions, wanted, change)
            for assumptions, change in ((base, 0.0), (changed, wanted.demand_change))]
    finally:
        limit.release()
    return reply(s.SimulatorReply, s.SimulatorReply(
        product_ids=sorted(chosen.values()), runs=wanted.runs, days=wanted.days, base=cases[0],
        changed=cases[1]), SIMULATOR_NOTE, *stock_notes(store), ASSUMED, simulated_stock=store.simulated)


def select_products(session: Session, store: Store, wanted: s.SimulationRequest) -> dict[int, str]:
    """Keys and IDs of the products to simulate. All of them need a stock record."""
    query = select(m.Product.key, m.Product.product_id).where(m.Product.store_id == store.id)
    has_stock = m.InventoryItem.on_hand.is_not(None) & m.InventoryItem.on_order.is_not(None)
    if wanted.product_ids:
        ids = set(wanted.product_ids)
        found = dict(session.execute(query.where(m.Product.product_id.in_(ids))).all())
        unknown = sorted(ids - set(found.values()))
        if unknown:
            raise NotFound(f"Not in store {store.id}: {', '.join(unknown[:5])}")
        query = query.where(m.Product.key.in_(found))
    for name in ("category", "department"):
        if getattr(wanted, name):
            query = query.where(getattr(m.Product, name) == getattr(wanted, name))
    query = query.join(m.InventoryItem, m.InventoryItem.product == m.Product.key).where(has_stock).order_by(
        m.Product.revenue_52_weeks.desc().nulls_last(), m.Product.product_id)
    limit = s.MAX_PRODUCTS if wanted.product_ids else wanted.product_limit
    chosen = dict(session.execute(query.limit(limit)).all())
    if wanted.product_ids and len(chosen) < len(found):
        raise Refused("Some of these products have no stock record, so they cannot be simulated")
    if not chosen:
        raise NotFound("No product with a stock record matches the selection")
    return chosen


def simulator_case(
    products: pd.DataFrame, totals: pd.DataFrame, past: pd.DataFrame, assumptions: Assumptions,
    wanted: s.SimulationRequest, demand_change: float,
) -> s.SimulatorCase:
    results = simulate_selection(
        products, totals, past, assumptions, wanted.runs, wanted.days, 1 + demand_change)
    return s.SimulatorCase(
        inputs=s.SimulatorInputs(
            lead_time_days=assumptions.lead_time_days, review_period_days=assumptions.review_period_days,
            service_level=assumptions.service_level, demand_change=demand_change,
            holding_rate=assumptions.holding_rate, order_budget=assumptions.order_budget),
        results=[s.SimulatorResult(**row) for row in results.to_dict("records")])


@router.get("/scenarios", tags=["inventory"], summary="Saved scenarios for the whole store")
def scenarios(session: Database, store: ChosenStore) -> s.Reply[list[s.ScenarioRow]]:
    rows = fetch(session, s.ScenarioRow, lambda query: query.where(
        m.ScenarioResult.store_id == store.id).order_by(m.ScenarioResult.position))
    return reply(list[s.ScenarioRow], rows, *stock_notes(store), ASSUMED, simulated_stock=store.simulated)


# Prices and promotions


@router.get("/prices/departments", tags=["prices and promotions"], summary="Price elasticity by department")
def department_prices(session: Database, store: ChosenStore) -> s.Reply[list[s.DepartmentPriceRow]]:
    rows = fetch(session, s.DepartmentPriceRow, lambda query: query.where(
        m.DepartmentPrice.store_id == store.id).order_by(m.DepartmentPrice.department))
    return reply(list[s.DepartmentPriceRow], rows, PRICE_NOTE)


@router.get("/prices/products", tags=["prices and promotions"], summary="Prices and elasticity by product")
def product_prices(
    session: Database, store: ChosenStore, filters: Filters,
    status: Annotated[Text | None, Query(description="For example: reliable")] = None,
    page: PageNumber = 1, page_size: PageSize = 50,
) -> s.Reply[list[s.PriceRow]]:
    query = filters.apply(select(*s.columns_of(s.PriceRow)).join(
        m.ProductPrice, m.ProductPrice.product == m.Product.key), store)
    if status:
        query = query.where(m.ProductPrice.status == status)
    rows, info = paged(session, s.PriceRow, query.order_by(m.Product.product_id), page, page_size)
    return reply(list[s.PriceRow], rows, PRICE_NOTE,
                 "Use the elasticity only where the status is reliable.", page=info)


@router.get("/prices/what-if", tags=["prices and promotions"], summary="Sales associated with another price")
def what_if(
    session: Database, store: ChosenStore, product_id: Text,
    price: Annotated[float, Query(gt=0, le=10_000, allow_inf_nan=False)],
) -> s.Reply[s.PriceWhatIf]:
    found = store.product(session, product_id)
    row = session.get(m.ProductPrice, found.key)
    if row is None:
        raise NotFound(f"Product {product_id} has no price results")
    table = pd.DataFrame([{
        "product_id": product_id, **{name: getattr(row, name) for name in (
            "status", "current_price", "lowest_price", "highest_price", "largest_cut", "largest_rise",
            "elasticity", "low", "high")},
        "recent_weekly_units": float("nan") if row.recent_weekly_units is None else row.recent_weekly_units}])
    try:
        effect = price_what_if(table, product_id, price)
    except DatasetError as exc:  # The message explains which prices the data covers.
        raise Refused(str(exc)) from exc
    names = ("", "_low", "_high")
    return reply(s.PriceWhatIf, s.PriceWhatIf(
        product_id=product_id, current_price=effect.current_price, new_price=effect.new_price,
        price_change=effect.price_change, recent_weekly_units=row.recent_weekly_units,
        **{f"units_change{end}": value for end, value in zip(names, effect.units)},
        **{f"revenue_change{end}": value for end, value in zip(names, effect.revenue)}), PRICE_NOTE,
        "The range covers uncertainty in the elasticity only, not normal ups and downs in sales.")


@router.get("/promotions", tags=["prices and promotions"], summary="Sales with and without promotions")
def promotions(
    session: Database, dataset: Annotated[Literal["favorita", "rossmann"] | None, Query(
        description="Favorita has units by product family, Rossmann revenue by store")] = None,
) -> s.Reply[list[s.PromotionRow]]:
    loaded_at(session)
    wanted = [dataset] if dataset else ["favorita", "rossmann"]
    rows = fetch(session, s.PromotionRow, lambda query: query.where(
        m.PromotionResult.dataset.in_(wanted)).order_by(m.PromotionResult.dataset, m.PromotionResult.position))
    return reply(list[s.PromotionRow], rows, PROMOTION_NOTE)


# Customers and baskets


@router.get("/customers", tags=["customers and baskets"], summary="Customer groups and retention")
def customers(session: Database) -> s.Reply[s.Customers]:
    loaded_at(session)
    groups = fetch(session, s.CustomerGroupRow, lambda query: query.order_by(m.CustomerGroup.position))
    retention = fetch(session, s.RetentionRow, lambda query: query.order_by(
        m.CustomerRetention.cohort, m.CustomerRetention.months_since))
    return reply(s.Customers, s.Customers(
        segments=[row for row in groups if row.kind == "segment"],
        clusters=[row for row in groups if row.kind == "cluster"], retention=retention), RETAIL_NOTE,
        "Single customers are not stored. The first cohort also has customers from before the data begins.")


@router.get("/baskets", tags=["customers and baskets"], summary="Products bought together")
def baskets(
    session: Database,
    search: Annotated[Text | None, Query(description="Part of either product name")] = None,
    min_lift: Annotated[float, Query(ge=0, le=1e6, allow_inf_nan=False)] = 0,
    confirmed_only: Annotated[bool, Query(description="Only pairs confirmed in later orders")] = False,
    same_aisle: bool | None = None,
    sort: Literal["lift", "orders_both", "support"] = "lift", order: Order = "desc",
    page: PageNumber = 1, page_size: PageSize = 50,
) -> s.Reply[list[s.PairRow]]:
    loaded_at(session)
    pair = m.ProductPair
    query = select(*s.columns_of(s.PairRow)).where(pair.lift >= min_lift)
    if search:
        query = query.where(or_(
            pair.name_a.icontains(search, autoescape=True), pair.name_b.icontains(search, autoescape=True)))
    if confirmed_only:
        query = query.where(pair.check_result == "confirmed")
    if same_aisle is not None:
        query = query.where(pair.same_aisle == same_aisle)
    rows, info = paged(session, s.PairRow, ordered(
        query, getattr(pair, sort), order, pair.product_a, pair.product_b), page, page_size)
    return reply(list[s.PairRow], rows, GROCERY_NOTE, page=info)
