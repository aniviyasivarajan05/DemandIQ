"""Reading from the database for the API."""

import datetime as dt
import math
import threading
from collections.abc import Iterator

import numpy as np
import pandas as pd
from fastapi import Request
from sqlalchemy import Engine, Select, func, select, text
from sqlalchemy.orm import Session

from demandiq.api.schemas import Page, Reply, Row, columns_of, value_types
from demandiq.config import Assumptions
from demandiq.database import models as m
from demandiq.database.engine import LOAD_LOCK
from demandiq.inventory.planning import RECENT_SALES_DAYS
from demandiq.inventory.stock import SIMULATED

STATEMENT_SECONDS = 10


class NotFound(Exception):
    """The requested item does not exist."""


class Refused(Exception):
    """The request is well formed but cannot be answered."""


class Unavailable(Exception):
    """The API cannot answer now, for a reason that is not the caller's."""


class TooMany(Exception):
    """The caller sent too many requests, and may send the next one after `wait` seconds."""

    def __init__(self, wait: int):
        super().__init__(f"Too many simulations were requested. Try again in {wait} seconds")
        self.wait = wait


class RequestLimit:
    """At most `count` requests per address in any 60 seconds. Counted in the memory of this process."""

    SECONDS = 60

    def __init__(self, count: int):
        self.count = count
        self._lock = threading.Lock()
        self._times: dict[str, list[float]] = {}

    def check(self, address: str, now: float) -> None:
        with self._lock:
            # Addresses without recent requests are forgotten, so the memory stays small.
            self._times = {
                key: recent for key, times in self._times.items()
                if (recent := [time for time in times if now - time < self.SECONDS])}
            times = self._times.setdefault(address, [])
            if len(times) >= self.count:
                raise TooMany(max(1, math.ceil(times[0] + self.SECONDS - now)))
            times.append(now)


def get_session(request: Request) -> Iterator[Session]:
    """One read-only transaction per request, which never sees two versions of the results.

    The shared lock makes a load wait for running requests, and new requests for a running load.
    """
    engine: Engine = request.app.state.engine
    with Session(engine.execution_options(postgresql_readonly=True)) as session:
        session.execute(text(f"SET LOCAL statement_timeout = '{STATEMENT_SECONDS}s'"))
        session.execute(select(func.pg_advisory_xact_lock_shared(LOAD_LOCK)))
        yield session


def loaded_at(session: Session) -> dt.datetime:
    found = session.scalar(select(func.max(m.LoadRecord.loaded_at)))
    if found is None:
        raise Unavailable("No results are loaded yet")
    return found


class Store:
    """One store with forecasts, and whether its stock is made up."""

    def __init__(self, session: Session, store_id: str | None):
        loaded_at(session)
        query = select(m.Dataset).where(m.Dataset.store_id.is_not(None)).order_by(m.Dataset.store_id)
        if store_id:
            query = query.where(m.Dataset.store_id == store_id)
        self.dataset = session.scalars(query).first()
        if self.dataset is None:
            raise NotFound(f"Store {store_id} is not available")
        self.id: str = self.dataset.store_id
        self.simulated = session.scalar(
            select(m.InventoryItem.stock_source).join(m.Product).where(
                m.Product.store_id == self.id, m.InventoryItem.stock_source.is_not(None)).limit(1)
        ) == SIMULATED

    def product(self, session: Session, product_id: str) -> m.Product:
        found = session.scalar(select(m.Product).where(
            m.Product.store_id == self.id, m.Product.product_id == product_id))
        if found is None:
            raise NotFound(f"Product {product_id} does not exist in store {self.id}")
        return found


def fetch(session: Session, model: type[Row], change=lambda query: query) -> list[Row]:
    """Select the columns of a model; `change` adds joins, filters and an order."""
    return rows_of(session, model, change(select(*columns_of(model))))


def rows_of(session: Session, model, query: Select) -> list:
    return [model.model_validate(dict(row)) for row in session.execute(query).mappings()]


def paged(session: Session, model: type[Row], query: Select, page: int, size: int) -> tuple[list, Page]:
    """One page of rows. The query must have an order that is unique."""
    total = session.scalar(select(func.count()).select_from(query.order_by(None).subquery()))
    rows = rows_of(session, model, query.limit(size).offset((page - 1) * size))
    return rows, Page(page=page, page_size=size, total=total, pages=-(-total // size))


def reply(shape, data, *notes: str, simulated_stock: bool = False, page: Page | None = None) -> Reply:
    return Reply[shape](
        data=data, value_types=value_types(shape, simulated_stock), notes=list(notes), page=page)


def read_assumptions(session: Session, store: Store) -> Assumptions:
    rows = session.execute(select(m.Assumption.name, m.Assumption.amount).where(
        m.Assumption.store_id == store.id))
    default = Assumptions()
    return Assumptions(**{
        name: int(amount) if isinstance(getattr(default, name), int) else amount for name, amount in rows})


class PastErrors:
    """Forecast and actual totals of earlier periods, kept in memory until new results are loaded."""

    def __init__(self):
        self._lock = threading.Lock()
        self._saved: dict[str, tuple[dt.datetime, pd.DataFrame]] = {}

    def get(self, session: Session, store: Store) -> pd.DataFrame:
        version = loaded_at(session)
        with self._lock:
            saved = self._saved.get(store.id)
            if saved is None or saved[0] != version:
                saved = version, self._read(session, store)
                self._saved[store.id] = saved
            return saved[1]

    @staticmethod
    def _read(session: Session, store: Store) -> pd.DataFrame:
        past = m.PastTotals
        rows = session.execute(
            select(m.Product.product_id, past.start_date, past.category, past.volume, past.forecast, past.units)
            .join(m.Product).where(m.Product.store_id == store.id)
            .order_by(past.start_date, m.Product.product_id), execution_options={"yield_per": 1_000})
        # Rows are read in parts and numbers packed at once, because Python objects need much more memory.
        ids, starts, categories, volumes, forecast, units = zip(*(
            (*row[:4], np.array(row.forecast, "float64"), np.array(row.units, "float64")) for row in rows))
        horizon = len(forecast[0])

        def repeated(values):
            # Repeats references to the same text, not the text itself.
            return np.repeat(np.array(values, dtype=object), horizon)

        return pd.DataFrame({
            "product_id": repeated(ids), "window": repeated([f"{day}" for day in starts]),
            "category": repeated(categories), "volume": repeated(volumes),
            "days": np.tile(np.arange(1, horizon + 1), len(ids)),
            "forecast": np.concatenate(forecast), "units_sold": np.concatenate(units)})


def simulator_inputs(session: Session, store: Store, keys: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The selected products with their stock and recent sales, and their forecast totals."""
    recent = (
        select(m.ProductSales.product, func.avg(m.ProductSales.units).label("recent_daily"))
        .where(m.ProductSales.product.in_(keys),
               m.ProductSales.date > store.dataset.last_date - dt.timedelta(days=RECENT_SALES_DAYS))
        .group_by(m.ProductSales.product).subquery())
    item = m.InventoryItem
    products = pd.DataFrame(session.execute(
        select(m.Product.product_id, m.Product.category, m.Product.volume, m.Product.price, item.daily_std,
               item.on_hand, item.on_order, item.stock_source.label("source"), recent.c.recent_daily)
        .join(item, item.product == m.Product.key)
        .outerjoin(recent, recent.c.product == m.Product.key)
        .where(m.Product.key.in_(keys))).mappings().all())
    numbers = ["price", "daily_std", "on_hand", "on_order", "recent_daily"]
    products[numbers] = products[numbers].astype("float64")
    totals = pd.DataFrame(session.execute(
        select(m.Product.product_id, m.Product.category, m.Product.volume, m.Forecast.days, m.Forecast.forecast)
        .join(m.Forecast, m.Forecast.product == m.Product.key)
        .where(m.Product.key.in_(keys), m.Forecast.kind == "total")
        .order_by(m.Product.product_id, m.Forecast.days)).mappings().all())
    return products.set_index("product_id"), totals
