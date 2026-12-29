"""Shapes of requests and responses, and the kind of every value in them.

Most responses repeat database columns, so their models are made from the columns: type,
description and kind of value are written once, in `database/models.py`.
"""

import datetime as dt
from typing import Annotated, Any, ClassVar, Generic, Literal, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from demandiq.config import SERVICE_LEVELS
from demandiq.database import models as m
from demandiq.database.models import ASSUMED, FORECAST, REAL, SIMULATED

Kind = Literal["real", "forecast", "assumed", "simulated"]
MAX_PAGE_SIZE = 200
MAX_PRODUCTS = 50


class Row(BaseModel):
    """A row of columns; `sources` are the tables and columns that it is selected from."""

    sources: ClassVar[tuple] = ()


def shown(kind: str, text: str, stock: bool = False, **options) -> Any:
    return Field(description=text, json_schema_extra={"value_type": kind, "stock": stock}, **options)


def row_model(name: str, *sources, **extra) -> type[Row]:
    """Make a response model from tables or single columns. Only columns with a kind are included."""
    fields = {}
    for source in sources:
        columns = [source.property.columns[0]] if hasattr(source, "property") else source.__table__.columns
        for column in columns:
            if "value_type" in column.info:
                kind = column.type.python_type
                kind = list[str] if kind is list else kind
                fields.setdefault(column.name, (kind | None if column.nullable else kind, shown(
                    column.info["value_type"], column.doc, column.info["stock"])))
    model = create_model(name, __base__=Row, **fields, **extra)
    model.sources = sources
    return model


def columns_of(model: type[Row]) -> list:
    """The database columns to select for a model."""
    found = {}
    for source in model.sources:
        attributes = [source] if hasattr(source, "property") else [
            getattr(source, column.name) for column in source.__table__.columns
            if "value_type" in column.info]
        for attribute in attributes:
            found.setdefault(attribute.key, attribute)
    return list(found.values())


Data = TypeVar("Data")


class Page(BaseModel):
    page: int
    page_size: int
    total: int = Field(description="Rows that match the filters")
    pages: int


class Reply(BaseModel, Generic[Data]):
    data: Data
    value_types: dict[str, Kind] = Field(
        description="For every field of `data`: real, forecast, assumed or simulated")
    notes: list[str] = Field(description="What to know before using the values")
    page: Page | None = None


class Problem(BaseModel):
    field: str
    message: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    problems: list[Problem] = []


class ErrorReply(BaseModel):
    error: ErrorDetail


def value_types(shape: Any, simulated_stock: bool, prefix: str = "") -> dict[str, str]:
    """List the kind of every field of a model, with names such as `products.on_hand`."""
    if not (isinstance(shape, type) and issubclass(shape, BaseModel)):
        for part in get_args(shape):
            found = value_types(part, simulated_stock, prefix)
            if found:
                return found
        return {}
    kinds = {}
    for name, item in shape.model_fields.items():
        inner = value_types(item.annotation, simulated_stock, f"{prefix}{name}.")
        extra = item.json_schema_extra or {}
        if inner:
            kinds |= inner
        else:
            kinds[f"{prefix}{name}"] = (
                SIMULATED if extra["stock"] and simulated_stock else extra["value_type"])
    return kinds


# Responses made from tables

DatasetRow = row_model("DatasetRow", m.Dataset)
ProductRow = row_model("ProductRow", m.Product)
IDENTITY = (m.Product.product_id, m.Product.department, m.Product.category, m.Product.abc, m.Product.xyz)
SalesDay = row_model("SalesDay", m.ProductSales)
ForecastPoint = row_model("ForecastPoint", m.Forecast)
ForecastRow = row_model("ForecastRow", *IDENTITY, m.Forecast)
RunRow = row_model("RunRow", m.ModelRun, m.ModelMetric)
SummaryRow = row_model("SummaryRow", m.ModelSummary)
CoverageRow = row_model("CoverageRow", m.IntervalCoverage)
InventoryRow = row_model("InventoryRow", *IDENTITY, m.Product.price, m.InventoryItem)
RecommendationRow = row_model(
    "RecommendationRow", *IDENTITY, m.Product.price, m.InventoryItem.stock_source,
    m.InventoryItem.stock_position, m.InventoryItem.reorder_point_units, m.Recommendation)
AssumptionRow = row_model("AssumptionRow", m.Assumption)
SimulationRow = row_model("SimulationRow", m.SimulationResult)
DifferenceRow = row_model("DifferenceRow", m.SimulationDifference)
ScenarioRow = row_model("ScenarioRow", m.ScenarioResult)
PriceRow = row_model("PriceRow", m.Product.product_id, m.Product.department, m.ProductPrice)
DepartmentPriceRow = row_model("DepartmentPriceRow", m.DepartmentPrice)
PromotionRow = row_model("PromotionRow", m.PromotionResult)
CustomerGroupRow = row_model("CustomerGroupRow", m.CustomerGroup)
RetentionRow = row_model("RetentionRow", m.CustomerRetention)
PairRow = row_model("PairRow", m.ProductPair)


# Other responses


class Live(BaseModel):
    status: Literal["ok"]


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    database: Literal["ok"]
    data_loaded_at: dt.datetime


class Overview(BaseModel):
    store_id: str = shown(REAL, "Store")
    first_date: dt.date = shown(REAL, "First day of sales")
    last_date: dt.date = shown(REAL, "Last day of sales")
    products: int = shown(REAL, "Number of products")
    units: int = shown(REAL, "Units sold in the whole period")
    revenue: float = shown(REAL, "Revenue of the whole period")
    units_last_28_days: int = shown(REAL, "Units sold in the last 28 days")
    revenue_last_28_days: float = shown(REAL, "Revenue of the last 28 days")
    forecast_start: dt.date = shown(FORECAST, "First day forecast")
    forecast_end: dt.date = shown(FORECAST, "Last day forecast")
    forecast_units: float = shown(FORECAST, "Units expected in the forecast period")
    forecast_model: str = shown(FORECAST, "Model that made the forecast")
    test_rmsse: float | None = shown(FORECAST, "Its RMSSE in the final test period")
    test_wape: float | None = shown(FORECAST, "Its WAPE in the final test period")
    test_coverage_90: float | None = shown(FORECAST, "Coverage of its daily 90% intervals there")
    out_of_stock: int = shown(ASSUMED, "Products without stock on hand", stock=True)
    at_or_below_reorder_point: int = shown(ASSUMED, "Products due for an order", stock=True)
    overstock: int = shown(ASSUMED, "Products with too much stock", stock=True)
    orders_recommended: int = shown(ASSUMED, "Products to order", stock=True)
    order_units: float = shown(ASSUMED, "Units to order", stock=True)
    order_cost: float = shown(ASSUMED, "Assumed cost of these orders", stock=True)
    simulated_fill_rate: float | None = shown(SIMULATED, "Fill rate of the proposed policy")


class SalesTotal(BaseModel):
    period: dt.date = shown(REAL, "First day of the day, week or month")
    group: str = shown(REAL, "Department, category or store")
    units: int = shown(REAL, "Units sold")
    revenue: float = shown(REAL, "Revenue")


class ProductDetail(ProductRow):
    forecast_units: float | None = shown(FORECAST, "Units expected over the forecast period")
    daily_demand: float | None = shown(FORECAST, "Mean units a day over the forecast")
    status: str | None = shown(ASSUMED, "Stock status under the assumptions", stock=True)
    decision: str | None = shown(ASSUMED, "What the order rules decide", stock=True)
    order_units: float | None = shown(ASSUMED, "Units to order", stock=True)
    elasticity_status: str | None = shown(REAL, "reliable, or why the elasticity is not")


class ProductForecast(BaseModel):
    product_id: str = shown(REAL, "Product")
    model: str = shown(FORECAST, "Forecasting model")
    origin: dt.date = shown(REAL, "Last day of sales that the model used")
    daily: list[ForecastPoint]
    totals: list[ForecastPoint]


class ForecastTotal(BaseModel):
    date: dt.date = shown(REAL, "Day")
    group: str = shown(REAL, "Department, category or store")
    forecast: float = shown(FORECAST, "Expected units")


class ModelComparison(BaseModel):
    default_model: str = shown(FORECAST, "Model used for forecasts, inventory and orders")
    summary: list[SummaryRow]
    windows: list[RunRow]


class FinalTest(BaseModel):
    default_model: str = shown(FORECAST, "Model used for forecasts, inventory and orders")
    results: list[RunRow]
    coverage: list[CoverageRow]


class StatusCount(BaseModel):
    status: str = shown(ASSUMED, "Stock status", stock=True)
    products: int = shown(ASSUMED, "Number of products", stock=True)


class ClassCount(BaseModel):
    abc: str | None = shown(REAL, "Class by revenue")
    xyz: str | None = shown(REAL, "Class by variation of weekly sales")
    products: int = shown(REAL, "Number of products")
    revenue: float | None = shown(REAL, "Revenue of the last 52 weeks")


class InventorySummary(BaseModel):
    safety_stock: float = shown(ASSUMED, "Units of safety stock in total")
    overstock_value: float | None = shown(ASSUMED, "Assumed cost of overstock", stock=True)
    statuses: list[StatusCount]
    classes: list[ClassCount]
    assumptions: list[AssumptionRow]


class Simulation(BaseModel):
    results: list[SimulationRow]
    differences: list[DifferenceRow]


class PriceWhatIf(BaseModel):
    product_id: str = shown(REAL, "Product")
    current_price: float = shown(REAL, "Current price")
    new_price: float = shown(ASSUMED, "Price to try")
    price_change: float = shown(ASSUMED, "Change in price, as a share")
    units_change: float = shown(ASSUMED, "Associated change in units, as a share")
    units_change_low: float = shown(ASSUMED, "Lower end of its 95% range")
    units_change_high: float = shown(ASSUMED, "Upper end of its 95% range")
    revenue_change: float = shown(ASSUMED, "Associated change in revenue, as a share")
    revenue_change_low: float = shown(ASSUMED, "Lower end of its 95% range")
    revenue_change_high: float = shown(ASSUMED, "Upper end of its 95% range")
    recent_weekly_units: float | None = shown(REAL, "Units a week in recent weeks")


class Customers(BaseModel):
    segments: list[CustomerGroupRow]
    clusters: list[CustomerGroupRow]
    retention: list[RetentionRow]


# The simulator

Name = Annotated[str, Field(min_length=1, max_length=60, pattern=r"^[\w .&/-]+$")]


class SimulationRequest(BaseModel):
    """Leave a value out to keep the saved assumption."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra={"examples": [
        {"department": "FOODS_3", "product_limit": 20, "lead_time_days": 14, "service_level": 0.98,
         "demand_change": 0.2, "holding_rate": 0.3, "order_budget": 2000}]})

    product_ids: list[Name] | None = Field(
        None, min_length=1, max_length=MAX_PRODUCTS, description="Products to simulate")
    category: Name | None = Field(None, description="Or the best-selling products of a category")
    department: Name | None = Field(None, description="Or of a department")
    product_limit: int = Field(
        20, ge=1, le=MAX_PRODUCTS, description="Number of products, highest revenue first")
    lead_time_days: int | None = Field(None, ge=1, le=21, description="Days from order to delivery")
    service_level: float | None = Field(
        None, ge=SERVICE_LEVELS[0], le=SERVICE_LEVELS[1], description="Wanted chance of no stockout")
    demand_change: float = Field(
        0, ge=-0.5, le=1, description="Change in demand that no policy foresees; 0.2 is 20% more")
    holding_rate: float | None = Field(
        None, ge=0.01, le=1, description="Holding cost a year, as a share of unit cost")
    order_budget: float | None = Field(
        None, ge=0, le=1_000_000, description="Money per review for all orders of the selected products")
    runs: int = Field(30, ge=10, le=100, description="Number of simulated runs")
    days: int = Field(56, ge=28, le=84, description="Days per run")

    @model_validator(mode="after")
    def one_selection(self):
        if self.product_ids and (self.category or self.department):
            raise ValueError("Give either product_ids, or a category or department")
        return self


class SimulatorInputs(BaseModel):
    lead_time_days: int = shown(ASSUMED, "Days from order to delivery")
    review_period_days: int = shown(ASSUMED, "Days between reviews")
    service_level: float = shown(ASSUMED, "Wanted chance of no stockout")
    demand_change: float = shown(ASSUMED, "Unforeseen change in demand")
    holding_rate: float = shown(ASSUMED, "Holding cost a year, as a share of unit cost")
    order_budget: float | None = shown(ASSUMED, "Money per review; empty means no limit")


SimulatorResult = row_model("SimulatorResult", m.SimulationResult.policy, *(
    getattr(m.SimulationResult, name) for name in m.PolicyMetrics.__annotations__))


class SimulatorCase(BaseModel):
    inputs: SimulatorInputs
    results: list[SimulatorResult]


class SimulatorReply(BaseModel):
    product_ids: list[str] = shown(REAL, "Products simulated")
    runs: int = shown(SIMULATED, "Number of simulated runs")
    days: int = shown(SIMULATED, "Days per run")
    base: SimulatorCase = Field(description="With the saved assumptions and unchanged demand")
    changed: SimulatorCase = Field(description="With the requested values")
