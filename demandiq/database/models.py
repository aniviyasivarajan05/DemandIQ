"""Tables of saved results.

Every column that reaches the API states what kind of value it holds, and the API repeats it:

real        recorded in a dataset, or calculated from recorded values only
forecast    made by a forecasting model, or measures how well one did
assumed     a cost, lead time, rule or target that no dataset records, or a result that needs one
simulated   made up, or calculated from made-up stock or demand

A value calculated from several kinds has the last of them in this list. Columns marked `stock` are
simulated only while the stock file is; with actual stock they are what `value` says.
"""

import datetime as dt

from sqlalchemy import ARRAY, BigInteger, DateTime, Double, ForeignKey, Index, MetaData, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

REAL, FORECAST, ASSUMED, SIMULATED = KINDS = ("real", "forecast", "assumed", "simulated")


def value(kind: str, text: str, *args, stock: bool = False, **options):
    """A column that the API shows, with its kind of value and its description."""
    return mapped_column(*args, doc=text, info={"value_type": kind, "stock": stock}, **options)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention={
        "ix": "ix_%(column_0_label)s", "uq": "uq_%(table_name)s_%(column_0_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s", "pk": "pk_%(table_name)s"})
    type_annotation_map = {float: Double(), list[float]: ARRAY(Double()), dict: JSONB(),
                           dt.datetime: DateTime(timezone=True)}


class Dataset(Base):
    __tablename__ = "datasets"

    name: Mapped[str] = value(REAL, "Dataset, and the store for M5", primary_key=True)
    title: Mapped[str] = value(REAL, "Name of the source")
    store_id: Mapped[str | None] = value(REAL, "Store, if forecasts and stock figures are available")
    row_meaning: Mapped[str] = value(REAL, "What one source row records")
    source_rows: Mapped[int] = value(REAL, "Rows in the source files", BigInteger)
    stores: Mapped[int | None] = value(REAL, "Number of stores")
    products: Mapped[int | None] = value(REAL, "Number of products or product families")
    first_date: Mapped[dt.date | None] = value(REAL, "First day recorded")
    last_date: Mapped[dt.date | None] = value(REAL, "Last day recorded")
    passed_checks: Mapped[bool] = value(REAL, "Whether validation found no errors")
    analyses: Mapped[list[str]] = value(REAL, "Analyses that the data allows", ARRAY(String()))


class LoadRecord(Base):
    """The last completed load. The time identifies the version of the data."""

    __tablename__ = "load_records"

    loaded_at: Mapped[dt.datetime] = mapped_column(primary_key=True)
    row_counts: Mapped[dict]


class Product(Base):
    __tablename__ = "products"
    __table_args__ = (UniqueConstraint("store_id", "product_id"),)

    key: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    dataset: Mapped[str] = mapped_column(ForeignKey("datasets.name"))
    store_id: Mapped[str] = value(REAL, "Store")
    product_id: Mapped[str] = value(REAL, "Product")
    department: Mapped[str] = value(REAL, "Department", index=True)
    category: Mapped[str] = value(REAL, "Category")
    abc: Mapped[str | None] = value(REAL, "Class by revenue of the last 52 weeks; A has the most")
    xyz: Mapped[str | None] = value(REAL, "Class by variation of weekly sales; X is the steadiest")
    volume: Mapped[str] = value(REAL, "Sales volume group: low, medium or high")
    price: Mapped[float | None] = value(REAL, "Price on the last day of the data")
    revenue_52_weeks: Mapped[float | None] = value(REAL, "Revenue of the last 52 weeks")
    units_52_weeks: Mapped[float | None] = value(REAL, "Units sold in the last 52 weeks")


def product_key(**options):
    return mapped_column(ForeignKey("products.key"), autoincrement=False, **options)


class ProductSales(Base):
    """Daily sales of single products, for the last 180 days only."""

    __tablename__ = "product_sales"

    product: Mapped[int] = product_key(primary_key=True)
    date: Mapped[dt.date] = value(REAL, "Day", primary_key=True)
    units: Mapped[int] = value(REAL, "Units sold")
    price: Mapped[float | None] = value(REAL, "Price on the day")


class DailyTotal(Base):
    """Daily sales by department for the whole period. Each department has one category."""

    __tablename__ = "daily_totals"

    store_id: Mapped[str] = mapped_column(primary_key=True)
    date: Mapped[dt.date] = mapped_column(primary_key=True)
    department: Mapped[str] = mapped_column(primary_key=True)
    category: Mapped[str]
    units: Mapped[int]
    revenue: Mapped[float]
    products_on_sale: Mapped[int]


class ModelRun(Base):
    __tablename__ = "model_runs"
    __table_args__ = (UniqueConstraint("store_id", "evaluation", "model", "scope", "start_date"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    store_id: Mapped[str] = mapped_column()
    evaluation: Mapped[str] = value(REAL, "backtest, final test or after the data")
    model: Mapped[str] = value(REAL, "Forecasting model")
    scope: Mapped[str] = value(REAL, "all_products, or the sample that slow models also ran on")
    origin: Mapped[dt.date] = value(REAL, "Last day of sales that the model could use")
    start_date: Mapped[dt.date] = value(REAL, "First day forecast")
    end_date: Mapped[dt.date] = value(REAL, "Last day forecast")
    used_for_tuning: Mapped[bool] = value(REAL, "Whether settings were chosen on this period")
    seconds: Mapped[float | None] = value(REAL, "Training and forecasting time")


class ModelMetric(Base):
    __tablename__ = "model_metrics"
    __table_args__ = (UniqueConstraint("run", "grouping", "group_name"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    run: Mapped[int] = mapped_column(ForeignKey("model_runs.id"))
    grouping: Mapped[str] = value(REAL, "overall, week, category or volume")
    group_name: Mapped[str] = value(REAL, "Group that the row describes")
    series: Mapped[int] = value(REAL, "Products scored")
    rows: Mapped[int] = value(REAL, "Product-days scored")
    mae: Mapped[float] = value(FORECAST, "Mean absolute error in units")
    rmse: Mapped[float] = value(FORECAST, "Root mean squared error in units")
    wape: Mapped[float | None] = value(FORECAST, "Absolute errors as a share of units sold")
    mase: Mapped[float | None] = value(FORECAST, "Absolute error against the seasonal naive one")
    rmsse: Mapped[float | None] = value(FORECAST, "Scaled squared error; every product counts equally")
    weighted_rmsse: Mapped[float | None] = value(FORECAST, "RMSSE weighted by recent revenue")
    bias: Mapped[float] = value(FORECAST, "Mean forecast minus sales, in units a day")
    bias_share: Mapped[float | None] = value(FORECAST, "Bias as a share of units sold")


class ModelSummary(Base):
    """Means and standard deviations over the backtest windows."""

    __tablename__ = "model_summaries"

    store_id: Mapped[str] = mapped_column(primary_key=True)
    scope: Mapped[str] = value(
        REAL, "all_products, or the sample that slow models also ran on", primary_key=True)
    windows: Mapped[str] = value(REAL, "Backtest windows that are averaged", primary_key=True)
    model: Mapped[str] = value(REAL, "Forecasting model", primary_key=True)
    window_count: Mapped[int] = value(REAL, "Number of windows")
    wins: Mapped[int] = value(FORECAST, "Windows with a lower RMSSE than the 28-day average")
    rmsse_mean: Mapped[float] = value(FORECAST, "Mean RMSSE; lower is better")
    rmsse_std: Mapped[float | None] = value(FORECAST, "Standard deviation of RMSSE")
    weighted_rmsse_mean: Mapped[float] = value(FORECAST, "Mean RMSSE weighted by recent revenue")
    weighted_rmsse_std: Mapped[float | None] = value(FORECAST, "Its standard deviation")
    wape_mean: Mapped[float] = value(FORECAST, "Mean WAPE")
    wape_std: Mapped[float | None] = value(FORECAST, "Its standard deviation")
    mase_mean: Mapped[float] = value(FORECAST, "Mean MASE")
    mase_std: Mapped[float | None] = value(FORECAST, "Its standard deviation")
    mae_mean: Mapped[float] = value(FORECAST, "Mean absolute error in units")
    mae_std: Mapped[float | None] = value(FORECAST, "Its standard deviation")
    rmse_mean: Mapped[float] = value(FORECAST, "Mean RMSE in units")
    rmse_std: Mapped[float | None] = value(FORECAST, "Its standard deviation")
    bias_share_mean: Mapped[float] = value(FORECAST, "Mean bias as a share of units sold")
    bias_share_std: Mapped[float | None] = value(FORECAST, "Its standard deviation")
    seconds_mean: Mapped[float | None] = value(REAL, "Mean seconds of training and forecasting")


class IntervalCoverage(Base):
    """How often sales of the final test period fell within the forecast intervals."""

    __tablename__ = "interval_coverage"

    store_id: Mapped[str] = mapped_column(primary_key=True)
    kind: Mapped[str] = value(REAL, "daily, or total over 7, 14 and 28 days", primary_key=True)
    grouping: Mapped[str] = value(REAL, "What the rows are grouped by", primary_key=True)
    group_name: Mapped[str] = value(REAL, "Group that the row describes", primary_key=True)
    rows: Mapped[int] = value(REAL, "Forecasts checked")
    coverage_50: Mapped[float] = value(FORECAST, "Share of sales within the 50% interval")
    coverage_80: Mapped[float] = value(FORECAST, "Share of sales within the 80% interval")
    coverage_90: Mapped[float] = value(FORECAST, "Share of sales within the 90% interval")
    at_or_below_q95: Mapped[float] = value(FORECAST, "Share of sales up to the 0.95 quantile")
    at_or_below_q99: Mapped[float] = value(FORECAST, "Share of sales up to the 0.99 quantile")
    pinball: Mapped[float] = value(FORECAST, "Mean pinball loss; lower is better")
    coverage_50_backtest: Mapped[float | None] = value(FORECAST, "coverage_50 in the backtest")
    coverage_80_backtest: Mapped[float | None] = value(FORECAST, "coverage_80 in the backtest")
    coverage_90_backtest: Mapped[float | None] = value(FORECAST, "coverage_90 in the backtest")
    pinball_backtest: Mapped[float | None] = value(FORECAST, "Pinball loss in the backtest")


class Forecast(Base):
    __tablename__ = "forecasts"

    product: Mapped[int] = product_key(primary_key=True)
    kind: Mapped[str] = value(
        REAL, "daily for one day, total for all days up to the date", primary_key=True)
    days: Mapped[int] = value(REAL, "Days after the last day of sales", primary_key=True)
    run: Mapped[int] = mapped_column(ForeignKey("model_runs.id"))
    date: Mapped[dt.date] = value(REAL, "Day, or last day of the total")
    forecast: Mapped[float] = value(FORECAST, "Expected units")
    q05: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.05")
    q10: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.10")
    q25: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.25")
    q50: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.50")
    q75: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.75")
    q90: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.90")
    q95: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.95")
    q99: Mapped[float] = value(FORECAST, "Units not exceeded with probability 0.99")


class PastTotals(Base):
    """Forecast and actual running totals of earlier periods, which the simulator draws errors from.

    Element n of an array is the total of the first n days.
    """

    __tablename__ = "past_totals"

    product: Mapped[int] = product_key(primary_key=True)
    start_date: Mapped[dt.date] = mapped_column(primary_key=True)
    category: Mapped[str]
    volume: Mapped[str]
    forecast: Mapped[list[float]]
    units: Mapped[list[float]]


class Assumption(Base):
    __tablename__ = "assumptions"

    store_id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str] = value(ASSUMED, "Setting", primary_key=True)
    position: Mapped[int] = mapped_column()
    label: Mapped[str] = value(ASSUMED, "Name to display")
    amount: Mapped[float | None] = value(ASSUMED, "Assumed value; empty means no limit")
    meaning: Mapped[str] = value(ASSUMED, "What the value means")


class InventoryItem(Base):
    __tablename__ = "inventory"

    product: Mapped[int] = product_key(primary_key=True)
    stock_source: Mapped[str | None] = value(
        ASSUMED, "actual, or simulated for made-up stock", stock=True)
    status: Mapped[str] = value(ASSUMED, "Stock status under the assumptions", stock=True, index=True)
    on_hand: Mapped[int | None] = value(REAL, "Units in stock", stock=True)
    on_order: Mapped[int | None] = value(REAL, "Units ordered but not delivered", stock=True)
    stock_position: Mapped[int | None] = value(REAL, "Units on hand and on order", stock=True)
    daily_std: Mapped[float | None] = value(REAL, "Standard deviation of recent daily sales")
    daily_demand: Mapped[float] = value(FORECAST, "Mean units a day over the forecast")
    lead_time_demand: Mapped[float] = value(ASSUMED, "Units expected during the lead time")
    protection_demand: Mapped[float] = value(ASSUMED, "Units expected in lead time and review period")
    reorder_point: Mapped[float] = value(ASSUMED, "Quantile of that demand at the service level")
    reorder_point_units: Mapped[float] = value(ASSUMED, "Reorder point in whole units")
    safety_stock: Mapped[float] = value(ASSUMED, "Reorder point above expected demand")
    normal_safety_stock: Mapped[float | None] = value(ASSUMED, "Safety stock by the z-score formula")
    assumed_unit_cost: Mapped[float | None] = value(ASSUMED, "Unit cost as a share of price")
    order_quantity: Mapped[float | None] = value(ASSUMED, "Economic order quantity in units")
    order_quantity_days: Mapped[float | None] = value(ASSUMED, "Days of demand that it covers")
    stockout_risk_lead_time: Mapped[float | None] = value(
        ASSUMED, "Chance that demand in the lead time exceeds stock on hand", stock=True)
    stockout_risk_protection: Mapped[float | None] = value(
        ASSUMED, "Chance that demand until the next delivery exceeds all stock", stock=True)
    days_of_cover_on_hand: Mapped[float | None] = value(
        FORECAST, "Days that stock on hand lasts at the mean forecast", stock=True)
    days_of_cover_position: Mapped[float | None] = value(
        FORECAST, "Days that all stock lasts at the mean forecast", stock=True)
    overstock_units: Mapped[float | None] = value(
        ASSUMED, "Units above the demand of the whole forecast period", stock=True)
    overstock_value: Mapped[float | None] = value(ASSUMED, "Their assumed cost", stock=True)


class Recommendation(Base):
    __tablename__ = "recommendations"

    product: Mapped[int] = product_key(primary_key=True)
    decision: Mapped[str] = value(ASSUMED, "What the order rules decide", stock=True, index=True)
    order_units: Mapped[float | None] = value(ASSUMED, "Units to order", stock=True)
    order_packs: Mapped[float | None] = value(ASSUMED, "Packs to order", stock=True)
    order_cost: Mapped[float | None] = value(ASSUMED, "Assumed cost of the order", stock=True)
    decided_by: Mapped[str] = value(ASSUMED, "Rule that decided the quantity", stock=True)
    cover_limit_units: Mapped[float | None] = value(ASSUMED, "Highest stock that an order may reach")
    above_limit: Mapped[bool] = value(ASSUMED, "The smallest order exceeds the limit", stock=True)
    below_point: Mapped[bool] = value(
        ASSUMED, "The limit keeps stock below the reorder point", stock=True)
    days_of_cover_after: Mapped[float | None] = value(ASSUMED, "Days covered with the order", stock=True)
    avoided_lost_units: Mapped[float | None] = value(
        ASSUMED, "Expected lost units that the order avoids", stock=True)
    avoided_lost_sales: Mapped[float | None] = value(ASSUMED, "Their value at the price", stock=True)
    reason: Mapped[str] = value(ASSUMED, "Why this is recommended", stock=True)
    conflict: Mapped[str | None] = value(ASSUMED, "Rules that contradict each other", stock=True)
    single_period_units: Mapped[float | None] = value(
        ASSUMED, "Best stock for one selling period without a second order (newsvendor)")
    single_period_probability: Mapped[float | None] = value(
        ASSUMED, "Chance of meeting demand that balances the assumed costs")


class PolicyMetrics:
    """Results of running an order policy day by day."""

    fill_rate: Mapped[float | None] = value(SIMULATED, "Share of demand met from stock")
    stockout_days: Mapped[float | None] = value(SIMULATED, "Share of product-days ending without stock")
    average_stock: Mapped[float | None] = value(SIMULATED, "Average units in stock")
    average_stock_value: Mapped[float | None] = value(SIMULATED, "Its assumed cost")
    orders: Mapped[float | None] = value(SIMULATED, "Orders placed")
    holding_cost: Mapped[float | None] = value(SIMULATED, "Assumed cost of holding stock")
    ordering_cost: Mapped[float | None] = value(SIMULATED, "Assumed cost of ordering")
    lost_margin: Mapped[float | None] = value(SIMULATED, "Assumed margin lost with unmet demand")
    total_cost: Mapped[float | None] = value(SIMULATED, "Holding, ordering and lost margin together")
    fill_rate_low: Mapped[float | None] = value(SIMULATED, "Fill rate exceeded in 95% of runs")
    fill_rate_high: Mapped[float | None] = value(SIMULATED, "Fill rate exceeded in 5% of runs")
    total_cost_low: Mapped[float | None] = value(SIMULATED, "Total cost exceeded in 95% of runs")
    total_cost_high: Mapped[float | None] = value(SIMULATED, "Total cost exceeded in 5% of runs")


class SimulationResult(PolicyMetrics, Base):
    __tablename__ = "simulation_results"
    __table_args__ = (UniqueConstraint("store_id", "part", "demand", "policy", "setting"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    store_id: Mapped[str] = mapped_column()
    part: Mapped[str] = value(SIMULATED, "Table that the row belongs to")
    demand: Mapped[str] = value(SIMULATED, "simulated demand, or replayed sales of past windows")
    policy: Mapped[str] = value(SIMULATED, "Order policy")
    setting: Mapped[str] = value(SIMULATED, "Category, setting, window or product group")


class SimulationDifference(Base):
    __tablename__ = "simulation_differences"

    store_id: Mapped[str] = mapped_column(primary_key=True)
    demand: Mapped[str] = value(
        SIMULATED, "simulated demand, or replayed sales of past windows", primary_key=True)
    metric: Mapped[str] = value(SIMULATED, "Metric compared", primary_key=True)
    difference: Mapped[float] = value(SIMULATED, "Proposed minus fixed cover at similar stock")
    low: Mapped[float] = value(SIMULATED, "Lower end of the range")
    high: Mapped[float] = value(SIMULATED, "Upper end of the range")
    range_meaning: Mapped[str] = value(SIMULATED, "What the range covers")


class ScenarioResult(PolicyMetrics, Base):
    __tablename__ = "scenario_results"

    store_id: Mapped[str] = mapped_column(primary_key=True)
    scenario: Mapped[str] = value(ASSUMED, "Changed condition", primary_key=True)
    policy: Mapped[str] = value(SIMULATED, "Order policy", primary_key=True)
    position: Mapped[int] = mapped_column()
    note: Mapped[str | None] = value(ASSUMED, "What the policies know about the change")


class ProductPrice(Base):
    __tablename__ = "product_prices"

    product: Mapped[int] = product_key(primary_key=True)
    status: Mapped[str] = value(REAL, "reliable, or why the estimate is not", index=True)
    current_price: Mapped[float] = value(REAL, "Last price before the final test period")
    lowest_price: Mapped[float] = value(REAL, "Lowest price seen")
    highest_price: Mapped[float] = value(REAL, "Highest price seen")
    price_changes: Mapped[int] = value(REAL, "Number of price changes")
    largest_cut: Mapped[float] = value(REAL, "Largest single cut, as a share")
    largest_rise: Mapped[float] = value(REAL, "Largest single rise, as a share")
    recent_weekly_units: Mapped[float | None] = value(REAL, "Units a week in recent weeks")
    elasticity: Mapped[float | None] = value(
        REAL, "Estimate from past sales: % change in units where the price is 1% higher")
    low: Mapped[float | None] = value(REAL, "Lower end of its 95% interval")
    high: Mapped[float | None] = value(REAL, "Upper end of its 95% interval")


class DepartmentPrice(Base):
    __tablename__ = "department_prices"

    store_id: Mapped[str] = mapped_column(primary_key=True)
    department: Mapped[str] = value(REAL, "Department", primary_key=True)
    products: Mapped[int] = value(REAL, "Products used")
    elasticity: Mapped[float | None] = value(
        REAL, "Estimate from past sales: % change in units where the price is 1% higher")
    low: Mapped[float | None] = value(REAL, "Lower end of its 95% interval")
    high: Mapped[float | None] = value(REAL, "Upper end of its 95% interval")
    elasticity_first_half: Mapped[float | None] = value(REAL, "Estimate from the first half")
    elasticity_second_half: Mapped[float | None] = value(REAL, "Estimate from the second half")
    is_stable: Mapped[bool | None] = value(REAL, "Whether the halves agree within their uncertainty")


class PromotionResult(Base):
    __tablename__ = "promotion_results"

    dataset: Mapped[str] = value(REAL, "Dataset", ForeignKey("datasets.name"), primary_key=True)
    grouping: Mapped[str] = value(REAL, "What the rows are grouped by", primary_key=True)
    group_name: Mapped[str] = value(REAL, "Group that the row describes", primary_key=True)
    position: Mapped[int] = mapped_column()
    outcome: Mapped[str] = value(REAL, "units or revenue")
    status: Mapped[str] = value(REAL, "estimated, or not enough data")
    store_days: Mapped[int] = value(REAL, "Store-days compared")
    promoted_store_days: Mapped[int] = value(REAL, "Store-days with a promotion")
    typical_items: Mapped[float | None] = value(REAL, "Usual number of promoted items")
    mean_without: Mapped[float | None] = value(REAL, "Mean revenue without a promotion")
    mean_with: Mapped[float | None] = value(REAL, "Mean revenue with a promotion")
    difference: Mapped[float | None] = value(REAL, "Estimated difference with promotions, as a share")
    low: Mapped[float | None] = value(REAL, "Lower end of its 95% interval")
    high: Mapped[float | None] = value(REAL, "Upper end of its 95% interval")
    difference_same_date: Mapped[float | None] = value(
        REAL, "Difference between stores on the same date, as a share")


class CustomerGroup(Base):
    """Segments and clusters. Single customers are not stored."""

    __tablename__ = "customer_groups"

    dataset: Mapped[str] = mapped_column(ForeignKey("datasets.name"), primary_key=True)
    kind: Mapped[str] = value(REAL, "segment by rules, or cluster by K-means", primary_key=True)
    name: Mapped[str] = value(REAL, "Segment or cluster", primary_key=True)
    position: Mapped[int] = mapped_column()
    customers: Mapped[int] = value(REAL, "Number of customers")
    share_of_customers: Mapped[float] = value(REAL, "Share of all customers")
    median_recency: Mapped[float] = value(REAL, "Median days since the last purchase")
    median_orders: Mapped[float] = value(REAL, "Median number of orders")
    median_net_value: Mapped[float] = value(REAL, "Median net value in pounds")
    net_value: Mapped[float] = value(REAL, "Net value in pounds")
    share_of_net_value: Mapped[float] = value(REAL, "Share of all net value")
    rule: Mapped[str | None] = value(REAL, "Rule that defines the segment")


class CustomerRetention(Base):
    __tablename__ = "customer_retention"

    dataset: Mapped[str] = mapped_column(ForeignKey("datasets.name"), primary_key=True)
    cohort: Mapped[str] = value(
        REAL, "Month of the first purchase, or an average over cohorts", primary_key=True)
    months_since: Mapped[int] = value(REAL, "Months after the first purchase", primary_key=True)
    customers: Mapped[int] = value(REAL, "Customers in the cohort")
    active: Mapped[int] = value(REAL, "Customers who bought in that month")
    retention: Mapped[float] = value(REAL, "Their share")
    is_complete: Mapped[bool] = value(REAL, "Whether the data covers the whole month")


class ProductPair(Base):
    __tablename__ = "product_pairs"
    __table_args__ = (Index("ix_product_pairs_lift", "lift"),)

    dataset: Mapped[str] = mapped_column(ForeignKey("datasets.name"), primary_key=True)
    product_a: Mapped[int] = value(REAL, "First product", primary_key=True)
    product_b: Mapped[int] = value(REAL, "Second product", primary_key=True)
    name_a: Mapped[str] = value(REAL, "Name of the first product")
    name_b: Mapped[str] = value(REAL, "Name of the second product")
    orders_both: Mapped[int] = value(REAL, "Orders with both products")
    orders_a: Mapped[int] = value(REAL, "Orders with the first product")
    orders_b: Mapped[int] = value(REAL, "Orders with the second product")
    support: Mapped[float] = value(REAL, "Share of all orders with both")
    confidence_a_to_b: Mapped[float] = value(REAL, "Share of orders with the first that have the second")
    confidence_b_to_a: Mapped[float] = value(REAL, "Share of orders with the second that have the first")
    lift: Mapped[float] = value(REAL, "How much more often than by chance; 1 is chance")
    check_lift: Mapped[float | None] = value(REAL, "Lift in separate later orders")
    check_result: Mapped[str] = value(REAL, "Whether the later orders confirm the pair")
    same_aisle: Mapped[bool | None] = value(REAL, "Whether both are from one aisle, if known")
