"""Order recommendations, the comparison of two order policies, and scenarios, for one M5 store."""

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from demandiq.analytics.output import save_analysis
from demandiq.charts import bar_chart, curve_chart
from demandiq.config import Assumptions, Settings
from demandiq.errors import ConfigurationError, DatasetError
from demandiq.inventory.orders import (
    NONE, RULES, Limits, choose_orders, fixed_cover_units, highest_benefit, make_limits,
    newsvendor, order_benefit, order_units, take_in_order,
)
from demandiq.inventory.pipeline import NOTE, assumption_table, calculate, prepare
from demandiq.inventory.policy import Demand
from demandiq.inventory.simulation import (
    Outcome, match_level, measure, sample_demand, simulate,
)
from demandiq.inventory.stock import SIMULATED

logger = logging.getLogger(__name__)

SEED = 42
RECENT_SALES_DAYS = 28
SERVICE_LEVELS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
COVER_WEEKS = (1, 1.5, 2, 3, 4, 6, 8, 10)
BOOTSTRAPS = 1_000
PROPOSED, FIXED, MATCHED = "proposed", "fixed cover", "fixed cover, similar stock"
COLORS = {PROPOSED: "#257de0", FIXED: "#f47230"}
PAUSED, STEADY = "with a pause in sales", "others"
MODEL_CASE, REPLAY_CASE = "simulated demand", "replayed sales"
ASSUMED = (
    "Costs, lead time, order rules and starting stock are ASSUMPTIONS, not data. Amounts are results of "
    "the calculation under these assumptions, never savings of a real business.")
METRICS = ("fill_rate", "stockout_days", "average_stock", "average_stock_value", "orders",
           "holding_cost", "ordering_cost", "lost_margin", "total_cost")


# Recommendations


def recommend_orders(settings: Settings, store: str) -> tuple[Path, str]:
    """Save a recommendation for every product; return the directory and a text summary."""
    if settings.assumptions.selling_period_days > settings.forecast_horizon:
        raise ConfigurationError(
            f"DEMANDIQ_SELLING_PERIOD_DAYS must not exceed the {settings.forecast_horizon} forecast days")
    data, assumptions = prepare(settings, store), settings.assumptions
    table = make_recommendations(data["products"], data["demand"], assumptions)
    single = newsvendor(data["products"], data["demand"], assumptions)
    simulated = (table["source"] == SIMULATED).any()
    wanted = table[table["order_units"] > 0]
    placed = wanted[wanted["decision"] == "order"]
    left = wanted[wanted["decision"] == "left out by budget"]
    rules = wanted["decided_by"].value_counts().reindex(RULES[1:], fill_value=0)
    rules = rules.rename_axis("decided_by").reset_index(name="orders")
    conflicts = table[table["conflict"] != ""]
    decisions = table["decision"].value_counts().rename_axis("decision").reset_index(name="products")
    points = [
        assumed_text(assumptions), stock_text(simulated, data["source"]),
        f"{len(wanted):,} of {len(table):,} products are due for an order: "
        f"{wanted['order_units'].sum():,.0f} units, {wanted['order_cost'].sum():,.0f} with ordering cost.",
        "What decided the quantity: " + ", ".join(
            f"{row.decided_by} {row.orders:,}" for row in rules.itertuples() if row.orders) + ".",
        f"{len(conflicts):,} products have rules that conflict and need a decision by a person: "
        f"{int(table['above_limit'].sum()):,} where the smallest order exceeds the cover limit, and "
        f"{int(table['below_point'].sum()):,} where the cover limit keeps stock below the reorder point.",
    ]
    if assumptions.order_budget is None:
        points.append("No budget is set, so every order is recommended.")
    else:
        best = highest_benefit(
            wanted["avoided_lost_sales"].to_numpy(), wanted["order_cost"].to_numpy(),
            assumptions.order_budget)
        reached = placed["avoided_lost_sales"].sum()
        points.append(
            f"Budget {assumptions.order_budget:,.0f}: {len(placed):,} orders for "
            f"{placed['order_cost'].sum():,.0f} fit, chosen by avoided lost sales per unit of cost. "
            f"{len(left):,} orders for {left['order_cost'].sum():,.0f} are left out, with "
            f"{left['avoided_lost_sales'].sum():,.0f} of expected lost sales that they would avoid, against "
            f"{reached:,.0f} for the chosen ones."
            + (f" No choice of whole orders could avoid more than {best:,.0f}, so the choice reaches at "
               f"least {reached / best:.2%} of the best possible one." if best > 0 else ""))
    points.append(
        f"Newsvendor, for one selling period of {assumptions.selling_period_days} days without a second "
        f"order: with an assumed salvage value of {assumptions.salvage_share:.0%} of unit cost, stock should "
        f"cover demand with a probability of {single['critical_ratio'].iloc[0]:.0%}.")
    charts = [
        ("Recommendations", "Number of products",
         bar_chart(decisions, "decision", "products", ",.0f"), decisions),
        ("What decided the order quantity", "Number of products due for an order",
         bar_chart(rules, "decided_by", "orders", ",.0f"), rules)]
    table = table.rename(columns={"source": "stock_source"})
    title = f"Order recommendations: M5 store {store}" + (" (simulated stock)" if simulated else "")
    return save_analysis(
        settings.inventory_dir / f"m5_{store}" / "recommendations", title, points,
        f"{ASSUMED} {NOTE}", {
            "recommendations": table.assign(**assumed_columns(assumptions)),
            "left_out": table[table["decision"] == "left out by budget"],
            "conflicts": table[table["conflict"] != ""], "decided_by": rules,
            "newsvendor": single.assign(assumed_salvage_share=assumptions.salvage_share),
            "assumptions": assumption_table(assumptions)}, charts)


def make_recommendations(
    products: pd.DataFrame, demand: Demand, assumptions: Assumptions
) -> pd.DataFrame:
    """One row per product: whether to order, how much, what decided it and why."""
    limits = make_limits(products, assumptions)
    position = products["stock_position"].to_numpy("float64")
    result = order_units(position, limits)
    units = result["units"]
    table = products[[
        "product_id", "category", "abc", "xyz", "volume", "source", "on_hand", "on_order",
        "stock_position", "reorder_point_units", "daily_demand", "protection_demand",
        "order_quantity", "price", "assumed_unit_cost", "stockout_risk_protection"]].copy()
    table["cover_limit_units"] = limits.most_units
    table["order_units"] = units
    table["order_packs"] = units / limits.pack
    table["decided_by"] = np.array(RULES)[result["rule"]]
    table["above_limit"], table["below_point"] = result["above_limit"], result["below_point"]
    table["days_of_cover_after"] = (position + units) / table["daily_demand"].where(
        table["daily_demand"] > 0)
    table["order_cost"] = (units * table["assumed_unit_cost"] + assumptions.ordering_cost).where(
        units > 0, 0.0)
    avoided = order_benefit(demand, assumptions, position, units)
    table["avoided_lost_units"] = avoided
    table["avoided_lost_sales"] = avoided * table["price"]
    decision = np.select(
        [np.isnan(position), units > 0], ["no stock record", "order"], "no order").astype(object)
    if assumptions.order_budget is not None:
        chosen = choose_orders(
            np.nan_to_num(table["avoided_lost_sales"]), np.nan_to_num(table["order_cost"]),
            assumptions.order_budget)[0]
        decision[(units > 0) & ~chosen] = "left out by budget"
    table.insert(1, "decision", decision.astype(str))
    explained = [explain(row, code, limits.pack) for row, code in zip(
        table.itertuples(), result["rule"])]
    table["reason"] = [reason for reason, _ in explained]
    table["conflict"] = [conflict for _, conflict in explained]
    return table


def explain(row, rule: int, pack: int) -> tuple[str, str]:
    """The reason for a recommendation, and the conflict between rules if there is one."""
    if row.decision == "no stock record":
        return "The stock file has no row for the product.", ""
    if row.daily_demand <= 0:
        return "No demand is expected.", ""
    stock = f"{row.stock_position:.0f} units on hand and on order"
    if rule == NONE:
        return f"{stock} are above the reorder point of {row.reorder_point_units:.0f}.", ""
    text = f"{stock} do not exceed the reorder point of {row.reorder_point_units:.0f}. "
    limit = f"cover limit of {row.cover_limit_units:.0f} units"
    if row.order_units == 0:
        return (f"{text}Nothing is ordered, because the {limit} is reached.",
                "The cover limit is not above the current stock, although an order is due.")
    text += {
        "EOQ": f"The EOQ of {row.order_quantity:.1f} decides",
        "reorder point gap": "The gap to the reorder point decides",
        "cover limit": f"The {limit} decides",
        "minimum order": "The minimum order decides",
        "pack size": f"One pack of {pack} is the smallest order",
    }[RULES[rule]]
    if RULES[rule] == "cover limit" and np.isfinite(row.order_quantity):
        text += f", because the EOQ of {row.order_quantity:.1f} would exceed it"
    if not np.isfinite(row.order_quantity):
        text += "; the EOQ is unknown without a price"
    text += f". In packs of {pack}: {row.order_units:.0f} units, for {row.days_of_cover_after:.0f} days in all."
    if row.decision == "left out by budget":
        text += (" Left out, because the budget is better used on other orders."
                 if row.order_cost > 0 else " Left out of the budget, because its cost is unknown.")
    conflicts = []
    if row.above_limit:
        conflicts.append(f"The smallest order exceeds the {limit}.")
    if row.below_point:
        conflicts.append("The cover limit keeps stock below the reorder point, so the service level is "
                         "not reached.")
    return text, " ".join(conflicts)


# Policies and the situations they are compared in


@dataclass(frozen=True)
class Stage:
    """What is known at one forecast origin."""

    demand: Demand
    inputs: pd.DataFrame
    stock: pd.DataFrame
    recent_daily: np.ndarray  # Mean daily sales of the last 28 days, for the simple policy.
    name: str = ""


@dataclass(frozen=True)
class Case:
    """Demand to run policies on, and the forecasts available along the way."""

    name: str
    demand: np.ndarray
    on_hand: np.ndarray
    on_order: np.ndarray
    products: pd.Index
    price: np.ndarray
    stages: tuple[Stage, ...]
    stage_days: int
    skip: int = 0

    def stage(self, day: int) -> int:
        """The forecast made in the evening of day 0, stage_days, 2 x stage_days ..."""
        return min(day // self.stage_days, len(self.stages) - 1)


def run_proposed(case: Case, assumptions: Assumptions, delivery_days: int | None = None) -> Outcome:
    """Run the recommended policy. Deliveries may take longer than the policy assumes."""
    limits = []
    for stage in case.stages:
        table = calculate(stage.inputs, stage.demand, stage.stock, assumptions)
        table = table.set_index("product_id", drop=False).loc[case.products]
        limits.append(make_limits(table, assumptions))
    cost = np.nan_to_num(case.price) * assumptions.unit_cost_share

    def decide(day: int, position: np.ndarray) -> np.ndarray:
        number = case.stage(day)
        units = order_units(position, limits[number])["units"]
        if assumptions.order_budget is None:
            return units
        benefit = order_benefit(case.stages[number].demand, assumptions, position, units)
        return units * choose_orders(
            benefit * np.nan_to_num(case.price), spending(units, cost, assumptions),
            assumptions.order_budget)

    return run(case, decide, assumptions, delivery_days)


def run_fixed(
    case: Case, assumptions: Assumptions, weeks: float, delivery_days: int | None = None
) -> Outcome:
    """Run the simple policy. With a budget, products with the fewest days of cover come first."""
    pack = assumptions.pack_size
    limits = Limits(None, None, None, pack, -(-assumptions.minimum_order // pack) * pack)
    cost = np.nan_to_num(case.price) * assumptions.unit_cost_share

    def decide(day: int, position: np.ndarray) -> np.ndarray:
        recent = case.stages[case.stage(day)].recent_daily
        units = fixed_cover_units(position, recent * 7 * weeks, limits)
        if assumptions.order_budget is None:
            return units
        urgency = 1 / (1 + position / np.maximum(recent, 1e-9))
        return units * take_in_order(
            np.where(units > 0, urgency, -1.0), spending(units, cost, assumptions),
            assumptions.order_budget)

    return run(case, decide, assumptions, delivery_days)


def spending(units: np.ndarray, cost: np.ndarray, assumptions: Assumptions) -> np.ndarray:
    return np.where(units > 0, units * cost + assumptions.ordering_cost, 0.0)


def run(case: Case, decide, assumptions: Assumptions, delivery_days: int | None) -> Outcome:
    lead_time = assumptions.lead_time_days if delivery_days is None else delivery_days
    return simulate(case.demand, case.on_hand, case.on_order, decide, lead_time,
                    assumptions.review_period_days, case.skip)


def model_case(data: dict, settings: Settings, factor: float = 1.0) -> Case:
    """Demand made from the forecast after the data and past errors, starting from the stock file."""
    table = data["products"]
    known = table["stock_position"].notna().to_numpy()
    if not known.any():
        raise DatasetError("The stock file covers no product")
    demand = sample_demand(
        data["forecast"]["total_quantiles"], data["forecast"]["past_totals"],
        settings.simulation_runs, settings.simulation_days, SEED, factor)
    if not known.all():
        logger.warning("%d products without a stock record are left out", (~known).sum())
    keep = data["demand"].products[known]
    stage = Stage(
        restrict(data["demand"], keep, data["forecast"]["total_quantiles"], data["forecast"]["past_totals"]),
        data["inputs"].loc[keep], data["stock"], recent_sales(data["sales"], None, keep))
    rows = table[known]
    return Case(
        MODEL_CASE, demand[:, known], rows["on_hand"].to_numpy("float64"),
        rows["on_order"].to_numpy("float64"), keep, rows["price"].to_numpy("float64"), (stage,),
        settings.forecast_horizon)


def restrict(demand: Demand, keep: pd.Index, totals: pd.DataFrame, past: pd.DataFrame) -> Demand:
    if len(keep) == len(demand.products):
        return demand
    return Demand(totals[totals["product_id"].isin(keep)], past)


def recent_sales(sales: pd.DataFrame, origin: pd.Timestamp | None, products: pd.Index) -> np.ndarray:
    """Mean daily sales of the 28 days up to the origin, or up to the last day."""
    origin = sales["date"].max() if origin is None else origin
    recent = sales[sales["is_listed"] & (sales["date"] <= origin)
                   & (sales["date"] > origin - pd.Timedelta(days=RECENT_SALES_DAYS))]
    return recent.groupby("product_id")["units_sold"].mean().reindex(products).to_numpy("float64")


def replay_case(data: dict, settings: Settings) -> Case:
    """Real sales of the backtest windows, one after the other, with the forecasts of their time.

    The first window has no earlier forecast errors, so the replay begins with the second. The final
    test period is left out. Stock starts at four weeks of recent sales, for both policies, and the
    first lead time and review period are not scored.
    """
    assumptions, horizon = settings.assumptions, settings.forecast_horizon
    past, sales = data["forecast"]["past_totals"], data["sales"]
    names = data["forecast"]["record"]["error_windows"][:-1]
    starts = [pd.Timestamp(name) for name in names[1:]]
    if any(later - earlier != pd.Timedelta(days=horizon) for earlier, later in zip(starts, starts[1:])):
        raise DatasetError("The backtest windows do not follow each other without gaps")
    dates = pd.date_range(starts[0], periods=horizon * len(starts))
    products = None
    for name in names[1:]:
        found = pd.Index(past.loc[past["window"] == name, "product_id"].unique())
        products = found if products is None else products.intersection(found)
    products = products.sort_values()
    empty = pd.DataFrame({"on_hand": [], "on_order": [], "source": []}).astype(
        {"on_hand": float, "on_order": float, "source": str}).rename_axis("product_id")
    stages = []
    for number, (name, start) in enumerate(zip(names[1:], starts), start=1):
        rows = past[(past["window"] == name) & past["product_id"].isin(products)]
        origin = start - pd.Timedelta(days=1)
        price = sales[sales["date"] == origin].set_index("product_id")["price"]
        inputs = rows.drop_duplicates("product_id").set_index("product_id")[["category", "volume"]]
        inputs = inputs.loc[products].assign(price=price.reindex(products), daily_std=0.0)
        stages.append(Stage(
            Demand(rows, past[past["window"].isin(names[:number])]), inputs, empty,
            recent_sales(sales, origin, products), name))
    real = sales[sales["date"].isin(dates) & sales["product_id"].isin(products)]
    real = real.pivot(index="product_id", columns="date", values="units_sold").loc[products, dates]
    return Case(
        REPLAY_CASE, real.to_numpy("float64")[None], np.ceil(stages[0].recent_daily * 28),
        np.zeros(len(products)), products, stages[0].inputs["price"].to_numpy("float64"),
        tuple(stages), horizon, assumptions.protection_days)


# Comparison


def simulate_policies(settings: Settings, store: str) -> tuple[Path, str]:
    """Compare the policies on simulated demand and on real past sales."""
    data, assumptions = prepare(settings, store), settings.assumptions
    simulated = (data["products"]["source"] == SIMULATED).any()
    tables = {name: [] for name in ("comparison", "difference", "tradeoff", "by_category")}
    weeks = {}
    replay = replay_case(data, settings)
    for case in (model_case(data, settings), replay):
        found = compare(case, assumptions)
        weeks[case.name] = found.pop("weeks")
        for name, table in found.items():
            tables[name].append(table.assign(demand=case.name))
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    tables["replay_periods"] = replay_periods(replay, assumptions, weeks[REPLAY_CASE])
    tables["replay_pauses"] = pauses = replay_pauses(replay, assumptions, weeks[REPLAY_CASE])
    comparison, difference = tables["comparison"], tables["difference"]
    points = [
        assumed_text(assumptions), stock_text(simulated, data["source"]),
        f"{MODEL_CASE.capitalize()}: {settings.simulation_runs} runs of {settings.simulation_days} days, "
        f"seed {SEED}. The demand is built around the forecast that the proposed policy uses, which favours "
        "it. The replay does not have this advantage.",
        f"{REPLAY_CASE.capitalize()}: real sales of {len(tables['replay_periods'])} backtest windows in "
        "sequence, with the forecasts and errors known at the time.",
    ]
    for name in (MODEL_CASE, REPLAY_CASE):
        rows = comparison[comparison["demand"] == name].set_index("policy")
        points.append(
            f"{name.capitalize()}, fill rate and average stock: " + "; ".join(
                f"{policy} {rows.loc[policy, 'fill_rate']:.1%} with "
                f"{rows.loc[policy, 'average_stock']:,.0f} units" for policy in rows.index)
            + f". Similar stock means {weeks[name]:.1f} weeks of cover.")
        points.append(verdict(name, difference[difference["demand"] == name].set_index("metric")))
    rates = pauses.set_index(["products", "policy"])["fill_rate"]
    if PAUSED in rates.index:
        points.append(
            f"In the replay, {pauses['count'].iloc[0]:,} products had no sales in the {RECENT_SALES_DAYS} days "
            f"before one of the forecasts. The simple policy does not restock them then. Their fill rate is "
            f"{rates[PAUSED, PROPOSED]:.1%} with the proposed policy and {rates[PAUSED, MATCHED]:.1%} with fixed "
            f"cover at similar stock. For all other products it is {rates[STEADY, PROPOSED]:.1%} and "
            f"{rates[STEADY, MATCHED]:.1%}.")
    tradeoff = tables["tradeoff"]
    shown = tradeoff[~tradeoff["setting"].isin([f"{level:g} weeks" for level in COVER_WEEKS if level < 3])]
    charts = [(
        f"Fill rate and stock, {name}",
        "Each point is one setting: a service level of the proposed policy, or weeks of cover from 3. Higher "
        "and further left is better", curve_chart(
            shown[shown["demand"] == name], "average_stock", "fill_rate",
            "policy", "setting", COLORS, ",.0f", ".1%", "Average units in stock"),
        tradeoff[tradeoff["demand"] == name])
        for name in (MODEL_CASE, REPLAY_CASE)]
    for name in (MODEL_CASE, REPLAY_CASE):
        rows = comparison[comparison["demand"] == name]
        charts.append((
            f"Assumed costs, {name}", "Holding, ordering and lost margin together, under the assumptions",
            bar_chart(rows, "policy", "total_cost", ",.3s"),
            rows[["policy", "holding_cost", "ordering_cost", "lost_margin", "total_cost"]]))
    assumed = assumed_columns(assumptions)
    return save_analysis(
        settings.inventory_dir / f"m5_{store}" / "simulation",
        f"Policy comparison: M5 store {store} (assumed costs and stock)", points, f"{ASSUMED} {NOTE}",
        {**{name: table.assign(**assumed) for name, table in tables.items()},
         "assumptions": assumption_table(assumptions)}, charts)


def compare(case: Case, assumptions: Assumptions) -> dict:
    """Run the policies, at their settings and at similar stock, and over a range of settings."""
    score = partial(measure, price=case.price, assumptions=assumptions)
    proposed = run_proposed(case, assumptions)
    target = score(proposed)["average_stock"].mean()
    weeks = match_level(
        lambda level: score(run_fixed(case, assumptions, level))["average_stock"].mean(), target, 8)
    outcomes = {PROPOSED: proposed, FIXED: run_fixed(case, assumptions, assumptions.fixed_cover_weeks),
                MATCHED: run_fixed(case, assumptions, weeks)}
    many = len(case.demand) > 1
    comparison, by_category = [], []
    category = case.stages[0].inputs["category"].loc[case.products].to_numpy(str)
    for name, outcome in outcomes.items():
        runs = score(outcome)
        row = {"policy": name, **runs[list(METRICS)].mean()}
        if many:
            row |= {f"{metric}_{end}": runs[metric].quantile(level)
                    for metric in METRICS for end, level in (("low", 0.05), ("high", 0.95))}
        comparison.append(row)
        for kind in np.unique(category):
            part = score(outcome, products=np.flatnonzero(category == kind))
            by_category.append({"policy": name, "category": kind, **part[list(METRICS)].mean()})
    tradeoff = [
        {"policy": PROPOSED, "setting": f"{level:.0%}",
         **score(run_proposed(case, replace(assumptions, service_level=level)))[list(METRICS)].mean()}
        for level in SERVICE_LEVELS]
    tradeoff += [
        {"policy": FIXED, "setting": f"{level:g} weeks",
         **score(run_fixed(case, assumptions, level))[list(METRICS)].mean()} for level in COVER_WEEKS]
    return {"comparison": pd.DataFrame(comparison), "tradeoff": pd.DataFrame(tradeoff),
            "by_category": pd.DataFrame(by_category), "weeks": weeks,
            "difference": differences(score, proposed, outcomes[MATCHED], len(case.products), many)}


def differences(
    score: Callable, proposed: Outcome, other: Outcome, products: int, many: bool
) -> pd.DataFrame:
    """Proposed minus simple policy at similar stock, with a range.

    Over many runs, the range holds 90% of the runs, each with the same demand for both policies.
    The replay is a single run, so its 95% range comes from drawing the products again.
    """
    if many:
        samples = (score(proposed) - score(other))[list(METRICS)]
        middle, ends, meaning = samples.mean(), (0.05, 0.95), "90% of runs"
    else:
        random = np.random.default_rng(SEED)
        middle = (score(proposed) - score(other))[list(METRICS)].iloc[0]
        samples = pd.concat([
            score(proposed, products=drawn) - score(other, products=drawn)
            for drawn in random.integers(products, size=(BOOTSTRAPS, products))])[list(METRICS)]
        ends, meaning = (0.025, 0.975), "95% range over products"
    return pd.DataFrame({
        "metric": METRICS, "difference": middle.to_numpy(), "low": samples.quantile(ends[0]).to_numpy(),
        "high": samples.quantile(ends[1]).to_numpy(), "range": meaning})


def verdict(name: str, difference: pd.DataFrame) -> str:
    """Say plainly whether the proposed policy did better at similar stock."""
    def compare_metric(metric, better_if_higher):
        row = difference.loc[metric]
        if row["low"] <= 0 <= row["high"]:
            return "no clear difference in"
        return "a better" if (row["difference"] > 0) == better_if_higher else "a WORSE"

    fill, lost, total, holding, ordering = (difference.loc[metric] for metric in (
        "fill_rate", "lost_margin", "total_cost", "holding_cost", "ordering_cost"))
    return (
        f"{name.capitalize()}, at similar stock, the proposed policy has {compare_metric('fill_rate', True)} "
        f"fill rate ({fill['difference'] * 100:+.2f} points, {fill['low'] * 100:+.2f} to "
        f"{fill['high'] * 100:+.2f}, {fill['range']}) and {compare_metric('total_cost', False)} assumed "
        f"total cost ({total['difference']:+,.0f}, {total['low']:+,.0f} to {total['high']:+,.0f}). Of this, "
        f"ordering is {ordering['difference']:+,.0f}, holding {holding['difference']:+,.0f} and lost margin "
        f"{lost['difference']:+,.0f}. The ordering part depends directly on the assumed cost per order.")


def replay_pauses(case: Case, assumptions: Assumptions, weeks: float) -> pd.DataFrame:
    """The replay for products with and without a pause in sales before one of the forecasts."""
    paused = np.any([stage.recent_daily == 0 for stage in case.stages], axis=0)
    rows = []
    for policy, outcome in ((PROPOSED, run_proposed(case, assumptions)),
                            (MATCHED, run_fixed(case, assumptions, weeks))):
        for name, group in ((PAUSED, paused), (STEADY, ~paused)):
            if group.any():
                part = measure(outcome, case.price, assumptions, np.flatnonzero(group)).iloc[0]
                rows.append({"products": name, "count": group.sum(), "policy": policy,
                             **part[["demand_units", "lost_units", *METRICS]]})
    return pd.DataFrame(rows)


def replay_periods(case: Case, assumptions: Assumptions, weeks: float) -> pd.DataFrame:
    """Fill rate and stock of the replay in each backtest window."""
    rows = [{"window": stage.name} for stage in case.stages]
    for policy, runner in ((PROPOSED, partial(run_proposed, assumptions=assumptions)),
                           (MATCHED, partial(run_fixed, assumptions=assumptions, weeks=weeks))):
        # Totals up to the end of each window; differences give the window itself.
        before = {"demand": 0.0, "lost": 0.0, "stock": 0.0, "days": 0}
        for number, row in enumerate(rows, start=1):
            part = replace(case, demand=case.demand[:, :, :number * case.stage_days])
            outcome = runner(part)
            now = {"demand": outcome.demand.sum(), "lost": outcome.lost.sum(),
                   "stock": outcome.stock_days.sum(), "days": outcome.days}
            change = {key: now[key] - before[key] for key in now}
            row[f"{policy}: fill rate"] = 1 - change["lost"] / change["demand"]
            row[f"{policy}: average stock"] = change["stock"] / change["days"]
            before = now
    return pd.DataFrame(rows)


# Scenarios


def run_scenarios(settings: Settings, store: str) -> tuple[Path, str]:
    """Run both policies on the same simulated demand under changed conditions."""
    data, base = prepare(settings, store), settings.assumptions
    simulated = (data["products"]["source"] == SIMULATED).any()
    case = model_case(data, settings)
    first = run_proposed(case, base)
    reviews = len(range(0, settings.simulation_days, max(base.review_period_days, 1)))
    cost = np.nan_to_num(case.price) * base.unit_cost_share
    spent = ((first.units_ordered * cost).sum() + first.orders.sum() * base.ordering_cost) / (
        len(case.demand) * reviews)
    budget = float(np.round(spent / 2, -2)) or float(spent / 2)
    late = base.lead_time_days * 2
    scenarios = [
        ("Base", "as assumed", base, 1.0, None),
        ("Demand +20%", "not foreseen by either policy", base, 1.2, None),
        ("Demand -20%", "not foreseen by either policy", base, 0.8, None),
        (f"Lead time {late} days, planned", "the proposed policy knows it",
         replace(base, lead_time_days=late), 1.0, None),
        (f"Lead time {late} days, unplanned", "both policies expect the usual lead time", base, 1.0, late),
        ("Service level 90%", "", replace(base, service_level=0.90), 1.0, None),
        ("Service level 99%", "", replace(base, service_level=0.99), 1.0, None),
        (f"Budget {budget:,.0f} per review", "half of the mean spending of the proposed policy",
         replace(base, order_budget=budget), 1.0, None),
        ("Holding cost doubled", "", replace(base, holding_rate=base.holding_rate * 2), 1.0, None),
        ("Ordering cost a fifth", "", replace(base, ordering_cost=base.ordering_cost / 5), 1.0, None),
    ]
    rows, left_out, cases = [], [], {1.0: case}
    for name, meaning, assumptions, factor, delivery in scenarios:
        if assumptions.protection_days > settings.forecast_horizon:
            left_out.append(name)
            continue
        if factor not in cases:
            # The same seed: runs differ from the base only by the factor.
            cases[factor] = model_case(data, settings, factor)
        for policy, outcome in (
            (PROPOSED, run_proposed(cases[factor], assumptions, delivery)),
            (FIXED, run_fixed(cases[factor], assumptions, assumptions.fixed_cover_weeks, delivery))):
            runs = measure(outcome, case.price, assumptions)
            rows.append({
                "scenario": name, "note": meaning, "policy": policy, **runs[list(METRICS)].mean(),
                "fill_rate_low": runs["fill_rate"].quantile(0.05),
                "fill_rate_high": runs["fill_rate"].quantile(0.95),
                "total_cost_low": runs["total_cost"].quantile(0.05),
                "total_cost_high": runs["total_cost"].quantile(0.95)})
        logger.info("Scenario finished: %s", name)
    table = pd.DataFrame(rows)
    chosen = table[table["policy"] == PROPOSED].set_index("scenario")
    others = chosen.drop(index="Base")
    change = (others["fill_rate"] - chosen.loc["Base", "fill_rate"]).rename("change").reset_index()
    points = [
        assumed_text(base), stock_text(simulated, data["source"]),
        f"{settings.simulation_runs} runs of {settings.simulation_days} days, seed {SEED}, with the same "
        "random numbers in every scenario.",
        f"Base: the proposed policy meets {chosen.loc['Base', 'fill_rate']:.1%} of demand with "
        f"{chosen.loc['Base', 'average_stock']:,.0f} units on average.",
        f"The largest fall in its fill rate comes with \"{change.loc[change['change'].idxmin(), 'scenario']}\" "
        f"({change['change'].min() * 100:+.1f} points).",
        "The policies hold different amounts of stock here. The `simulate` command compares them at similar "
        "stock.",
    ]
    simple = table[table["policy"] == FIXED].set_index("scenario")
    for metric, meaning, sign in (("fill_rate", "lower fill rate", 1), ("stockout_days", "more stockout days", -1),
                                  ("total_cost", "higher assumed total cost", -1)):
        worse = [name for name in chosen.index
                 if sign * chosen.loc[name, metric] < sign * simple.loc[name, metric]]
        points.append(f"Scenarios where the proposed policy has a {meaning} than fixed cover: "
                      f"{', '.join(worse) or 'none'}.".replace("a more", "more"))
    if left_out:
        points.append(f"Left out, because lead time and review period exceed the forecast: {', '.join(left_out)}.")
    charts = [
        ("Change in fill rate, proposed policy", "Percentage points against the base scenario",
         bar_chart(change, "scenario", "change", "+.1%", horizontal=True), change)]
    charts += [(
        f"Assumed total cost, {policy}", "Holding, ordering and lost margin, under each scenario's own costs",
        bar_chart(part, "scenario", "total_cost", ",.3s", horizontal=True),
        part[["scenario", "holding_cost", "ordering_cost", "lost_margin", "total_cost"]])
        for policy, part in table.groupby("policy", sort=False)]
    return save_analysis(
        settings.inventory_dir / f"m5_{store}" / "scenarios",
        f"Scenarios: M5 store {store} (assumed costs and stock)", points, f"{ASSUMED} {NOTE}",
        {"scenarios": table, "assumptions": assumption_table(base)}, charts)


# Labels


def assumed_columns(assumptions: Assumptions) -> dict:
    return {f"assumed_{name}": value for name, value in asdict(assumptions).items()}


def assumed_text(assumptions: Assumptions) -> str:
    limit = assumptions.order_budget
    return (
        f"ASSUMPTIONS, not in the M5 data: lead time {assumptions.lead_time_days} days, review every "
        f"{assumptions.review_period_days} days, service level {assumptions.service_level:.0%}, ordering cost "
        f"{assumptions.ordering_cost:.2f}, holding cost {assumptions.holding_rate:.0%} of unit cost a year, "
        f"unit cost {assumptions.unit_cost_share:.0%} of price, packs of {assumptions.pack_size}, minimum order "
        f"{assumptions.minimum_order}, cover limit {assumptions.cover_limit_days} days "
        f"({assumptions.cover_limit_days_food} for food), "
        + ("no budget." if limit is None else f"budget {limit:,.0f} per review."))


def stock_text(simulated: bool, source: Path) -> str:
    return (f"SIMULATED STOCK, not real: current stock comes from {source.name} and was made up."
            if simulated else f"Current stock comes from {source.name}.")
