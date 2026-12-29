"""Customer, return, basket and reorder analyses, against results calculated by hand."""

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import MARKET_COMMANDS, main
from demandiq.analytics import baskets, clustering, customers
from demandiq.ingestion.analyses import supported_analyses
from demandiq.ingestion.registry import DATASETS

REFERENCE = pd.Timestamp("2030-04-11")


def make_lines(*rows):
    """Lines from (invoice, code, quantity, date, price, customer), typed as in the real file."""
    frame = pd.DataFrame(rows, columns=[
        "invoice_id", "stock_code", "quantity", "invoiced_at", "unit_price", "customer_id"])
    frame["invoiced_at"] = pd.to_datetime(frame["invoiced_at"])
    frame["description"] = "Item " + frame["stock_code"]
    frame["code_type"] = np.where(frame["stock_code"] == "POST", "shipping", "product")
    cancelled = frame["invoice_id"].str.startswith("C")
    adjusted = ~cancelled & (frame["quantity"] < 0)
    frame["line_type"] = np.select(
        [cancelled, adjusted], ["cancellation", "stock_adjustment"], "sale")
    frame["is_return"] = cancelled & (frame["quantity"] < 0)
    text = ["invoice_id", "stock_code", "description", "customer_id", "code_type", "line_type"]
    return frame.astype(dict.fromkeys(text, "string"))


LINES = make_lines(
    # Ann: two orders, and one of the ten items of the first is returned.
    ("1", "10001", 10, "2030-01-05 10:00", 2.0, "ann"),
    ("1", "POST", 1, "2030-01-05 10:00", 5.0, "ann"),
    ("C2", "10001", -1, "2030-01-20 10:00", 2.0, "ann"),
    ("3", "10002", 3, "2030-03-10 10:00", 4.0, "ann"),
    # Bob: the second order is cancelled completely, so only January counts.
    ("4", "10001", 5, "2030-01-31 23:00", 2.0, "bob"),
    ("5", "10003", 100, "2030-04-10 09:00", 9.0, "bob"),
    ("C6", "10003", -100, "2030-04-10 09:15", 9.0, "bob"),
    # Cat: returns something bought before the data begins.
    ("C7", "10004", -2, "2030-02-01 09:00", 3.0, "cat"),
    # Dan: one order with a free item, and a later order of free items only.
    ("8", "10001", 1, "2030-02-15 09:00", 2.0, "dan"),
    ("8", "10002", 1, "2030-02-15 09:00", 0.0, "dan"),
    ("9", "10002", 1, "2030-04-01 09:00", 0.0, "dan"),
    # No customer.
    ("10", "10002", 7, "2030-03-01 09:00", 4.0, None),
    ("11", "10002", -4, "2030-03-02 09:00", 0.0, None),
)


@pytest.fixture
def kept():
    return customers.customer_lines(LINES)[0]


def test_reference_date_is_the_day_after_the_last_transaction():
    assert customers.reference_date(LINES) == REFERENCE


def test_exclusions_are_counted_with_their_value():
    kept, exclusions = customers.customer_lines(LINES)
    rows = exclusions.set_index("step")
    # Net: 20 + 5 - 2 + 12 + 10 + 900 - 900 - 6 + 2 + 28 = 69.
    assert rows["lines"].tolist() == [13, 1, 2, 0, 10]
    assert rows["net_value"].tolist() == [69, 5, 28, 0, 36]
    assert rows.loc["Used for customers", ["sales_value", "cancelled_value"]].tolist() == [944, -908]
    assert rows["share_of_net_value"].iloc[-1] == pytest.approx(36 / 69)
    assert not kept["customer_id"].isna().any()
    assert set(kept["code_type"]) == {"product"}


def test_rfm_by_hand(kept):
    table = customers.rfm(kept, REFERENCE).set_index("customer_id")
    # Cat has no purchase in the data. Bob's cancelled order adds no recency, order or value.
    assert table.index.tolist() == ["ann", "bob", "dan"]
    assert table["recency"].tolist() == [32, 70, 55]
    assert table["frequency"].tolist() == [2, 1, 1]
    assert table["monetary"].tolist() == [30, 10, 2]
    assert table["sales_value"].tolist() == [32, 910, 2]
    assert table["cancelled_value"].tolist() == [-2, -900, 0]


def test_cancellations_match_the_latest_earlier_identical_sale_once():
    lines = make_lines(
        ("1", "10001", 5, "2030-01-01", 2.0, "ann"),
        ("2", "10001", 5, "2030-01-02", 2.0, "ann"),
        ("C3", "10001", -5, "2030-01-03", 2.0, "ann"),
        ("4", "10001", 5, "2030-01-04", 2.0, "ann"),  # After the cancellation.
        ("C5", "10001", -5, "2030-01-05", 1.0, "ann"),  # Another price.
        ("C6", "10001", -5, "2030-01-05", 2.0, "bob"),  # Another customer.
        ("C7", "10001", -4, "2030-01-05", 2.0, "ann"),  # Only part of an order.
    )
    assert customers.find_reversed(lines).tolist() == [
        False, True, True, False, False, False, False]


def test_partly_cancelled_order_still_counts():
    lines = make_lines(
        ("1", "10001", 5, "2030-01-01", 2.0, "ann"), ("1", "10002", 1, "2030-01-01", 3.0, "ann"),
        ("C2", "10001", -5, "2030-01-02", 2.0, "ann"))
    table = customers.rfm(customers.customer_lines(lines)[0], REFERENCE)
    assert table[["frequency", "monetary"]].iloc[0].tolist() == [1, 3]


def test_segment_rules_and_their_limits():
    rows = [  # recency, days since first purchase, orders, net value, segment
        (90, 90, 12, 999, "New"), (90, 91, 10, 999, "Champions"), (10, 400, 10, 1, "Loyal"),
        (90, 400, 4, 1, "Loyal"), (90, 400, 3, 1, "Occasional"), (91, 400, 4, 1, "At risk"),
        (365, 400, 4, 1, "At risk"), (365, 400, 3, 1, "Cooling off"), (366, 400, 50, 1, "Lost"),
        (366, 366, 1, 1, "Lost"),
    ]
    table = pd.DataFrame(rows, columns=["recency", "age", "frequency", "monetary", "expected"])
    table["first_purchase"] = REFERENCE - pd.to_timedelta(table["age"], unit="D")
    result = customers.assign_segments(table, REFERENCE)
    assert result.tolist() == table["expected"].tolist()
    assert set(result) == set(customers.SEGMENTS)


def test_retention_by_hand(kept):
    table = customers.retention(customers.purchases(kept), LINES["invoiced_at"].max())
    rows = table.set_index(["cohort", "months_since"])
    # January: Ann and Bob. Ann buys again in March; Bob's April order was cancelled.
    assert rows.loc["2030-01", "active"].tolist() == [2, 0, 1, 0]
    assert rows.loc["2030-01", "retention"].tolist() == [1, 0, 0.5, 0]
    # February: Dan, whose later order was free.
    assert rows.loc["2030-02", "active"].tolist() == [1, 0, 0]
    # The data ends on 10 April, so April is incomplete.
    assert rows.loc["2030-01", "is_complete"].tolist() == [True, True, True, False]
    average = customers.average_retention(table).set_index("months_since")
    assert average["cohorts"].to_dict() == {0: 2, 1: 2, 2: 1}
    assert average["retention"].to_dict() == {0: 1, 1: 0, 2: 0.5}


def test_last_month_is_complete_when_the_data_covers_it(kept):
    orders = customers.purchases(kept)
    table = customers.retention(orders, pd.Timestamp("2030-04-30 17:00"))
    assert table["is_complete"].all()
    december = customers.retention(orders, pd.Timestamp("2030-12-30"))
    assert december["is_complete"].sum() == len(december) - 2


def test_product_performance_and_returns_by_hand():
    lines = pd.concat([LINES, make_lines(("12", "10002a", 1, "2030-03-03", 4.0, None),
                                         ("13", "10002A", 1, "2030-03-04", 4.0, None))])
    table = customers.product_performance(lines).set_index("product")
    assert "POST" not in table.index
    first = table.loc["10001"]
    assert first[["orders", "units_sold", "units_returned", "return_lines"]].tolist() == [3, 16, 1, 1]
    assert first["net_revenue"] == 30
    assert first["return_rate"] == 1 / 16
    # Sales without a customer count; free units and stock adjustments do not.
    assert table.loc["10002", ["units_sold", "net_revenue"]].tolist() == [10, 40]
    assert table.loc["10002A", "orders"] == 2  # Codes that differ only in case.
    assert table.loc["10003", ["return_rate", "largest_return_share"]].tolist() == [1, 1]
    assert table.loc["10004", "net_revenue"] == -6
    assert np.isnan(table.loc["10004", "return_rate"])


# Clusters

def make_customers(groups=((5, 20, 5000), (200, 5, 800), (500, 1, 100)), size=30):
    random = np.random.default_rng(4)
    rows = [np.array(group) * random.uniform(0.8, 1.2, (size, 3)) for group in groups]
    table = pd.DataFrame(np.concatenate(rows), columns=["recency", "frequency", "monetary"])
    return table.assign(customer_id=[f"c{i}" for i in range(len(table))])


def test_features_are_standardised_logarithms():
    table = pd.DataFrame({"recency": [0, np.e - 1], "frequency": [3, 3], "monetary": [-50, 0]})
    np.testing.assert_allclose(clustering.scale(table), [[-1, 0, 0], [1, 0, 0]], atol=1e-12)


def test_clear_groups_are_found_and_reproducible():
    table = make_customers()
    features = clustering.scale(table)
    comparison = clustering.compare_counts(features, range(2, 6), range(3))
    pd.testing.assert_frame_equal(
        comparison, clustering.compare_counts(features, range(2, 6), range(3)))
    assert clustering.choose_count(comparison) == 3
    labels = clustering.assign_clusters(table, features, 3)
    assert labels.tolist() == [1] * 30 + [2] * 30 + [3] * 30  # Highest value first.
    assert labels.equals(clustering.assign_clusters(table, features, 3))


def test_cluster_choice_follows_the_rules():
    table = pd.DataFrame({
        "clusters": [2, 3, 4, 5], "silhouette": [0.9, 0.5, 0.6, 0.4],
        "is_eligible": [False, True, False, True]})
    assert clustering.choose_count(table) == 3
    assert clustering.choose_count(table.assign(is_eligible=False)) == 2


def test_very_large_buyers_are_outliers():
    table = make_customers()
    table.loc[0, ["frequency", "monetary"]] = [5000, 9e7]
    outliers = clustering.find_outliers(clustering.scale(table))
    assert outliers.nonzero()[0].tolist() == [0]


# Baskets

def make_items(*orders):
    return pd.DataFrame(
        [(number, product) for number, order in enumerate(orders, 1) for product in order],
        columns=["order_id", "product_id"]).astype("int32")


ORDERS = make_items([1, 2], [1, 2, 3], [2, 1], [1], [3], [3, 9], [2, 3], [4], [4], [4])


def test_support_confidence_and_lift_by_hand():
    pairs = baskets.product_pairs(ORDERS, min_orders=2)
    # Of ten orders, four have 1, four have 2, four have 3; three have both 1 and 2.
    assert pairs[["product_a", "product_b"]].to_numpy().tolist() == [[1, 2], [2, 3]]
    assert pairs["orders_both"].tolist() == [3, 2]
    assert pairs["support"].tolist() == [0.3, 0.2]
    assert pairs["confidence_a_to_b"].tolist() == [0.75, 0.5]
    assert pairs["confidence_b_to_a"].tolist() == [0.75, 0.5]
    assert pairs["lift"].tolist() == pytest.approx([0.3 / (0.4 * 0.4), 0.2 / (0.4 * 0.4)])


def test_confidence_depends_on_the_direction():
    row = baskets.product_pairs(make_items([1, 2], [1], [1], [1]), min_orders=1).iloc[0]
    assert (row["confidence_a_to_b"], row["confidence_b_to_a"], row["lift"]) == (0.25, 1, 1)


def test_rare_pairs_are_left_out():
    assert len(baskets.product_pairs(ORDERS, min_orders=1)) == 4
    assert len(baskets.product_pairs(ORDERS, min_orders=3)) == 1
    assert baskets.product_pairs(ORDERS, min_orders=5).empty


def test_pairs_match_direct_counting():
    random = np.random.default_rng(8)
    items = make_items(*(random.choice(12, random.integers(1, 7), replace=False) for _ in range(300)))
    expected = {}
    for _, order in items.groupby("order_id")["product_id"]:
        for a in order:
            for b in order:
                if a < b:
                    expected[a, b] = expected.get((a, b), 0) + 1
    pairs = baskets.product_pairs(items, min_orders=20)
    found = {(row.product_a, row.product_b): row.orders_both for row in pairs.itertuples()}
    assert found == {pair: count for pair, count in expected.items() if count >= 20}
    shuffled = baskets.product_pairs(items.sample(frac=1, random_state=1), min_orders=20)
    pd.testing.assert_frame_equal(pairs, shuffled)


def test_pairs_are_checked_in_other_orders():
    prior = make_items(*[[1, 2]] * 20, *[[3, 4]] * 20, *[[5, 6]] * 20, *[[7]] * 40)
    pairs = baskets.product_pairs(prior, min_orders=20)
    train = make_items(*[[1, 2]] * 20, *[[3], [4]] * 20, *[[5, 6]] * 1, *[[5], [6]] * 4, *[[7]] * 31)
    checked = baskets.check_pairs(pairs, train).set_index("product_a")
    assert checked.loc[1, "check_lift"] == 100 / 20
    assert checked["check"].to_dict() == {1: "confirmed", 3: "not confirmed", 5: "same direction"}
    assert checked.loc[3, "check_orders_both"] == 0
    # With few orders to check in, nothing is claimed either way.
    few = baskets.check_pairs(pairs, make_items([1, 2], [3], [4]))
    assert set(few["check"]) == {"too few orders"}


def test_unknown_aisles_are_not_compared():
    pairs = pd.DataFrame({"product_a": [1, 1, 1], "product_b": [2, 3, 4]})
    products = pd.DataFrame({
        "product_id": [1, 2, 3, 4], "product_name": list("ABCD"),
        "aisle": ["fruit", "fruit", "bread", "missing"]})
    named = baskets.name_pairs(pairs, products)
    assert named["name_b"].tolist() == ["B", "C", "D"]
    assert named["same_aisle"].astype(object).tolist() == [True, False, pd.NA]


# Reorders

def test_reorder_rates_by_hand():
    items = pd.DataFrame({
        "order_id": [1, 1, 2, 2, 3], "product_id": [1, 2, 1, 3, 1],
        "reordered": [False, False, True, False, True]})
    products = pd.DataFrame({
        "product_id": [1, 2, 3, 4], "product_name": list("ABCD"), "aisle": ["x", "x", "y", "y"],
        "department": ["d"] * 4})
    rates = baskets.reorder_rates(items, products)
    assert rates["product_name"].tolist() == ["A", "B", "C"]
    assert rates["reorder_rate"].tolist() == [2 / 3, 0, 0]
    assert rates["users"].tolist() == [1, 1, 1]
    aisles = baskets.reorder_rates_by(rates, "aisle").set_index("aisle")
    assert aisles["reorder_rate"].to_dict() == {"x": 0.5, "y": 0}  # Items, not products, count.
    assert baskets.reorder_rates_by(rates, "department")["reorder_rate"].tolist() == [0.4]
    assert baskets.basket_sizes(items).tolist() == [2, 2, 1]


def test_basket_sizes_and_capped_days():
    sizes = baskets.size_distribution(pd.Series([1, 2, 5, 6, 20, 21, 31, 145]))
    assert sizes["orders"].tolist() == [1, 2, 1, 1, 1, 2]
    orders = pd.DataFrame({"days_since_prior_order": pd.array([None, 0, 7, 30, 30], "Int8")})
    days = baskets.days_distribution(orders).set_index("days")
    assert len(days) == 31
    assert days.loc["30 or more", "share_of_orders"] == 0.5  # First orders are left out.
    assert days["orders"].sum() == 4


# Commands

@pytest.fixture
def processed(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(baskets, "MIN_PAIR_ORDERS", 2)
    monkeypatch.setattr(baskets, "MIN_PRODUCT_ITEMS", 2)
    monkeypatch.setattr(customers, "MIN_PRODUCT_ORDERS", 2)
    folder = tmp_path / "processed"
    folder.mkdir()
    random = np.random.default_rng(2)
    more = [
        (str(100 + i), "10001", int(random.integers(1, 50)),
         f"2030-0{random.integers(1, 5)}-0{random.integers(1, 10)}", 2.0, f"c{i % 30}")
        for i in range(120)]
    pd.concat([LINES, make_lines(*more)], ignore_index=True).to_parquet(
        folder / "online_retail_ii.parquet")
    prior = ORDERS.assign(order_set="prior", reordered=ORDERS["order_id"] % 2 == 0)
    train = make_items([1, 2], [1, 3]).assign(order_set="train", reordered=True)
    train["order_id"] += 100
    pd.concat([prior, train]).to_parquet(folder / "instacart_order_items.parquet")
    pd.DataFrame({
        "order_id": [*range(1, 11), 101, 102], "order_number": [1, 2] * 6,
        "days_since_prior_order": pd.array([None, 30] * 6, "Int8"),
    }).to_parquet(folder / "instacart_orders.parquet")
    pd.DataFrame({
        "product_id": [1, 2, 3, 4, 9], "product_name": ["A", "B", "C", "D", "E"],
        "aisle": ["x", "x", "y", "missing", "y"], "department": ["d", "d", "d", "missing", "e"],
    }).to_parquet(folder / "instacart_products.parquet")
    return tmp_path


@pytest.mark.parametrize("command, directory, tables", [
    ("segment-customers", "online_retail_ii/segments",
     ["customers", "segments", "clusters", "cluster_choice", "segments_by_cluster", "exclusions"]),
    ("retention", "online_retail_ii/retention", ["cohorts", "average"]),
    ("returns", "online_retail_ii/returns", ["products", "highest_return_rates"]),
    ("baskets", "instacart/baskets", ["pairs"]),
    ("reorders", "instacart/reorders", ["products", "departments", "aisles", "basket_sizes"]),
])
def test_commands_save_reproducible_reports(processed, capsys, command, directory, tables):
    dataset = directory.split("/")[0]
    folder = processed / "reports" / directory
    results = []
    for _ in range(2):
        assert main([command, "--dataset", dataset]) == 0
        results.append({path.name: path.read_bytes() for path in folder.glob("*.csv")}
                       | {"summary": (folder / "summary.md").read_bytes()})
    assert results[0] == results[1]
    assert {f"{table}.csv" for table in tables} <= set(results[0])
    output = capsys.readouterr().out
    assert "not causes" in output and "any other dataset" in output
    assert "<h2>" in (folder / "report.html").read_text(encoding="utf-8")


def test_dataset_may_come_from_configuration(processed, monkeypatch):
    monkeypatch.setenv("DEMANDIQ_DATASET", "instacart")
    assert main(["reorders"]) == 0


@pytest.mark.parametrize("command", list(MARKET_COMMANDS))
def test_unsupported_datasets_are_refused(processed, capsys, command):
    analysis, dataset, *_ = MARKET_COMMANDS[command]
    others = [name for name in DATASETS if analysis not in supported_analyses(name)]
    assert len(others) >= 2
    for other in others:
        assert main([command, "--dataset", other]) == 1
        error = capsys.readouterr().err
        assert f"{other} does not support {analysis}" in error
        assert dataset in error


def test_supported_but_not_implemented_dataset(processed, capsys):
    assert main(["baskets", "--dataset", "online_retail_ii"]) == 1
    assert "baskets reads instacart only" in capsys.readouterr().err
    assert main(["segment-customers", "--dataset", "instacart"]) == 1
    assert "no dates, prices or quantities" in capsys.readouterr().err


@pytest.mark.parametrize("command, dataset", [
    ("returns", "online_retail_ii"), ("baskets", "instacart")])
def test_missing_conversion_names_the_command(tmp_path, monkeypatch, capsys, command, dataset):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    assert main([command, "--dataset", dataset]) == 1
    assert f"Run `python -m demandiq ingest --dataset {dataset}` first" in capsys.readouterr().err


def test_no_frequent_pairs_is_an_error(processed, monkeypatch, capsys):
    monkeypatch.setattr(baskets, "MIN_PAIR_ORDERS", 50)
    assert main(["baskets", "--dataset", "instacart"]) == 1
    assert "No two products were ordered together in at least 50 orders" in capsys.readouterr().err
