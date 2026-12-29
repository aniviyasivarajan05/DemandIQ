"""Price elasticity and promotion analyses, on synthetic data with known effects."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from demandiq.__main__ import main
from demandiq.analytics import pricing, promotions
from demandiq.analytics.effects import fit_effects
from demandiq.charts import interval_chart
from demandiq.errors import DatasetError

START = pd.Timestamp("2011-01-29")  # A Saturday, the first day of an M5 week.
WEEKS = 212  # The last four are the test period.


def make_sales(products, seed=0, weeks=WEEKS):
    """Daily M5 rows from {name: (department, elasticity, weekly units, price per week)}."""
    random = np.random.default_rng(seed)
    days = weeks * 7
    dates = pd.date_range(START, periods=days)
    week = np.arange(days) // 7
    event = np.where(np.arange(days) % 45 == 0, "National", None)
    snap = dates.day <= 10
    season = np.exp(0.3 * np.sin(2 * np.pi * week / 52) + 0.2 * pd.notna(event) + 0.1 * snap)
    frames = []
    for name, (department, elasticity, units, prices) in products.items():
        price = np.asarray(prices, dtype=float)[week]
        mean = units / 7 * season * (price / np.median(price)) ** elasticity
        frames.append(pd.DataFrame({
            "date": dates, "product_id": name, "department": department,
            "units_sold": random.poisson(mean).astype(float), "price": price,
            "event_type_1": event, "event_type_2": None, "snap": snap, "is_listed": True}))
    return pd.concat(frames, ignore_index=True)


def steps(random, weeks=WEEKS, length=13, spread=0.12):
    levels = 5 * np.exp(random.normal(0, spread, weeks // length + 1))
    return np.repeat(np.round(levels, 2), length)[:weeks]


def analyse(sales):
    weekly, calendar = pricing.weekly_sales(sales)
    history, _ = pricing.price_history(weekly)
    return pricing.product_elasticities(weekly, calendar, history).set_index("product_id")


@pytest.fixture(scope="module")
def sales():
    random = np.random.default_rng(1)
    products = {f"FOODS_{i:02}": ("FOODS_1", -2.0, 60, steps(random)) for i in range(12)}
    # Fewer than one unit a week, so most weeks have no sales.
    products |= {f"HOBBIES_{i:02}": ("HOBBIES_1", -1.0, 0.8, steps(random)) for i in range(40)}
    products["CONSTANT"] = ("FOODS_1", 0, 60, np.full(WEEKS, 5.0))
    products["ONE_CHANGE"] = ("FOODS_1", -2.0, 60, np.repeat([5.0, 6.0], WEEKS // 2))
    products["WRONG_SIGN"] = ("ODD", 2.0, 60, steps(random))
    products["EXTREME"] = ("ODD", -9.0, 60, steps(random))
    return make_sales(products)


@pytest.fixture(scope="module")
def products(sales):
    return analyse(sales)


# Regression


def test_regression_matches_statsmodels():
    random = np.random.default_rng(3)
    count, periods = 8, 60
    product, week = np.repeat(np.arange(count), periods), np.tile(np.arange(periods), count)
    x = np.repeat(random.normal(0, 0.15, (count, 6)), 10, axis=1).ravel()
    y = random.poisson(np.exp(0.2 + np.sin(week / 8) - 1.5 * x))
    assert (y == 0).any()
    levels = pd.get_dummies(product).to_numpy(float)
    design = np.column_stack([
        x, levels, levels * (week / periods)[:, None], pd.get_dummies(week).to_numpy(float)[:, 2:]])
    expected = sm.GLM(y, design, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": product, "use_correction": False}, tol=1e-12)
    found = fit_effects(y, x, [product, week], [product], week / periods)
    assert found.coefficients[0] == pytest.approx(expected.params[0], abs=1e-5)
    assert found.errors[0] == pytest.approx(
        expected.bse[0] * np.sqrt(count / (count - 1)), rel=1e-3)


def test_regression_intervals_contain_the_known_effect():
    inside = 0
    for seed in range(40):
        random = np.random.default_rng(seed)
        product, week = np.repeat(np.arange(40), 60), np.tile(np.arange(60), 40)
        x = np.repeat(random.normal(0, 0.15, (40, 6)), 10, axis=1).ravel()
        y = random.poisson(np.exp(random.normal(0, 1, 40)[product] + np.sin(week / 8) - 1.5 * x))
        found = fit_effects(y, x, [product, week], [product])
        inside += abs(found.coefficients[0] + 1.5) <= 1.96 * found.errors[0]
    assert inside >= 34


def test_groups_without_sales_or_variation():
    group = np.repeat([0, 1, 2], 20)
    x = np.tile(np.arange(20) / 10, 3)
    y = np.where(group == 2, 0, 3 + np.arange(60) % 3)
    assert fit_effects(y, x, [group], [group]).rows == 40
    with pytest.raises(DatasetError, match="too little variation"):
        fit_effects(y, group.astype(float), [group], [group])
    with pytest.raises(DatasetError, match="no sales"):
        fit_effects(np.zeros(60), x, [group], [group])


# Prices


def test_test_period_incomplete_weeks_and_unlisted_weeks_are_left_out():
    data = make_sales({"A": ("D", -1, 20, np.full(20, 2.0))}, weeks=20).iloc[:-3]
    data.loc[data.index[:14], ["is_listed", "price"]] = [False, np.nan]
    data["units_sold"] = 1.0
    weekly, calendar = pricing.weekly_sales(data)
    # 20 weeks less three days: 28 days are held back, which cuts the 16th week.
    assert weekly["week"].tolist() == list(range(weekly["week"].min(), weekly["week"].min() + 13))
    assert (weekly["units"] == 7).all()
    last = pricing.SATURDAY + pd.Timedelta(days=int(weekly["week"].max()) * 7 + 6)
    assert last <= data["date"].max() - pd.Timedelta(days=28)
    assert (pricing.SATURDAY + pd.Timedelta(days=int(weekly["week"].min()) * 7)
            == START + pd.Timedelta(days=14))
    assert calendar["national_events"].sum() == 3  # Days 0, 45 and 90 of 105.


def test_sales_of_the_test_period_change_nothing(sales, products):
    changed = sales.copy()
    held_back = changed["date"] > changed["date"].max() - pd.Timedelta(days=28)
    changed.loc[held_back, ["units_sold", "price"]] = [999.0, 99.0]
    pd.testing.assert_frame_equal(analyse(changed), products)


def test_price_changes_by_hand():
    prices = np.repeat([2.0, 2.5, 2.0, 2.004, 50.0, 2.004], [5, 5, 5, 5, 1, 9])
    weekly, _ = pricing.weekly_sales(make_sales({"A": ("D", 0, 20, prices)}, weeks=30))
    history, changes = pricing.price_history(weekly)
    # Rounding and the single mistaken price are not changes.
    assert changes["change"].tolist() == pytest.approx([0.25, -0.2])
    assert changes["week"].iloc[0] == START + pd.Timedelta(weeks=5)
    assert weekly["is_unusual_price"].sum() == 1
    row = history.iloc[0]
    assert row["price_changes"] == 2 and row["highest_price"] == 2.5
    assert (row["largest_cut"], row["largest_rise"]) == pytest.approx((-0.2, 0.25))


def test_department_estimates_recover_the_known_elasticity(sales):
    weekly, _ = pricing.weekly_sales(sales)
    table = pricing.department_elasticities(weekly).set_index("department")
    assert (weekly.loc[weekly["department"] == "HOBBIES_1", "units"] == 0).mean() > 0.3
    for department, truth, tolerance in (("FOODS_1", -2, 0.1), ("HOBBIES_1", -1, 0.4)):
        row = table.loc[department]
        assert row["elasticity"] == pytest.approx(truth, abs=tolerance)
        assert row["low"] < row["elasticity"] < row["high"] < 0
        assert row["is_stable"]


def test_changed_elasticity_is_reported_as_unstable():
    random = np.random.default_rng(5)
    prices = {f"P{i}": steps(random) for i in range(12)}
    early = make_sales({name: ("D", -3.0, 60, price) for name, price in prices.items()})
    late = make_sales({name: ("D", -0.5, 60, price) for name, price in prices.items()}, seed=1)
    middle = START + pd.Timedelta(weeks=(WEEKS - 4) // 2)
    data = pd.concat([early[early["date"] < middle], late[late["date"] >= middle]])
    weekly, _ = pricing.weekly_sales(data)
    row = pricing.department_elasticities(weekly).iloc[0]
    assert row["elasticity_first_half"] == pytest.approx(-3, abs=0.3)
    assert row["elasticity_second_half"] == pytest.approx(-0.5, abs=0.3)
    assert not row["is_stable"]


def test_product_estimates_and_their_grades(products):
    foods = products[products.index.str.startswith("FOODS_")]
    assert (foods["elasticity"] + 2).abs().max() < 0.5
    assert (foods["status"] == "reliable").sum() >= 9
    assert ((foods["low"] <= -2) & (foods["high"] >= -2)).sum() >= 9
    for name in ("CONSTANT", "ONE_CHANGE"):
        assert products.loc[name, "status"] == "not enough data"
        assert np.isnan(products.loc[name, "elasticity"])
    # Doubtful estimates are marked and still shown.
    assert products.loc["WRONG_SIGN", "status"] == "wrong sign"
    assert products.loc["WRONG_SIGN", "elasticity"] == pytest.approx(2, abs=0.5)
    assert products.loc["EXTREME", "status"] == "extreme"
    assert products.loc["EXTREME", "elasticity"] == pytest.approx(-9, abs=0.8)
    hobbies = products[products.index.str.startswith("HOBBIES_")]
    # Slow sellers have wide but honest intervals, so few of them are reliable.
    covered = (hobbies["low"] <= -1) & (hobbies["high"] >= -1)
    assert covered.sum() >= 34
    assert (hobbies["status"] == "reliable").mean() < 0.3
    assert set(products["status"]) <= set(pricing.STATUSES)


def test_product_whose_halves_cannot_be_compared_is_not_reliable():
    prices = np.r_[np.full(120, 5.0), np.tile(np.repeat([4.0, 6.0], 8), 6)[:92]]
    row = analyse(make_sales({"A": ("D", -2.0, 80, prices)})).loc["A"]
    assert row["elasticity"] == pytest.approx(-2, abs=0.4)
    assert pd.isna(row["is_stable"]) and row["status"] == "not checked"


def test_products_without_a_price_effect_are_rarely_reliable():
    random = np.random.default_rng(11)
    table = analyse(make_sales(
        {f"P{i}": ("D", 0.0, 20, steps(random)) for i in range(60)}, seed=7))
    assert table["elasticity"].notna().sum() >= 55
    assert (table["status"] == "reliable").sum() <= 3


# What-if


@pytest.fixture
def reliable():
    return pd.DataFrame([{
        "product_id": "A", "status": "reliable", "elasticity": -2.0, "low": -3.0, "high": -1.0,
        "current_price": 10.0, "lowest_price": 7.0, "highest_price": 11.0,
        "largest_cut": -0.2, "largest_rise": 0.3, "recent_weekly_units": 5.0,
    }, {"product_id": "B", "status": "not precise"}])


def test_what_if_by_hand(reliable):
    effect = pricing.price_what_if(reliable, "A", 8.0)
    assert effect.price_change == pytest.approx(-0.2)
    assert effect.units == pytest.approx((0.8**-2 - 1, 0.8**-1 - 1, 0.8**-3 - 1))
    assert effect.revenue == pytest.approx((0.8**-1 - 1, 0, 0.8**-2 - 1))
    higher = pricing.price_what_if(reliable, "A", 11.0)
    assert higher.units[1] < higher.units[0] < higher.units[2] < 0
    assert pricing.price_what_if(reliable, "A", 10.0).units == (0, 0, 0)


@pytest.mark.parametrize("product, price, message", [
    ("A", 7.5, "from 8.00 to 11.00"),  # Seen as a price, but further than any single cut.
    ("A", 12.0, "from 8.00 to 11.00"),  # A rise of a size that was seen, to an unseen price.
    ("A", 0, "above zero"), ("A", float("nan"), "above zero"),
    ("B", 5.0, "no reliable elasticity"), ("C", 5.0, "not in the elasticity results"),
])
def test_what_if_limits(reliable, product, price, message):
    with pytest.raises(DatasetError, match=message):
        pricing.price_what_if(reliable, product, price)


# Promotions


def make_families(seed=0):
    """Stores with different sales, promotions mostly in December, and a known coefficient."""
    random = np.random.default_rng(seed)
    dates = pd.date_range("2030-01-01", "2031-12-31")
    frames = []
    for store in range(1, 11):
        for family, effect in (("BREAD", 0.2), ("EGGS", 0.0), ("BOOKS", 0.0)):
            busy = dates.month == 12
            items = random.poisson(3, len(dates)) * (random.random(len(dates)) < 0.2 + 0.6 * busy)
            items[(dates < "2030-02-01") | (family == "BOOKS")] = 0
            holiday = random.random(len(dates)) < 0.03
            mean = 5 * store * np.exp(
                0.7 * busy + 0.3 * (dates.day_of_week >= 5) + 0.4 * holiday + effect * np.log1p(items))
            units = random.poisson(mean).astype(float)
            units[dates.day_of_year == 1] = 0
            frames.append(pd.DataFrame({
                "date": dates, "store_id": str(store), "product_id": family, "units_sold": units,
                "promoted_items": items, "is_holiday": holiday, "event_name": None,
                "is_makeup_workday": False}))
    return pd.concat(frames, ignore_index=True)


def test_family_effects_recover_the_known_association(monkeypatch):
    monkeypatch.setattr(promotions, "MIN_PROMOTED_DAYS", 500)
    rows = promotions.family_rows(make_families())
    assert rows["date"].min() >= pd.Timestamp("2030-02-01")
    assert not (rows["date"] == "2031-01-01").any()  # All stores closed.
    table = promotions.family_effects(rows).set_index("family")
    bread = table.loc["BREAD"]
    assert bread["coefficient"] == pytest.approx(0.2, abs=0.02)
    truth = (1 + bread["typical_items"]) ** 0.2 - 1
    assert bread["low"] < truth < bread["high"]
    assert bread["difference_same_date"] == pytest.approx(truth, abs=0.04)
    # Promotions in busy December must not look like an effect.
    assert table.loc["EGGS", "difference"] == pytest.approx(0, abs=0.03)
    assert table.loc["BOOKS", "status"] == "not enough data"
    assert np.isnan(table.loc["BOOKS", "difference"])


def test_no_promotions_is_an_error():
    with pytest.raises(DatasetError, match="no promoted items"):
        promotions.family_rows(make_families().assign(promoted_items=0))


def make_revenue(seed=0):
    random = np.random.default_rng(seed)
    dates = pd.date_range("2030-01-01", "2031-12-31")
    frames = []
    for store in range(1, 21):
        weekday = dates.day_of_week.to_numpy()
        # More often on Mondays, which are strong anyway, and never at the weekend.
        promoted = (random.random(len(dates)) < np.where(weekday == 0, 0.8, 0.3)) & (weekday < 5)
        is_open = weekday != 6
        revenue = 1000 * store * np.exp(
            0.5 * (weekday == 0) + np.log(1.3) * promoted + random.normal(0, 0.1, len(dates)))
        frames.append(pd.DataFrame({
            "date": dates, "store_id": str(store), "revenue": np.where(is_open, revenue, 0),
            "is_open": is_open, "promotion": promoted, "state_holiday": "none",
            "school_holiday": False, "store_type": "ab"[store % 2], "assortment": "a"}))
    return pd.concat(frames, ignore_index=True)


def test_revenue_difference_compares_the_same_store_and_weekday():
    data = make_revenue()
    rows = promotions.open_days(data)
    assert set(rows["weekday"]) == {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"}
    table = promotions.revenue_effects(rows)
    overall = table.iloc[0]
    means = rows.groupby("promotion")["revenue"].mean()
    assert means[True] / means[False] - 1 > 0.4  # Mondays inflate the simple comparison.
    assert overall["plain_difference"] == pytest.approx(0.3, abs=0.03)
    assert overall["difference"] == pytest.approx(0.3, abs=0.02)
    assert overall["low"] < 0.3 < overall["high"]
    assert table["group"].tolist()[1:6] == [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    with pytest.raises(DatasetError, match="with and without a promotion"):
        promotions.open_days(data.assign(promotion=False))


# Commands


def test_interval_chart_places_labels_by_row():
    table = pd.DataFrame({
        "year": ["2013", "2014"], "value": [0.1, 0.2], "low": [0, 0.1], "high": [0.2, 0.3]})
    figure = interval_chart(table, "year", "value", "low", "high", "+.0%")
    assert [note.y for note in figure.layout.annotations] == [0, 1]
    assert figure.layout.annotations[1].text == "+20% (+10% to +30%)"


@pytest.fixture
def processed(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    (tmp_path / "processed").mkdir()
    return tmp_path


def run_twice(command, dataset, folder):
    results = []
    for _ in range(2):
        assert main([command, "--dataset", dataset]) == 0
        results.append({path.name: path.read_bytes() for path in folder.glob("*.csv")}
                       | {"summary": (folder / "summary.md").read_bytes()})
    assert results[0] == results[1]
    assert "<h2>" in (folder / "report.html").read_text(encoding="utf-8")
    return set(results[0])


def test_elasticity_and_what_if_commands(processed, sales, capsys):
    assert main(["what-if", "FOODS_00", "5", "--dataset", "m5"]) == 1
    assert "Run `python -m demandiq elasticity --dataset m5` first" in capsys.readouterr().err
    sales.to_parquet(processed / "processed" / "m5_CA_1.parquet")
    folder = processed / "reports" / "m5_CA_1" / "elasticity"
    files = run_twice("elasticity", "m5", folder)
    assert {"products.csv", "departments.csv", "price_changes.csv"} <= files
    output = capsys.readouterr().out
    assert "not proven effects" in output and "no cost data" in output

    table = pd.read_csv(folder / "products.csv").set_index("product_id")
    row = table[table["status"] == "reliable"].iloc[0]
    assert main(["what-if", row.name, str(row["current_price"]), "--dataset", "m5"]) == 0
    assert "Units:      +0.0% (95% range" in capsys.readouterr().out
    assert main(["what-if", row.name, "500", "--dataset", "m5"]) == 1
    assert "outside what the data covers" in capsys.readouterr().err
    assert main(["what-if", "CONSTANT", "5", "--dataset", "m5"]) == 1
    assert "no reliable elasticity (not enough data" in capsys.readouterr().err


def test_promotion_commands(processed, monkeypatch, capsys):
    monkeypatch.setattr(promotions, "MIN_PROMOTED_DAYS", 500)
    make_families().to_parquet(processed / "processed" / "favorita.parquet")
    make_revenue().to_parquet(processed / "processed" / "rossmann.parquet")
    reports = processed / "reports"
    assert "families.csv" in run_twice("promotions", "favorita", reports / "favorita/promotions")
    assert "Promotions are planned" in capsys.readouterr().out
    assert "revenue.csv" in run_twice(
        "promotion-revenue", "rossmann", reports / "rossmann/promotions")
    output = capsys.readouterr().out
    assert "Revenue, not units" in output and "Promotions are planned" in output


@pytest.mark.parametrize("arguments, message", [
    (["elasticity", "--dataset", "favorita"], "favorita does not support price_analysis"),
    (["what-if", "A", "1", "--dataset", "rossmann"], "rossmann does not support price_analysis"),
    (["promotions", "--dataset", "m5"], "m5 does not support promotion_analysis"),
    (["promotion-revenue", "--dataset", "instacart"], "does not support promotion_analysis"),
    (["elasticity", "--dataset", "online_retail_ii"], "elasticity reads m5 only"),
    (["promotions", "--dataset", "rossmann"], "promotions reads favorita only"),
    (["promotion-revenue", "--dataset", "favorita"], "promotion-revenue reads rossmann only"),
    (["elasticity", "--dataset", "m5"], "Run `python -m demandiq ingest-m5` first"),
])
def test_unsupported_or_missing_data(processed, capsys, arguments, message):
    assert main(arguments) == 1
    assert message in capsys.readouterr().err
