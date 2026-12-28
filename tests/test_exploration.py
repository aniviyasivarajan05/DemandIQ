import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.analytics.exploration import explore, relative_to_usual
from demandiq.analytics.report import summarize, to_html
from tests.test_features import make_sales

SAMPLE = Path(__file__).parent / "data" / "m5"


def test_days_before_listing_are_excluded():
    sales = make_sales([0, 0, 0, 4], is_listed=[False, False, True, True])
    overview = explore(sales)["overview"].iloc[0]
    assert overview["zero_sales_share"] == 0.5
    assert overview["mean_units_per_product_day"] == 2
    assert overview["product_days_on_sale"] == 2
    assert overview["product_days_before_listing"] == 2


def test_distribution_and_performance():
    sales = pd.concat([
        make_sales([0, 1, 4, 25], "P1"),
        make_sales([10, 0, 0, 0], "P2", category="C2", department="D2", price=0.5),
    ])
    tables = explore(sales)
    distribution = tables["sales_distribution"].set_index("units_per_day")["product_days"]
    assert distribution.to_dict() == {
        "0": 4, "1": 1, "2": 0, "3-5": 1, "6-10": 1, "11-20": 0, "Over 20": 1,
    }
    categories = tables["categories"].set_index("category")
    assert categories["units"].to_dict() == {"C1": 30, "C2": 10}
    assert categories["revenue"].to_dict() == {"C1": 60, "C2": 5}
    assert categories["zero_sales_share"].to_dict() == {"C1": 0.25, "C2": 0.75}
    assert categories.loc["C1", "share_of_units"] == 0.75
    assert tables["products"]["product_id"].tolist() == ["P1", "P2"]


def test_relative_sales_uses_the_same_weekday_and_skips_closed_days():
    units = pd.Series([10.0] * 29, index=pd.date_range("2024-01-01", periods=29))
    units.iloc[14] = 30
    units.iloc[7] = 0
    units.iloc[21] = 20
    relative = relative_to_usual(units)
    assert relative.iloc[14] == pytest.approx(30 / ((10 + 20 + 10) / 3))
    assert relative.iloc[15] == 1
    assert relative.iloc[7] == 0


def test_weekday_and_events():
    weekly = [1, 1, 1, 1, 1, 2, 7]  # 2024-01-01 is a Monday.
    sales = make_sales(weekly * 6)
    sales.loc[21, "event_name_1"] = "Fair"
    sales.loc[21, "units_sold"] = 3
    tables = explore(sales)
    assert tables["weekday"]["units_per_day"].tolist()[5:] == [2, 7]
    event = tables["events"].iloc[0]
    assert (event["event"], event["days"], event["relative_sales"]) == ("Fair", 1, 3)


def test_month_of_year_uses_complete_years_only():
    dates = pd.date_range("2022-07-01", "2023-12-31")
    units = np.where(dates.year == 2022, 1000, np.where(dates.month == 12, 20, 10))
    months = explore(make_sales(units, start="2022-07-01"))["month_of_year"]
    average = (334 * 10 + 31 * 20) / 365
    assert months["relative_to_year_average"].iloc[11] == pytest.approx(20 / average)
    assert months["relative_to_year_average"].iloc[6] == pytest.approx(10 / average)


def test_price_changes_match_direct_calculation():
    random = np.random.default_rng(3)
    sales = pd.concat([
        make_sales(random.poisson(5, 210), product, price=np.repeat(prices, 42))
        for product, prices in (("P1", [2.0, 2.1, 3.0, 2.9, 2.0]), ("P2", [5.0, 4.0, 4.1, 4.1, 6.0]))
    ], ignore_index=True)
    expected = {}
    for _, group in sales.groupby("product_id"):
        price, units = group["price"].to_numpy(), group["units_sold"].to_numpy()
        for day in range(28, len(group) - 27):
            change = price[day] / price[day - 1] - 1
            band = ("No change" if change == 0 else
                    ("Cut" if change < 0 else "Rise")
                    + (" over 10%" if abs(change) > 0.1 else " up to 10%"))
            total = expected.setdefault(band, [0, 0, 0, []])
            total[0] += 1
            total[1] += units[day - 28:day].sum()
            total[2] += units[day:day + 28].sum()
            total[3].append(units[day:day + 28].sum() / units[day - 28:day].sum() - 1)
    table = explore(sales)["price_changes"].set_index("price_change")
    actual = table[table["cases"] > 0][["cases", "units_before", "units_after"]]
    assert {band: row.tolist() for band, row in actual.iterrows()} == {
        band: total[:3] for band, total in expected.items()
    }
    for band, total in expected.items():
        assert table.loc[band, "median_difference"] == pytest.approx(np.median(total[3]))
    assert len(expected) == 5


def test_short_history_omits_unsupported_statements():
    tables = explore(make_sales([1, 0, 2]))
    summary = summarize("S1", tables)
    assert "33.3% of product-days had no sales" in summary
    assert "nan" not in summary.lower()
    assert "month" not in summary.lower()
    assert "Demand report: S1" in to_html("S1", summary, tables)


def test_commands_run_in_sequence(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    for name in ("DATASET", "DATASET_PATH", "M5_STORES", "FORECAST_HORIZON"):
        monkeypatch.setenv(f"DEMANDIQ_{name}", "")
    for command in ("explore", "build-features"):
        assert main([command]) == 1
        assert "Run `python -m demandiq ingest-m5` first" in capsys.readouterr().err

    shutil.copytree(SAMPLE, tmp_path / "raw" / "m5")
    assert main(["ingest-m5"]) == main(["explore"]) == main(["build-features"]) == 0
    reports = tmp_path / "reports" / "m5_CA_1"
    assert {"summary.md", "report.html", "products.csv"} <= {p.name for p in reports.iterdir()}
    # The sample has 18 rows, two of them before a product was listed.
    assert len(pd.read_parquet(tmp_path / "features" / "m5_CA_1.parquet")) == 16
