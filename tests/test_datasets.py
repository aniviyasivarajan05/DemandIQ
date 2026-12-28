"""Adapters for Favorita, Rossmann, Online Retail II and Instacart, on small synthetic files."""

import datetime
import json

import openpyxl
import pandas as pd
import pytest

from demandiq.__main__ import DEMAND_COMMANDS, main
from demandiq.config import load_settings
from demandiq.errors import (
    ConfigurationError, DatasetError, DataValidationError, ReconciliationError,
    UnsupportedAnalysisError,
)
from demandiq.ingestion import instacart, pipeline
from demandiq.ingestion.analyses import (
    ANALYSES, UNSUPPORTED, require_analysis, supported_analyses,
)
from demandiq.ingestion.pipeline import ingest_dataset
from demandiq.ingestion.registry import DATASETS, get_adapters

FAVORITA = {
    "train.csv": """id,date,store_nbr,family,sales,onpromotion
0,2030-01-01,1,EGGS,0.0,0
1,2030-01-01,1,MEATS,2.125,0
2,2030-01-01,2,EGGS,4.0,3
3,2030-01-01,2,MEATS,0.0,0
4,2030-01-02,1,EGGS,5.0,12
5,2030-01-02,1,MEATS,1.5,0
6,2030-01-02,2,EGGS,0.0,0
7,2030-01-02,2,MEATS,0.0,0
8,2030-01-04,1,EGGS,1.0,0
9,2030-01-04,1,MEATS,1.0,0
10,2030-01-04,2,EGGS,1.0,0
11,2030-01-04,2,MEATS,1.0,1
""",
    "stores.csv": """store_nbr,city,state,type,cluster
1,Alpha,North,D,13
2,Beta,South,A,4
""",
    "transactions.csv": """date,store_nbr,transactions
2030-01-01,1,100
2030-01-02,1,110
2030-01-04,1,120
2030-01-04,2,130
""",
    "holidays_events.csv": """date,type,locale,locale_name,description,transferred
2030-01-01,Holiday,National,Country,New Year,False
2030-01-01,Additional,National,Country,New Year+0,False
2030-01-02,Holiday,Local,Alpha,Alpha Day,True
2030-01-02,Holiday,Regional,South,South Day,False
2030-01-04,Transfer,Local,Alpha,Moved Alpha Day,False
2030-01-04,Event,National,Country,Football,False
2030-01-04,Work Day,National,Country,Make-up day,False
""",
}
ROSSMANN = {
    "train.csv": """"Store","DayOfWeek","Date","Sales","Customers","Open","Promo","StateHoliday","SchoolHoliday"
1,2,2030-01-01,0,0,0,0,"a","1"
2,2,2030-01-01,0,0,0,1,"a","1"
1,3,2030-01-02,5263,555,1,1,"0","1"
2,3,2030-01-02,0,0,1,1,"0","0"
1,4,2030-01-03,6064,625,1,0,"0","0"
""",
    "store.csv": """"Store","StoreType","Assortment","CompetitionDistance","CompetitionOpenSinceMonth","CompetitionOpenSinceYear","Promo2","Promo2SinceWeek","Promo2SinceYear","PromoInterval"
1,"c","a",1270,9,2008,0,,,""
2,"a","c",,,,1,13,2010,"Jan,Apr,Jul,Oct"
""",
}
INSTACART = {
    "orders.csv": """order_id,user_id,eval_set,order_number,order_dow,order_hour_of_day,days_since_prior_order
10,1,prior,1,2,08,
11,1,prior,2,3,07,15.0
12,1,train,3,0,23,30.0
20,2,prior,1,6,00,
21,2,test,2,1,12,0.0
""",
    "order_products__prior.csv": """order_id,product_id,add_to_cart_order,reordered
10,1,1,0
10,2,2,0
11,2,1,1
20,3,1,0
20,1,2,0
""",
    "order_products__train.csv": """order_id,product_id,add_to_cart_order,reordered
12,2,1,1
12,3,2,0
""",
    "products.csv": """product_id,product_name,aisle_id,department_id
1,Apples,5,7
2,"Bread, sliced",6,8
3,Unknown thing,6,8
""",
    "aisles.csv": "aisle_id,aisle\n5,fruit\n6,misc\n",
    "departments.csv": "department_id,department\n7,produce\n8,missing\n",
}
HEADER = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
          "Customer ID", "Country"]


def at(day, hour=9):
    return datetime.datetime(2030, 12, day, hour, 30)


SHARED = [
    (500003, "85123A", "HEART", 6, at(5), 2.5, 13085, "France"),
    (500003, "85123A", "HEART", 6, at(5), 2.5, 13085, "France"),
    (500004, "POST", "POSTAGE", 1, at(6), 18, 13085, "France"),
]
FIRST_YEAR = [
    (500001, 21931, " BAG ", 10, at(1), 1.95, 13085, "France"),
    ("C500002", 21931, "BAG", -2, at(2), 1.95, 13085, "France"),
    (500002, "21931", None, -7, at(3), 0, None, "France"),
    *SHARED,
]
SECOND_YEAR = [
    *reversed(SHARED),
    (500005, "85123a", "HEART", 3, at(7), 0, None, "EIRE"),
    ("A500006", "B", "Adjust bad debt", 1, at(8), -11.5, None, "EIRE"),
    (500007, "gift_0001_20", "Voucher", 1, at(9), 17.02, None, "EIRE"),
    ("C500008", "M", "Manual", 1, at(9), 5, 14000, "EIRE"),
    (500009, "WHAT", "Mystery", 1, at(9), 5, 14000, "EIRE"),
]
EXPECTED = {
    "favorita": {"Rows": 12, "Stores": 2},
    "rossmann": {"Rows": 5},
    "online_retail_ii": {"Raw rows": 14},
    "instacart": {"Orders": 5, "Prior order items": 5},
}


def write_workbook(path, *sheets, header=HEADER):
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for number, rows in enumerate(sheets):
        sheet = workbook.create_sheet(f"Year {number + 1}")
        for row in [header, *rows]:
            sheet.append(row)
    workbook.save(path)


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Synthetic files for every dataset, with the data directory pointing to them."""
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    for name in ("DATASET", "DATASET_PATH"):
        monkeypatch.setenv(f"DEMANDIQ_{name}", "")
    monkeypatch.setattr(pipeline, "EXPECTED", EXPECTED)
    for dataset, files in (
        ("favorita", FAVORITA), ("rossmann", ROSSMANN), ("instacart", INSTACART),
    ):
        folder = tmp_path / "raw" / dataset
        folder.mkdir(parents=True)
        for name, text in files.items():
            (folder / name).write_text(text, encoding="utf-8")
    folder = tmp_path / "raw" / "online_retail_ii"
    folder.mkdir()
    write_workbook(folder / "online_retail_II.xlsx", FIRST_YEAR, SECOND_YEAR)
    return tmp_path


def settings_for(dataset):
    return load_settings().for_dataset(dataset)


def adapter_for(dataset):
    (adapter,) = get_adapters(settings_for(dataset))
    return adapter


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")


def warnings(report):
    return {(issue.code, issue.column): issue.count for issue in report.issues}


# Favorita

def test_favorita_keeps_fractions_and_promotion_counts(data):
    loaded = adapter_for("favorita").load()
    frame = loaded.frame
    assert len(frame) == 12
    assert frame["units_sold"].tolist() == [0, 2.125, 4, 0, 5, 1.5, 0, 0, 1, 1, 1, 1]
    assert frame["promoted_items"].tolist() == [0, 0, 3, 0, 12, 0, 0, 0, 0, 0, 0, 1]
    assert frame[["price", "promotion", "category"]].isna().all().all()
    assert loaded.report.absent_optional_columns == ("price", "promotion", "category")
    assert loaded.report.figures == {
        "Rows with fractional units": 2, "Rows with promoted items": 3,
        "Store-days with sales but no transaction count": 1,
        "Store-days without sales or transactions (closed or not yet open)": 1,
        "Store and family pairs that never sold": 0, "Dates without any rows": "2030-01-03",
    }


def test_favorita_joins_stores_transactions_and_holidays(data):
    frame = adapter_for("favorita").load().frame
    eggs = frame[frame["product_id"] == "EGGS"].set_index(["date", "store_id"])
    first, second = (eggs.xs(store, level="store_id") for store in ("1", "2"))
    assert set(first["city"]) == {"Alpha"}
    assert set(second["store_cluster"]) == {"4"}
    assert first["transactions"].tolist() == [100, 110, 120]
    assert second["transactions"].fillna(-1).tolist() == [-1, -1, 130]
    # A national holiday, then a holiday moved away from store 1 and one only in store 2's state.
    assert first["is_holiday"].tolist() == [True, False, True]
    assert second["is_holiday"].tolist() == [True, True, False]
    assert first["holiday_name"].iloc[0] == "New Year; New Year+0"
    assert first["transferred_holiday"].fillna("").tolist() == ["", "Alpha Day", ""]
    assert first["event_name"].fillna("").tolist() == ["", "", "Football"]
    assert first["is_makeup_workday"].tolist() == [False, False, True]


@pytest.mark.parametrize("name, old, new, message", [
    ("train.csv", "2.125", "-2.125", "units_sold is negative in 1 row"),
    ("train.csv", "4.0,3", "4.0,2.5", "promoted_items is not a whole number"),
    ("train.csv", "5.0,12", "5.0,", "promoted_items is missing"),
    ("train.csv", "1,2030-01-01,1,MEATS", "1,2030-13-01,1,MEATS", "date is not a real date"),
    ("train.csv", "1,2030-01-01,1,MEATS", "1,2030-01-01,1,EGGS", "appears with different values"),
    ("train.csv", "onpromotion", "promo", "missing required columns: onpromotion"),
    ("stores.csv", "2,Beta", "3,Beta", "no entry for 1 store.*: 2"),
    ("stores.csv", "2,Beta", "1,Beta", "same store_id appears"),
    ("transactions.csv", "110", "many", "transactions is not a whole number"),
    ("transactions.csv", "2030-01-02", "2030-01-01", "same date, store_id"),
    ("holidays_events.csv", "Event", "Party", "type is not one of"),
    ("holidays_events.csv", "Alpha Day,True", "Alpha Day,maybe", "transferred is not true"),
])
def test_favorita_bad_input(data, name, old, new, message):
    edit(data / "raw" / "favorita" / name, old, new)
    with pytest.raises(DatasetError, match=message):
        adapter_for("favorita").load()


# Rossmann

def test_rossmann_sales_are_revenue_and_closed_days_are_marked(data):
    loaded = adapter_for("rossmann").load()
    frame = loaded.frame
    assert not {"units_sold", "sales", "product_id"} & set(frame.columns)
    assert frame["revenue"].tolist() == [0, 0, 5263, 0, 6064]
    assert frame["is_open"].tolist() == [False, False, True, True, True]
    assert frame["promotion"].tolist() == [False, True, True, True, False]
    assert frame["state_holiday"].tolist() == ["public", "public", "none", "none", "none"]
    assert frame["long_promotion"].tolist() == [False, True, False, True, False]
    assert frame["competition_distance"].fillna(-1).tolist() == [1270, -1, 1270, -1, 1270]
    assert loaded.report.products is None
    assert warnings(loaded.report)["open_without_revenue", "revenue"] == 1
    assert loaded.report.figures["Closed store-days"] == 2
    assert loaded.report.figures["Missing store-days"] == 1


def test_rossmann_closed_day_with_revenue_is_reported(data):
    edit(data / "raw" / "rossmann" / "train.csv", '1,2,2030-01-01,0,0', '1,2,2030-01-01,50,3')
    assert warnings(adapter_for("rossmann").quality_report())["closed_with_revenue", "revenue"] == 1


@pytest.mark.parametrize("name, old, new, message", [
    ("train.csv", "5263", "-5", "revenue is negative"),
    ("train.csv", "5263", "", "revenue is missing"),
    ("train.csv", '555,1,1,"0"', '555,2,1,"0"', "is_open is not true, false"),
    ("train.csv", '555,1,1,"0"', '555,1,1,"z"', "state_holiday is not one of"),
    ("train.csv", "1,4,2030-01-03", "1,4,2030-01-02", "same date, store_id"),
    ("train.csv", '"Open"', '"Opened"', "missing required columns: Open"),
    ("store.csv", '2,"a"', '3,"a"', "no entry for 1 store.*: 2"),
    ("store.csv", "9,2008", "13,2008", "competition_since_month is above 12"),
])
def test_rossmann_bad_input(data, name, old, new, message):
    edit(data / "raw" / "rossmann" / name, old, new)
    with pytest.raises(DatasetError, match=message):
        adapter_for("rossmann").load()


# Online Retail II

def test_online_retail_counts_the_overlap_once(data):
    loaded = adapter_for("online_retail_ii").load()
    frame = loaded.frame
    assert (loaded.report.rows, loaded.report.rows_after_changes, len(frame)) == (14, 11, 11)
    assert [change.count for change in loaded.report.changes] == [3]
    assert (frame["invoice_id"] == "500004").sum() == 1
    # The repeat within the invoice is genuine as far as the source tells, so both lines stay.
    heart = frame[frame["invoice_id"] == "500003"]
    assert heart["is_repeated_line"].tolist() == [False, True]
    assert frame["is_repeated_line"].sum() == 1


def test_online_retail_marks_unusual_lines_and_keeps_them(data):
    loaded = adapter_for("online_retail_ii").load()
    frame = loaded.frame.drop_duplicates("invoice_id").set_index("invoice_id")
    assert frame["line_type"].to_dict() == {
        "500001": "sale", "C500002": "cancellation", "500002": "stock_adjustment",
        "500003": "sale", "500004": "sale", "500005": "sale", "A500006": "debt_adjustment",
        "500007": "sale", "C500008": "cancellation", "500009": "sale",
    }
    assert frame["code_type"].to_dict() == {
        "500001": "product", "C500002": "product", "500002": "product", "500003": "product",
        "500004": "shipping", "500005": "product", "A500006": "adjustment",
        "500007": "gift_voucher", "C500008": "manual", "500009": "unknown",
    }
    assert frame.index[frame["is_return"]].tolist() == ["C500002"]
    assert frame.index[frame["is_zero_price"]].tolist() == ["500002", "500005"]
    assert frame.index[frame["is_missing_customer"]].tolist() == [
        "500002", "500005", "A500006", "500007"]
    assert frame.loc["500001", ["stock_code", "description", "customer_id"]].tolist() == [
        "21931", "BAG", "13085"]
    assert frame.loc["500005", "stock_code"] == "85123a"
    found = warnings(loaded.report)
    assert found["unknown_code", "stock_code"] == 1
    assert found["positive_cancellation", "quantity"] == 1
    assert found["negative_price", "unit_price"] == 1
    # Row numbers refer to both sheets in order, before the copies were dropped.
    issue = next(i for i in loaded.report.issues if i.code == "negative_price")
    assert issue.example_rows == (11,)


def test_online_retail_without_overlap_keeps_every_row(data):
    path = data / "raw" / "online_retail_ii" / "online_retail_II.xlsx"
    write_workbook(path, FIRST_YEAR, SECOND_YEAR[3:])
    report = adapter_for("online_retail_ii").load().report
    assert report.rows_after_changes is None
    assert report.figures["Rows kept"] == 11


@pytest.mark.parametrize("sheets, message", [
    ((FIRST_YEAR, SECOND_YEAR[1:]), r"different rows \(3 and 2\)"),
    ((FIRST_YEAR,), "must have two sheets"),
    ((FIRST_YEAR, []), "has no data rows"),
    ((FIRST_YEAR, [(1, "21931", "BAG", 1.5, at(9), 1, 1, "France")]), "quantity is not a whole"),
    ((FIRST_YEAR, [(1, "21931", "BAG", 1, "soon", 1, 1, "France")]), "invoiced_at is not a real"),
    ((FIRST_YEAR, [(None, "21931", "BAG", 1, at(9), 1, 1, "France")]), "invoice_id is missing"),
])
def test_online_retail_bad_input(data, sheets, message):
    write_workbook(data / "raw" / "online_retail_ii" / "online_retail_II.xlsx", *sheets)
    with pytest.raises(DatasetError, match=message):
        adapter_for("online_retail_ii").load()


def test_online_retail_unreadable_workbook(data):
    path = data / "raw" / "online_retail_ii" / "online_retail_II.xlsx"
    write_workbook(path, FIRST_YEAR, SECOND_YEAR, header=["No", *HEADER[1:]])
    with pytest.raises(DatasetError, match="missing required columns: Invoice"):
        adapter_for("online_retail_ii").load()
    path.write_text("not a workbook")
    with pytest.raises(DatasetError, match="not a readable Excel workbook"):
        adapter_for("online_retail_ii").load()


# Instacart

@pytest.mark.parametrize("chunk_rows", [2, 100])
def test_instacart_saves_orders_items_and_products(data, monkeypatch, chunk_rows):
    monkeypatch.setattr(instacart, "CHUNK_ROWS", chunk_rows)
    outputs, report = ingest_dataset(settings_for("instacart"))
    orders, items, products = map(pd.read_parquet, outputs)
    assert orders["days_since_prior_order"].fillna(-1).tolist() == [-1, 15, 30, -1, 0]
    assert orders["hour_of_day"].tolist() == [8, 7, 23, 0, 12]
    assert items["order_id"].tolist() == [10, 10, 11, 20, 20, 12, 12]
    assert items["order_set"].tolist() == ["prior"] * 5 + ["train"] * 2
    assert items["reordered"].tolist() == [False, False, True, False, False, True, False]
    assert products["aisle"].tolist() == ["fruit", "misc", "misc"]
    columns = {name for frame in (orders, items, products) for name in frame.columns}
    assert not {"date", "price", "quantity", "units_sold"} & columns
    assert report.passed
    assert (report.first_date, report.stores) == (None, None)


@pytest.mark.parametrize("name, old, new, message", [
    ("orders.csv", "11,1,prior", "10,1,prior", "same order_id"),
    ("orders.csv", "11,1,prior", "11,1,later", "order_set is not one of"),
    ("orders.csv", "3,07", "7,07", "day_of_week_code is above 6"),
    ("orders.csv", "15.0", "", "must be empty for first orders only"),
    ("orders.csv", "order_dow", "weekday", "missing required columns: order_dow"),
    ("order_products__prior.csv", "20,3,1,0", "20,3,first,0", r"cart_position is not a whole.*: 4"),
    ("order_products__prior.csv", "20,3,1,0", "20,3,1,2", "reordered is not true"),
    ("order_products__prior.csv", "20,3,1,0", "20,3,,0", "cart_position is missing"),
    ("order_products__prior.csv", "20,3,1,0", "12,3,1,0", "order_id is not a prior order.*: 4"),
    ("order_products__prior.csv", "20,3,1,0", "20,9,1,0", "product_id is not in products.csv"),
    ("order_products__prior.csv", "20,1,2,0", "20,3,2,0", "more than once in an order"),
    ("order_products__train.csv", "12,3,2,0", "12,3,2,0,9", "not a well-formed CSV"),
    ("products.csv", "Apples,5", "Apples,4", "aisle_id is not in aisles.csv"),
])
def test_instacart_bad_input(data, monkeypatch, name, old, new, message):
    monkeypatch.setattr(instacart, "CHUNK_ROWS", 2)
    edit(data / "raw" / "instacart" / name, old, new)
    with pytest.raises(DatasetError, match=message):
        ingest_dataset(settings_for("instacart"))
    assert not list((data / "processed").glob("instacart*.parquet"))
    assert not list((data / "processed").glob("*.partial"))


def test_instacart_header_only_items(data):
    path = data / "raw" / "instacart" / "order_products__train.csv"
    path.write_text(INSTACART[path.name].splitlines()[0] + "\n")
    with pytest.raises(DataValidationError, match="order_products__train.csv: no data rows"):
        ingest_dataset(settings_for("instacart"))


def test_instacart_orders_without_items_are_reported(data):
    edit(data / "raw" / "instacart" / "order_products__prior.csv", "11,2,1,1\n", "")
    report = adapter_for("instacart").quality_report()
    assert warnings(report) == {("order_without_items", None): 1}


# Pipeline, configuration and supported analyses

@pytest.mark.parametrize("dataset", list(EXPECTED))
def test_pipeline_saves_parquet_and_reconciled_report(data, dataset, capsys):
    assert main(["ingest", "--dataset", dataset]) == 0
    text = capsys.readouterr().out
    assert "Reconciliation" in text
    assert "MISMATCH" not in text
    assert f"Supported analyses: {', '.join(supported_analyses(dataset))}" in text
    content = json.loads((data / "processed" / f"{dataset}_quality.json").read_text())
    assert content["passed"] is True
    assert content["limits"] and content["figures"]
    assert content["supported_analyses"] == list(supported_analyses(dataset))
    assert not list((data / "processed").glob("*.partial"))
    for name in adapter_for(dataset).outputs:
        assert (data / "processed" / f"{name}.parquet").is_file()


def test_dataset_comes_from_configuration(data, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATASET", "rossmann")
    monkeypatch.setenv("DEMANDIQ_DATASET_PATH", str(data / "raw" / "rossmann"))
    assert main(["ingest"]) == 0
    assert (data / "processed" / "rossmann.parquet").is_file()
    assert main(["quality"]) == 0
    # Another dataset does not inherit the configured path.
    assert main(["quality", "--dataset", "favorita"]) == 0
    assert "Data quality report: favorita" in capsys.readouterr().out


@pytest.mark.parametrize("dataset", list(EXPECTED))
def test_unexpected_size_stops_and_keeps_the_previous_output(data, monkeypatch, dataset):
    settings = settings_for(dataset)
    outputs, _ = ingest_dataset(settings)
    before = [output.read_bytes() for output in outputs]
    name = next(iter(EXPECTED[dataset]))
    monkeypatch.setattr(pipeline, "EXPECTED", {dataset: {name: 999}})
    with pytest.raises(ReconciliationError, match=f"{name}: published 999, found"):
        ingest_dataset(settings)
    assert [output.read_bytes() for output in outputs] == before
    assert "MISMATCH" in (data / "processed" / f"{dataset}_quality.txt").read_text()


@pytest.mark.parametrize("dataset, damage, name", [
    ("favorita", lambda f: f.assign(units_sold=f["units_sold"].astype(float) * 2), "Units sold"),
    ("favorita", lambda f: f.assign(is_holiday=False), "Holiday rows"),
    ("rossmann", lambda f: f.assign(revenue=f["revenue"].astype(float) + 1), "Revenue"),
    ("rossmann", lambda f: f.assign(is_open=True), "Closed store-days"),
    ("online_retail_ii", lambda f: f.iloc[1:], "Rows"),
    ("instacart", lambda f: f.assign(user_id=1), "Users"),
])
def test_conversion_mistakes_are_caught(data, monkeypatch, dataset, damage, name):
    adapter = type(adapter_for(dataset))
    if dataset == "online_retail_ii":
        details = adapter.add_details

        def damaged(self, frame):
            result = details(self, frame)
            return type(result)(
                damage(result.frame), result.changes, result.issues, result.figures)

        monkeypatch.setattr(adapter, "add_details", damaged)
    else:
        read = adapter.read
        monkeypatch.setattr(adapter, "read", lambda self: damage(read(self)))
    with pytest.raises(ReconciliationError, match=f"{name}: raw .*, output"):
        ingest_dataset(settings_for(dataset))
    assert not list((data / "processed").glob("*.parquet"))


@pytest.mark.parametrize("dataset, name", [
    ("favorita", "holidays_events.csv"), ("rossmann", "store.csv"),
    ("online_retail_ii", "online_retail_II.xlsx"), ("instacart", "aisles.csv"),
])
def test_missing_file(data, dataset, name, capsys):
    (data / "raw" / dataset / name).unlink()
    assert main(["ingest", "--dataset", dataset]) == 1
    error = capsys.readouterr().err
    assert "Dataset file not found" in error and name in error


def test_datasets_that_cannot_be_converted(data, capsys):
    assert main(["ingest"]) == 1  # The default dataset is csv.
    assert "'csv' cannot be converted; choose one of m5, favorita" in capsys.readouterr().err
    assert main(["ingest", "--dataset", "unknown"]) == 1
    assert "'unknown' cannot be converted" in capsys.readouterr().err


def test_automatic_cleaning_is_refused(data):
    with pytest.raises(DatasetError, match="cleaning is not available for rossmann"):
        adapter_for("rossmann").load(clean=True)


def test_every_dataset_states_its_analyses():
    assert set(UNSUPPORTED) == set(DATASETS)
    for dataset, reasons in UNSUPPORTED.items():
        assert set(reasons) <= set(ANALYSES)
        assert supported_analyses(dataset)
    assert "demand_forecasting" in supported_analyses("favorita")
    assert supported_analyses("rossmann") == ("revenue_forecasting", "promotion_analysis")
    assert supported_analyses("instacart") == ("basket_analysis", "reorder_behavior")


def test_unsupported_analyses_give_the_reason():
    require_analysis("favorita", "demand_forecasting")
    with pytest.raises(UnsupportedAnalysisError, match="money, not units.*Supported: revenue"):
        require_analysis("rossmann", "demand_forecasting")
    with pytest.raises(UnsupportedAnalysisError, match="no dates, prices or quantities"):
        require_analysis("instacart", "rfm_analysis")
    with pytest.raises(ConfigurationError, match="Unknown analysis 'magic'"):
        require_analysis("m5", "magic")
    with pytest.raises(ConfigurationError, match="Unknown dataset 'other'"):
        require_analysis("other", "rfm_analysis")


@pytest.mark.parametrize("command", DEMAND_COMMANDS)
def test_demand_commands_refuse_other_datasets(data, monkeypatch, capsys, command):
    monkeypatch.setenv("DEMANDIQ_DATASET", "rossmann")
    assert main([command]) == 1
    assert "rossmann does not support demand_forecasting" in capsys.readouterr().err
    monkeypatch.setenv("DEMANDIQ_DATASET", "favorita")
    assert main([command]) == 1
    assert "reads converted M5 stores only" in capsys.readouterr().err
