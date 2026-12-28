import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import load_settings
from demandiq.errors import (
    ConfigurationError, DatasetError, DataValidationError, ReconciliationError,
)
from demandiq.ingestion.m5 import M5Adapter
from demandiq.ingestion.m5_pipeline import ingest_store
from demandiq.ingestion.preprocessing import clean_sales
from demandiq.ingestion.registry import get_adapters

SAMPLE = Path(__file__).parent / "data" / "m5"


@pytest.fixture
def m5(tmp_path, monkeypatch):
    """A writable copy of the sample files, configured as the data directory."""
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    for name in ("DATASET", "DATASET_PATH", "M5_STORES"):
        monkeypatch.setenv(f"DEMANDIQ_{name}", "")
    return Path(shutil.copytree(SAMPLE, tmp_path / "raw" / "m5"))


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(text.replace(old, new), encoding="utf-8")


def product(frame, name):
    return frame[frame["product_id"] == name].reset_index(drop=True)


def test_sales_become_one_row_per_product_and_date():
    frame = M5Adapter(SAMPLE, "CA_1").load().frame
    assert len(frame) == 3 * 6
    assert not frame.duplicated(["date", "store_id", "product_id"]).any()
    assert set(frame["store_id"]) == {"CA_1"}
    first = product(frame, "SAMPLEA_1_001")
    assert first["units_sold"].tolist() == [1, 2, 3, 4, 5, 6]
    assert first["date"].tolist() == list(pd.date_range("2030-02-07", periods=6))
    hobby = product(frame, "SAMPLEB_1_001")
    assert set(hobby["category"]) == {"SAMPLEB"}
    assert set(hobby["department"]) == {"SAMPLEB_1"}
    assert set(hobby["state"]) == {"CA"}


def test_weekly_prices_are_joined_and_never_filled():
    frame = M5Adapter(SAMPLE, "CA_1").load().frame
    assert product(frame, "SAMPLEA_1_001")["price"].tolist() == [1, 1, 1.5, 1.5, 2, 2]
    late = product(frame, "SAMPLEA_1_002")
    assert late["price"].fillna(-1).tolist() == [-1, -1, 3.25, 3.25, 3.5, 3.5]
    assert late["is_listed"].tolist() == [False, False, True, True, True, True]
    gap = product(frame, "SAMPLEB_1_001")
    assert gap["price"].fillna(-1).tolist() == [5, 5, -1, -1, 6, 6]
    assert gap["is_listed"].all()


def test_product_without_any_price_is_never_listed(m5):
    prices = m5 / "sell_prices.csv"
    lines = prices.read_text().splitlines(keepends=True)
    prices.write_text("".join(line for line in lines if "CA_1,SAMPLEA_1_002" not in line))
    frame = M5Adapter(m5, "CA_1").load().frame
    assert not product(frame, "SAMPLEA_1_002")["is_listed"].any()


@pytest.mark.parametrize(
    "store, snap",
    [
        ("CA_1", [True, False, False, True, False, True]),
        ("TX_1", [False, True, False, False, False, True]),
    ],
)
def test_events_and_snap_match_the_date_and_state(store, snap):
    rows = product(M5Adapter(SAMPLE, store).load().frame, "SAMPLEA_1_001")
    assert rows["snap"].tolist() == snap
    assert rows["event_name_1"].notna().tolist() == [False, False, False, True, False, False]
    event = rows.iloc[3]
    assert (event["event_name_1"], event["event_type_1"]) == ("EventOne", "Sporting")
    assert (event["event_name_2"], event["event_type_2"]) == ("EventTwo", "Cultural")


def test_promotion_is_left_empty_and_extra_columns_are_expected():
    data = M5Adapter(SAMPLE, "CA_1").load()
    assert data.frame["promotion"].isna().all()
    assert data.report.absent_optional_columns == ("promotion",)
    assert [issue.code for issue in data.report.issues] == ["missing_value"]


def test_cleaning_keeps_extra_columns_aligned():
    raw = M5Adapter(SAMPLE, "CA_1").read()
    raw.loc[0, "units_sold"] = -1
    frame, changes = clean_sales(raw, M5Adapter.extra_columns)
    assert [change.count for change in changes] == [1]
    assert frame["snap"].tolist() == raw["snap"].tolist()[1:]
    assert frame["is_listed"].tolist() == raw["is_listed"].tolist()[1:]


def test_pipeline_saves_parquet_reports_and_reconciliation(m5, tmp_path):
    output, report = ingest_store(load_settings(), "CA_1")
    assert output == tmp_path / "processed" / "m5_CA_1.parquet"
    saved = pd.read_parquet(output)
    expected = M5Adapter(m5, "CA_1").load().frame
    # Parquet does not preserve which pandas string type the category labels use.
    pd.testing.assert_frame_equal(saved, expected, check_dtype=False, check_categorical=False)

    assert {item.name: item.raw for item in report.reconciliation} == {
        "Products": 3, "Rows": 18, "First date": "2030-02-07", "Last date": "2030-02-12",
        "Units sold": 49, "Duplicate rows": 0, "Rows without a price": 4,
        "Rows before the first price": 2, "Rows without a price after the first price": 2,
        "Sum of daily prices": 44.5,
    }
    assert all(item.matches for item in report.reconciliation)
    content = json.loads((tmp_path / "processed" / "m5_CA_1_quality.json").read_text())
    assert content["passed"] is True
    assert content["reconciliation"][1] == {
        "name": "Rows", "raw": 18, "output": 18, "matches": True,
    }
    text = (tmp_path / "processed" / "m5_CA_1_quality.txt").read_text()
    assert "[OK] Units sold: 49 / 49" in text
    assert not list(tmp_path.rglob("*.partial"))


@pytest.mark.parametrize(
    "damage, name",
    [
        (lambda frame: frame.assign(units_sold=frame["units_sold"] + 1), "Units sold"),
        (lambda frame: frame.iloc[1:], "Rows"),
        (lambda frame: frame.assign(price=frame["price"] * 2), "Sum of daily prices"),
    ],
)
def test_mismatch_fails_and_keeps_the_previous_output(m5, monkeypatch, damage, name):
    settings = load_settings()
    output, _ = ingest_store(settings, "CA_1")
    before = output.read_bytes()
    read = M5Adapter.read
    monkeypatch.setattr(M5Adapter, "read", lambda self: damage(read(self)))
    with pytest.raises(ReconciliationError, match=f"{name}: raw .*, output"):
        ingest_store(settings, "CA_1")
    assert output.read_bytes() == before
    assert not list(output.parent.glob("*.partial"))
    assert "MISMATCH" in (output.parent / "m5_CA_1_quality.txt").read_text()


@pytest.mark.parametrize(
    "name", ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
)
def test_missing_file(m5, name):
    (m5 / name).unlink()
    with pytest.raises(DatasetError, match=f"M5 file not found: .*{name}"):
        M5Adapter(m5, "CA_1").read()


def test_unknown_store_lists_the_available_ones():
    with pytest.raises(DatasetError, match="'CA_9' is not in .*CA_1, CA_2, TX_1"):
        M5Adapter(SAMPLE, "CA_9").read()


@pytest.mark.parametrize(
    "name, old, new, message",
    [
        ("calendar.csv", "90102,Sunday,2,2,2030,d_4", "90102,Sunday,2,2,2030,d_40", "no entry.*d_4"),
        ("calendar.csv", "2030-02-09", "2030-02-19", "consecutive"),
        ("calendar.csv", "snap_CA", "snap_XX", "missing required columns: snap_CA"),
        ("sell_prices.csv", "CA_1,SAMPLEA_1_001,90102", "CA_1,SAMPLEA_1_001,90101", "1 repeated"),
        ("sell_prices.csv", "3.25", "cheap", "1 price.*not numbers"),
        ("sell_prices.csv", "3.25", "3.25,extra", "not a well-formed CSV"),
        ("sales_train_evaluation.csv", "dept_id", "dept", "missing required columns: dept_id"),
    ],
)
def test_damaged_files_give_useful_errors(m5, name, old, new, message):
    edit(m5 / name, old, new)
    with pytest.raises(DatasetError, match=message):
        M5Adapter(m5, "CA_1").read()


@pytest.mark.parametrize(
    "new, message",
    [
        ("0,0,,0,8,9", "units_sold is missing in 1 row"),
        ("0,0,-7,0,8,9", "units_sold is negative in 1 row"),
        ("0,0,many,0,8,9", "units_sold is not a finite number in 1 row"),
    ],
)
def test_bad_units_are_rejected(m5, new, message):
    edit(m5 / "sales_train_evaluation.csv", "0,0,7,0,8,9", new)
    with pytest.raises(DataValidationError, match=message):
        ingest_store(load_settings(), "CA_1")


def test_repeated_product_is_rejected(m5):
    edit(m5 / "sales_train_evaluation.csv", "SAMPLEA_1_002,SAMPLEA_1,", "SAMPLEA_1_001,SAMPLEA_1,")
    with pytest.raises(DataValidationError, match="same date, store_id, product_id"):
        ingest_store(load_settings(), "CA_1")


def test_stores_come_from_configuration(m5, monkeypatch):
    assert load_settings().m5_stores == ("CA_1",)
    monkeypatch.setenv("DEMANDIQ_M5_STORES", " ca_1, TX_1,CA_1 ")
    monkeypatch.setenv("DEMANDIQ_DATASET", "m5")
    adapters = get_adapters(load_settings())
    assert [adapter.name for adapter in adapters] == ["m5_CA_1", "m5_TX_1"]
    assert adapters[0].path == m5
    monkeypatch.setenv("DEMANDIQ_M5_STORES", " , ")
    with pytest.raises(ConfigurationError, match="at least one store"):
        load_settings()


def test_command_writes_one_file_per_store(m5, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "CA_1,TX_1")
    assert main(["ingest-m5"]) == 0
    assert "Reconciliation" in capsys.readouterr().out
    files = sorted(path.name for path in (tmp_path / "processed").glob("*.parquet"))
    assert files == ["m5_CA_1.parquet", "m5_TX_1.parquet"]


def test_command_reports_errors(m5, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_M5_STORES", "NOPE")
    assert main(["ingest-m5"]) == 1
    assert "'NOPE' is not in" in capsys.readouterr().err
    (m5 / "calendar.csv").unlink()
    assert main(["ingest-m5"]) == 1
    assert "M5 file not found" in capsys.readouterr().err
