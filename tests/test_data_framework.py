import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demandiq.__main__ import main
from demandiq.config import PROJECT_ROOT, load_settings
from demandiq.errors import ConfigurationError, DatasetError, DataValidationError
from demandiq.ingestion.base import DatasetAdapter, read_csv
from demandiq.ingestion.common_csv import CommonCsvAdapter
from demandiq.ingestion.preprocessing import clean_sales
from demandiq.ingestion.registry import get_adapters
from demandiq.validation.checks import validate_sales
from demandiq.validation.schema import COLUMN_NAMES

DATA = Path(__file__).parent / "data"


def sales(**columns):
    """Two valid rows, with any columns replaced."""
    base = {
        "date": ["2024-01-01", "2024-01-02"], "store_id": ["S1", "S1"],
        "product_id": ["P1", "P1"], "units_sold": ["1", "2"],
    }
    return pd.DataFrame({**base, **columns})


def found(issues):
    return {(issue.code, issue.column): issue.count for issue in issues}


def test_valid_file_loads_with_common_types():
    data = CommonCsvAdapter(DATA / "valid.csv").load()
    frame = data.frame
    assert list(frame.columns) == COLUMN_NAMES
    assert len(frame) == 4
    assert frame["date"].iloc[1] == pd.Timestamp("2024-01-02")
    assert frame["product_id"].tolist() == ["001", "001", "001", "002"]
    assert frame["units_sold"].tolist() == [5, 0, 3, 1.5]
    assert frame["promotion"].tolist() == [True, False, False, True]
    assert pd.isna(frame["price"].iloc[3])
    assert data.report.passed
    assert found(data.report.issues) == {
        ("missing_value", "price"): 1, ("missing_value", "category"): 1,
    }


def test_optional_columns_may_be_absent(tmp_path):
    path = tmp_path / "sales.csv"
    sales().to_csv(path, index=False)
    data = CommonCsvAdapter(tmp_path).load()
    assert list(data.frame.columns) == COLUMN_NAMES
    assert data.frame[["price", "promotion", "category"]].isna().all().all()
    assert data.report.issues == ()
    assert data.report.absent_optional_columns == ("price", "promotion", "category")


def test_invalid_file_reports_every_problem():
    report = CommonCsvAdapter(DATA / "invalid.csv").quality_report()
    assert not report.passed
    assert report.rows == 11
    assert found(report.issues) == {
        ("unexpected_column", None): 1,
        ("invalid_date", "date"): 2,
        ("missing_value", "store_id"): 1,
        ("surrounding_whitespace", "store_id"): 1,
        ("invalid_type", "units_sold"): 1,
        ("missing_value", "units_sold"): 1,
        ("negative_value", "units_sold"): 1,
        ("invalid_type", "price"): 1,
        ("negative_value", "price"): 1,
        ("invalid_type", "promotion"): 1,
        ("missing_value", "category"): 1,
        ("duplicate_row", None): 1,
    }
    dates = next(issue for issue in report.issues if issue.code == "invalid_date")
    assert dates.example_rows == (3, 4)
    assert dates.message == "date is not a real date written as YYYY-MM-DD in 2 row(s): 3, 4"


def test_load_refuses_invalid_data_and_lists_errors():
    with pytest.raises(DataValidationError) as error:
        CommonCsvAdapter(DATA / "invalid.csv").load()
    assert "units_sold is negative in 1 row(s): 7" in str(error.value)
    assert "store_id is missing in 1 row(s): 5" in str(error.value)


@pytest.mark.parametrize(
    "name, message",
    [
        ("does_not_exist.csv", "not found"),
        ("empty.csv", "is empty"),
        ("malformed.csv", "Expected 4 fields in line 3, saw 5"),
        ("malformed_first_row.csv", "first row has more fields than the header"),
        ("unclosed_quote.csv", "not a well-formed CSV"),
    ],
)
def test_unreadable_files(name, message):
    with pytest.raises(DatasetError, match=message) as error:
        CommonCsvAdapter(DATA / name).load()
    assert name in str(error.value)


@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize(
    "name, message",
    [
        ("missing_columns.csv", "store_id, units_sold"),
        ("header_only.csv", "no (data|valid) rows"),
        ("conflicting.csv", "(?i)same date, store_id, product_id"),
    ],
)
def test_unusable_contents_fail_with_or_without_cleaning(name, message, clean):
    with pytest.raises(DataValidationError, match=message):
        CommonCsvAdapter(DATA / name).load(clean=clean)


def test_read_csv_rejects_repeated_columns_and_wrong_encoding(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("date,date\n1,2\n")
    with pytest.raises(DatasetError, match="repeated column names: date"):
        read_csv(path)
    path.write_bytes(b"date,store_id\n2024-01-01,caf\xe9\n")
    with pytest.raises(DatasetError, match="UTF-8"):
        read_csv(path)


def test_read_csv_accepts_bom_and_keeps_blank_lines_and_na_text(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_bytes(
        b"\xef\xbb\xbfdate,store_id,product_id,units_sold\r\n\r\n2024-01-01,NA,P1,5\r\n"
    )
    frame = read_csv(path)
    assert frame["store_id"].tolist() == ["", "NA"]
    assert found(validate_sales(frame)) == {
        ("missing_value", name): 1 for name in ("date", "store_id", "product_id", "units_sold")
    }


@pytest.mark.parametrize("value", ["2024-1-5", "2023-02-29", "2024-01-01 10:00", "20240101"])
def test_only_real_iso_dates_are_valid(value):
    issues = validate_sales(sales(date=["2024-01-01", value]))
    assert found(issues) == {("invalid_date", "date"): 1}


@pytest.mark.parametrize("value", ["inf", "nan", "1,000", "ten"])
def test_units_must_be_finite_numbers(value):
    issues = validate_sales(sales(units_sold=["1", value]))
    assert found(issues) == {("invalid_type", "units_sold"): 1}


def test_already_typed_columns_from_an_adapter():
    frame = sales(
        date=[pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02 09:30")],
        store_id=[1, 1], units_sold=[1, -2], price=[np.nan, np.inf], promotion=[True, False],
    )
    assert found(validate_sales(frame)) == {
        ("invalid_date", "date"): 1, ("negative_value", "units_sold"): 1,
        ("missing_value", "price"): 1, ("invalid_type", "price"): 1,
    }


def test_duplicates_are_split_into_repeats_and_conflicts():
    frame = pd.concat([sales(), sales(units_sold=["1", "9"])])
    issues = validate_sales(frame)
    assert found(issues) == {("duplicate_row", None): 1, ("conflicting_rows", None): 2}
    assert [issue.example_rows for issue in issues] == [(3,), (2, 4)]


def test_cleaning_reports_every_change():
    raw = read_csv(DATA / "invalid.csv")
    before = raw.copy()
    frame, changes = clean_sales(raw)
    pd.testing.assert_frame_equal(raw, before)

    assert [(c.count, c.unit, c.description) for c in changes] == [
        (1, "columns", "dropped, outside the common format: note"),
        (1, "cells", "store_id trimmed of surrounding whitespace"),
        (1, "cells", "price set to missing because it was invalid"),
        (1, "cells", "promotion set to missing because it was invalid"),
        (1, "cells", "price set to missing because it was negative"),
        (2, "rows", "dropped, date is invalid"),
        (1, "rows", "dropped, store_id is missing"),
        (1, "rows", "dropped, units_sold is missing"),
        (1, "rows", "dropped, units_sold is invalid"),
        (1, "rows", "dropped, units_sold is negative"),
        (1, "rows", "dropped, exact repeat of an earlier row"),
    ]
    dropped = sum(c.count for c in changes if c.action == "drop_row")
    assert len(raw) - dropped == len(frame) == 4
    assert frame["units_sold"].tolist() == [5, 6, 7, 8]
    assert frame["store_id"].tolist() == ["S1"] * 4
    assert not [i for i in validate_sales(frame) if i.severity == "error"]


def test_cleaning_valid_data_changes_nothing():
    frame, changes = clean_sales(read_csv(DATA / "valid.csv"))
    assert changes == []
    assert clean_sales(frame)[1] == []
    pd.testing.assert_frame_equal(frame, CommonCsvAdapter(DATA / "valid.csv").load().frame)


def test_row_with_several_problems_is_dropped_and_counted_once():
    _, changes = clean_sales(sales(date=["2024-01-01", ""], units_sold=["1", "-5"]))
    assert [(c.count, c.description) for c in changes] == [(1, "dropped, date is missing")]


def test_changes_are_logged_and_added_to_the_report(caplog):
    data = CommonCsvAdapter(DATA / "invalid.csv").load(clean=True)
    assert data.report.rows == 11
    assert data.report.rows_after_changes == len(data.frame) == 4
    assert "2 rows: dropped, date is invalid" in data.report.to_text()
    assert "Rows: 11 before, 4 after" in data.report.to_text()
    assert "Preprocessing: 2 rows dropped, date is invalid" in caplog.text


def test_report_files_match_the_data(tmp_path):
    report = CommonCsvAdapter(DATA / "valid.csv").quality_report()
    json_path, text_path = report.write(tmp_path / "reports")
    content = json.loads(json_path.read_text(encoding="utf-8"))
    assert content["passed"] is True
    assert (content["rows"], content["stores"], content["products"]) == (4, 2, 2)
    assert (content["first_date"], content["last_date"]) == ("2024-01-01", "2024-01-02")
    assert content["issues"][0]["count"] == 1
    assert "PASSED (0 error(s), 2 warning(s))" in text_path.read_text(encoding="utf-8")


def test_new_adapters_only_need_to_implement_read():
    class Renamed(DatasetAdapter):
        name = "renamed"

        def read(self):
            source = pd.DataFrame(
                {"day": ["2024-01-01"], "shop": ["S1"], "item": ["P1"], "qty": ["3"]}
            )
            return source.rename(columns={
                "day": "date", "shop": "store_id", "item": "product_id", "qty": "units_sold",
            })

    assert len(Renamed(Path("memory")).load().frame) == 1
    with pytest.raises(TypeError):
        DatasetAdapter(Path("memory"))


def test_dataset_is_selected_by_configuration(tmp_path, monkeypatch):
    env_file = tmp_path / "missing.env"
    assert load_settings(env_file).dataset_path == PROJECT_ROOT / "data" / "raw" / "csv"
    monkeypatch.setenv("DEMANDIQ_DATASET", " CSV ")
    monkeypatch.setenv("DEMANDIQ_DATASET_PATH", "tests/data/valid.csv")
    (adapter,) = get_adapters(load_settings(env_file))
    assert isinstance(adapter, CommonCsvAdapter)
    assert len(adapter.load().frame) == 4

    monkeypatch.setenv("DEMANDIQ_DATASET", "unknown")
    with pytest.raises(ConfigurationError, match="DEMANDIQ_DATASET must be one of csv.*unknown"):
        get_adapters(load_settings(env_file))


@pytest.mark.parametrize("name, code", [("valid.csv", 0), ("invalid.csv", 1)])
def test_quality_command_writes_reports(name, code, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEMANDIQ_DATASET", "csv")
    assert main(["quality", str(DATA / name)]) == code
    assert ("PASSED" if code == 0 else "FAILED") in capsys.readouterr().out
    report = json.loads((tmp_path / "reports" / "csv_quality.json").read_text(encoding="utf-8"))
    assert report["passed"] is (code == 0)


def test_quality_command_reports_missing_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEMANDIQ_DATASET", "csv")
    assert main(["quality"]) == 1
    assert "Dataset file not found" in capsys.readouterr().err
