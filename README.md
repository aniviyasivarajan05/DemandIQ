# DemandIQ

DemandIQ is a Python application for retail demand forecasting and inventory optimization.

The project is in active development. Data validation and M5 ingestion are available now;
forecasting and inventory features are on the [roadmap](#roadmap).

## Features

- **Common sales format:** one schema for daily sales by store and product, with optional
  price, promotion and category fields.
- **Dataset adapters:** a small base class for converting source datasets to the common
  format. Adapters are included for the M5 Forecasting dataset and for CSV files that
  already use the common column names.
- **M5 ingestion pipeline:** converts selected stores to Parquet with prices, events and SNAP
  days, then reconciles the saved file against the raw data.
- **Validation:** checks for missing columns and values, invalid types and dates, negative
  values, duplicates and conflicting rows, with affected row numbers in each message.
- **Transparent preprocessing:** optional cleaning that reports every changed cell and
  dropped row with counts. Conflicting rows raise an error instead of being guessed at.
- **Data quality reports:** JSON for automation and plain text for review.
- **Configuration:** settings from environment variables or a `.env` file.

## Architecture

```
source file -> dataset adapter -> validation -> typed sales data
                                      |      \-> quality report (JSON, text)
                                      \-> preprocessing (optional)
```

| Path | Responsibility |
| --- | --- |
| `demandiq/config.py` | Settings and their validation |
| `demandiq/ingestion/` | Dataset adapters, preprocessing and the M5 pipeline |
| `demandiq/validation/` | Common sales format, checks and quality reports |
| `demandiq/__main__.py` | Command line interface |
| `tests/` | Automated tests and small sample files |

The `features`, `forecasting`, `evaluation`, `inventory`, `analytics`, `api` and
`dashboard` packages define the intended structure and contain no functionality yet.

## Setup

Requires Python 3.12. Commands are for Windows PowerShell.

```powershell
git clone https://github.com/aniviyasivarajan05/DemandIQ.git
cd DemandIQ
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m demandiq
```

The last command checks the configuration and creates the local data directory.

To change settings, copy `.env.example` to `.env` and edit it:

| Setting | Default | Purpose |
| --- | --- | --- |
| `DEMANDIQ_DATA_DIR` | `data` | Location of datasets and reports |
| `DEMANDIQ_LOG_LEVEL` | `INFO` | Logging detail |
| `DEMANDIQ_DATASET` | `csv` | Dataset adapter for quality reports: `csv` or `m5` |
| `DEMANDIQ_DATASET_PATH` | `raw/<dataset>` in the data directory | Dataset file or directory |
| `DEMANDIQ_M5_STORES` | `CA_1` | M5 stores to process, separated by commas |

## Usage

Generate a quality report for a file:

```powershell
.\.venv\Scripts\python.exe -m demandiq quality tests/data/valid.csv
```

Without a path, the command uses the configured dataset. Reports are printed and saved to
`data/reports/`. The exit code is 1 when the data has errors. For an example of a failing
report, use `tests/data/invalid.csv`.

Load validated data from Python:

```python
from pathlib import Path

from demandiq.ingestion.common_csv import CommonCsvAdapter

data = CommonCsvAdapter(Path("tests/data/invalid.csv")).load(clean=True)
print(data.frame)             # typed, valid rows
print(data.report.to_text())  # issues found and changes made
```

With the default `clean=False`, `load()` raises an error if the data is invalid.

### M5 ingestion

Download the [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
data and place `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` in
`data/raw/m5/`. Then run:

```powershell
.\.venv\Scripts\python.exe -m demandiq ingest-m5
```

Each store in `DEMANDIQ_M5_STORES` is processed separately and saved as
`data/processed/m5_<store>.parquet`, next to a JSON and a text quality report. The output has
one row per product and date: the common columns below plus `department`, `state`, two event
names and types, `snap` and `is_listed`.

- `is_listed` is false before a product's first recorded price. The product was not yet on
  sale, so its zero units are not zero demand.
- Missing prices stay empty. `promotion` is also empty, because M5 does not record promotions.
- `snap` is the SNAP flag for the store's own state.
- Row, product and unit counts, the date range, duplicates and prices are recalculated from the
  raw files and compared with the saved file. On any mismatch the command fails and the previous
  output is kept.

### Input format

| Column | Required | Values |
| --- | --- | --- |
| `date` | Yes | `YYYY-MM-DD` |
| `store_id` | Yes | Text |
| `product_id` | Yes | Text |
| `units_sold` | Yes | Number, zero or greater |
| `price` | No | Number, zero or greater |
| `promotion` | No | `true`, `false`, `1` or `0` |
| `category` | No | Text |

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Roadmap

- Ingestion for further public retail datasets
- Forecasting models compared with baselines through chronological backtesting
- Prediction intervals with coverage checks
- Inventory policies, replenishment and scenario simulation
- API, interactive dashboard and container deployment
