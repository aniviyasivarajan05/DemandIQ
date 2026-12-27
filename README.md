# DemandIQ

DemandIQ is a Python application for retail demand forecasting and inventory optimization.

The project is in active development. The data validation framework is available now;
forecasting and inventory features are on the [roadmap](#roadmap).

## Features

- **Common sales format:** one schema for daily sales by store and product, with optional
  price, promotion and category fields.
- **Dataset adapters:** a small base class for converting source datasets to the common
  format. An adapter for CSV files that already use the common column names is included.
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
| `demandiq/ingestion/` | Adapter base class, adapter selection, CSV reading, preprocessing |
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
| `DEMANDIQ_DATASET` | `csv` | Dataset adapter to use |
| `DEMANDIQ_DATASET_PATH` | `raw/<dataset>` in the data directory | Dataset file or directory |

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

- Ingestion for the M5 dataset and other public retail datasets
- Forecasting models compared with baselines through chronological backtesting
- Prediction intervals with coverage checks
- Inventory policies, replenishment and scenario simulation
- API, interactive dashboard and container deployment
