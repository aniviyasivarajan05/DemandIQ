# Datasets

How each source is converted, checked and used. The files are not part of this repository.

## Quality reports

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

## Input format

| Column | Required | Values |
| --- | --- | --- |
| `date` | Yes | `YYYY-MM-DD` |
| `store_id` | Yes | Text |
| `product_id` | Yes | Text |
| `units_sold` | Yes | Number, zero or greater |
| `price` | No | Number, zero or greater |
| `promotion` | No | `true`, `false`, `1` or `0` |
| `category` | No | Text |

## M5 ingestion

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

## Other datasets

One command converts any dataset. Without `--dataset` it uses `DEMANDIQ_DATASET`:

```powershell
.\.venv\Scripts\python.exe -m demandiq ingest --dataset favorita
```

Place the files in `data/raw/<dataset>/`. Outputs and quality reports are saved to
`data/processed/`. `ingest --dataset m5` does the same as `ingest-m5`. With another dataset,
`DEMANDIQ_DATASET_PATH` is not used, because it belongs to the configured one.

| Dataset | Source | Files used | One row is |
| --- | --- | --- | --- |
| `favorita` | [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) | `train.csv`, `stores.csv`, `transactions.csv`, `holidays_events.csv` | Units of a product family per store and day |
| `rossmann` | [Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales) | `train.csv`, `store.csv` | Revenue of a store per day |
| `online_retail_ii` | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | `online_retail_II.xlsx`, both sheets | An invoice line |
| `instacart` | Instacart Market Basket Analysis (Kaggle) | `orders.csv`, `order_products__prior.csv`, `order_products__train.csv`, `products.csv`, `aisles.csv`, `departments.csv` | Three tables: an order, an item in an order, a product |

Check the terms of each source before using or sharing the data. The files are not part of this
repository.

Only Favorita uses the common sales format. The other datasets keep formats of their own, and
fields that a source does not have are never filled in. What the data of each dataset allows (not
every analysis is available in the application yet):

| Analysis | `m5` | `favorita` | `rossmann` | `online_retail_ii` | `instacart` |
| --- | --- | --- | --- | --- | --- |
| Demand forecasting | Yes | Yes, per family | No | No | No |
| Inventory planning | Yes | No | No | No | No |
| Revenue forecasting | Yes | No | Yes | No | No |
| Price analysis | Yes | No | No | Yes | No |
| Promotion analysis | No | Yes | Yes | No | No |
| Recency, frequency and monetary value (RFM) | No | No | No | Yes | No |
| Basket analysis | No | No | No | Yes | Yes |
| Reorder behavior | No | No | No | Yes | Yes |
| Retention analysis | No | No | No | Yes | No |
| Return analysis | No | No | No | Yes | No |

`require_analysis(dataset, analysis)` in `demandiq/ingestion/analyses.py` raises an error with the
reason for anything else. The forecasting commands work on converted M5 stores and refuse to run
when another dataset is configured.

**Favorita**

- `product_id` is a product family. `units_sold` can be fractional. There are no prices.
- `promoted_items` counts promoted items in the family. The yes/no `promotion` column stays empty.
- `transactions` is the store's total for the day, repeated for every family, so never sum it across
  families. It is known only afterwards, so it is not a valid input for forecasts.
- `is_holiday` covers national holidays and those of the store's own state or city. A holiday that was
  moved counts on its new date; the original date is named in `transferred_holiday`.
- Zero units can mean that a store was closed or not yet open. There are no rows for 25 December.

**Rossmann**

- `revenue` is money, not units. There is no `units_sold` column, so it cannot be used as demand.
- `is_open` is false on closed days, whose zero revenue is not zero demand.
- 181 stores have missing days, mostly from July to December 2014. They are not filled.

**Online Retail II**

- Both sheets contain 1 to 9 December 2010. The adapter checks that the 22,523 rows are identical
  and keeps one copy. If they differ, it stops.
- All other lines are kept and marked. `line_type` is `sale`, `cancellation`, `stock_adjustment` or
  `debt_adjustment`; `code_type` separates products from postage, fees, vouchers and similar codes.
  `is_return`, `is_zero_price`, `is_missing_customer` and `is_repeated_line` mark further cases.
- For product sales, use `line_type` `sale` with `code_type` `product`. 22.5% of lines have no customer.

**Instacart**

- There are no dates, prices or quantities. `order_number` gives the sequence of one user's orders,
  and `days_since_prior_order` stops at 30.
- Items are read and saved in chunks. Orders in the `test` set have no items.

Every conversion is compared with totals calculated separately from the raw files, and with the size
of the published dataset. On any difference the command fails and keeps the previous output.
