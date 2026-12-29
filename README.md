# DemandIQ

DemandIQ is a Python application for retail demand forecasting and inventory optimization.

The project is in active development. Data validation, dataset ingestion, exploratory analysis,
feature engineering, statistical and machine learning forecasting, rolling backtests and
prediction intervals are available now, as are reorder points, safety stock, order recommendations
and a stock simulation. An [API](#database-and-api) serves the saved results from PostgreSQL, and a
[dashboard](#dashboard) shows them. One [pipeline](#pipeline) runs all M5 steps, and the API and the
dashboard run in [containers](#containers).

## Features

- **Common sales format:** one schema for daily sales by store and product, with optional
  price, promotion and category fields.
- **Dataset adapters:** a small base class for converting source datasets to the common
  format, or to a format of their own when they record something else. Adapters are included for
  M5, Favorita, Rossmann, Online Retail II, Instacart and CSV files that already use the common
  column names.
- **Supported analyses:** each dataset states what it can be used for, and other uses are refused
  with the reason.
- **M5 ingestion pipeline:** converts selected stores to Parquet with prices, events and SNAP
  days, then reconciles the saved file against the raw data.
- **Validation:** checks for missing columns and values, invalid types and dates, negative
  values, duplicates and conflicting rows, with affected row numbers in each message.
- **Exploratory analysis:** summary tables and an HTML report of charts covering demand
  distribution, trend, seasonality, products, events, SNAP days and prices.
- **Leakage-safe features:** sales lags and rolling statistics that respect the forecast
  horizon, plus calendar, event, SNAP and price features.
- **Statistical forecasting:** naive, seasonal naive, moving average, ETS and ARIMA models,
  compared on identical products and dates in a validation period.
- **Machine learning forecasting:** Random Forest, XGBoost and LightGBM models trained across all
  products, tuned before the validation period and compared with the statistical models.
- **Rolling backtests:** every model refitted before each of five past periods, with a report on
  accuracy, stability, bias and run time. Interrupted runs resume safely.
- **Weekly LightGBM models:** one model per forecast week, each using the newest sales it safely
  can, and a 50/50 average with the 28-day moving average.
- **Neural network:** one small LSTM for all products, compared with the other models on the same
  backtest windows.
- **Prediction intervals:** quantiles of daily sales and of total demand over 7, 14 and 28 days,
  built from past forecast errors and checked for coverage in time order.
- **Final evaluation:** frozen models and intervals scored once on a reserved test period.
- **Transparent preprocessing:** optional cleaning that reports every changed cell and
  dropped row with counts. Conflicting rows raise an error instead of being guessed at.
- **Customer analysis:** recency, frequency and net value per customer, rule-based segments, K-means
  clusters, monthly cohort retention, and products by net revenue and return rate.
- **Basket analysis:** product pairs with support, confidence and lift, checked in separate orders, and
  reorder rates by product, aisle and department.
- **Price analysis:** how often prices change, price elasticity by department and product with 95%
  intervals and reliability checks, and a price what-if limited to changes seen in the data.
- **Promotion analysis:** promoted items against unit sales by product family, and revenue on days with
  and without promotions.
- **Inventory analysis:** ABC-XYZ classes, reorder points and safety stock from the forecast of total
  demand, order quantities, stockout risk, days of cover and overstock, with every assumption labelled.
- **Order recommendations:** whether to order, how much and why, within pack, minimum, cover and budget rules,
  with conflicts between rules flagged, and a newsvendor calculation for single selling periods.
- **Policy simulation:** day-by-day comparison with a simple policy on simulated demand and on real past
  sales, also at similar stock, and scenarios for demand, lead time, service level, budget and costs.
- **API:** saved results from PostgreSQL over HTTP, with search, filters, paging and a limited simulator. Every
  value states whether it is real, forecast, assumed or simulated.
- **Dashboard:** eleven pages on demand, forecasts, stock, orders, prices, promotions, customers and baskets,
  with filters, a price what-if, a stock simulator and CSV downloads.
- **Pipeline:** all M5 steps in order, skipping finished ones and never tuning a model again.
- **Monitoring:** data quality, input drift, forecast errors and interval coverage, each with pass, warning or fail.
- **Experiment tracking:** saved backtest and final test results in MLflow.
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
| `demandiq/ingestion/` | Dataset adapters, preprocessing, conversion pipelines and supported analyses |
| `demandiq/validation/` | Table formats, checks and quality reports |
| `demandiq/analytics/` | Exploration, customer, return, basket, reorder, price and promotion analyses |
| `demandiq/features/` | Feature engineering |
| `demandiq/forecasting/` | Statistical, machine learning and LSTM models and their pipelines |
| `demandiq/evaluation/` | Forecast accuracy metrics, rolling backtests and interval coverage |
| `demandiq/inventory/` | Stock files, product classes, inventory formulas, order rules, simulation and reports |
| `demandiq/database/` | PostgreSQL tables, migrations and the loader |
| `demandiq/api/` | HTTP endpoints and their request and response formats |
| `demandiq/dashboard/` | Dashboard: API client, shared styles and charts, and one file for each page |
| `streamlit_app.py`, `.streamlit/` | Start file and theme of the dashboard |
| `demandiq/pipeline.py` | The flow that runs the M5 steps |
| `demandiq/monitoring.py`, `demandiq/tracking.py` | Checks of data and forecasts, and recording in MLflow |
| `Dockerfile`, `compose.yaml`, `docker/` | Images, local containers and their test |
| `.github/workflows/ci.yml` | Checks, tests and image builds for each push |
| `demandiq/charts.py` | Charts and the HTML page used by the reports |
| `demandiq/storage.py` | Reading and safely replacing pipeline files |
| `demandiq/__main__.py` | Command line interface |
| `tests/` | Automated tests and small sample files |

## Setup

Requires Python 3.12, and PostgreSQL for the API. Commands are for Windows PowerShell.

```powershell
git clone https://github.com/aniviyasivarajan05/DemandIQ.git
cd DemandIQ
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m demandiq
```

The last command checks the configuration and creates the local data directory.

| File | Installs |
| --- | --- |
| `requirements.txt` | The dashboard only; hosting services read this file |
| `requirements-api.txt` | The API only, without PyTorch or training libraries |
| `requirements-dev.txt` | Everything: pipeline, training, API, dashboard and tests |

To change settings, copy `.env.example` to `.env` and edit it:

| Setting | Default | Purpose |
| --- | --- | --- |
| `DEMANDIQ_DATA_DIR` | `data` | Location of datasets and reports |
| `DEMANDIQ_LOG_LEVEL` | `INFO` | Logging detail |
| `DEMANDIQ_DATASET` | `csv` | Dataset for `quality` and `ingest`: `csv`, `m5`, `favorita`, `rossmann`, `online_retail_ii` or `instacart` |
| `DEMANDIQ_DATASET_PATH` | `raw/<dataset>` in the data directory | Dataset file or directory |
| `DEMANDIQ_M5_STORES` | `CA_1` | M5 stores to process, separated by commas |
| `DEMANDIQ_FORECAST_HORIZON` | `28` | Days ahead to forecast, from 1 to 329 |
| `DEMANDIQ_TRAINING_DAYS` | all history | Days of history used to train machine learning models |
| `DEMANDIQ_DEFAULT_MODEL` | `blend_50_50` | Preferred forecast model |
| `DEMANDIQ_FALLBACK_MODEL` | `moving_average_28` | Model to use where the preferred one is not available |
| `DEMANDIQ_LEAD_TIME_DAYS` | `7` | Assumed days from order to delivery |
| `DEMANDIQ_REVIEW_PERIOD_DAYS` | `7` | Assumed days between two looks at the stock |
| `DEMANDIQ_SERVICE_LEVEL` | `0.95` | Wanted chance of no stockout, from 0.5 to 0.99 |
| `DEMANDIQ_ORDERING_COST` | `5` | Assumed cost of one order of one product |
| `DEMANDIQ_HOLDING_RATE` | `0.25` | Assumed holding cost a year, as a share of unit cost |
| `DEMANDIQ_UNIT_COST_SHARE` | `0.7` | Assumed unit cost as a share of price |
| `DEMANDIQ_PACK_SIZE` | `6` | Assumed units per pack; orders are whole packs |
| `DEMANDIQ_MINIMUM_ORDER` | `6` | Assumed smallest order of one product, in units |
| `DEMANDIQ_COVER_LIMIT_DAYS` | `84` | Days of demand that stock may reach by an order |
| `DEMANDIQ_COVER_LIMIT_DAYS_FOOD` | `42` | The same, for food |
| `DEMANDIQ_ORDER_BUDGET` | none | Money for all orders of one review |
| `DEMANDIQ_SALVAGE_SHARE` | `0.5` | Assumed value of an unsold unit, as a share of unit cost |
| `DEMANDIQ_SELLING_PERIOD_DAYS` | `7` | Days of the newsvendor calculation |
| `DEMANDIQ_FIXED_COVER_WEEKS` | `4` | Weeks of recent sales that the simple policy fills up to |
| `DEMANDIQ_SIMULATION_RUNS` | `100` | Number of simulated runs |
| `DEMANDIQ_SIMULATION_DAYS` | `84` | Days per run |
| `DEMANDIQ_DATABASE_URL` | none | PostgreSQL address for the API, such as `postgresql://user:password@localhost:5432/demandiq` |
| `DEMANDIQ_TEST_DATABASE_URL` | none | A separate database for the tests, which delete its contents |
| `DEMANDIQ_CORS_ORIGINS` | `http://localhost:8501` | Websites that may call the API from a browser |
| `DEMANDIQ_SIMULATIONS_PER_MINUTE` | `30` | Simulations that one address may request from the API per minute |
| `DEMANDIQ_API_URL` | `http://127.0.0.1:8000` | Where the dashboard finds the API |
| `DEMANDIQ_STOCK_PATH` | `raw/inventory/stock_<store>.csv` in the data directory | Current stock |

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

### Other datasets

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

### Customer and product analysis

Each analysis has one command and works on one converted dataset. Any other dataset is refused with the
reason.

```powershell
.\.venv\Scripts\python.exe -m demandiq segment-customers --dataset online_retail_ii
.\.venv\Scripts\python.exe -m demandiq retention --dataset online_retail_ii
.\.venv\Scripts\python.exe -m demandiq returns --dataset online_retail_ii
.\.venv\Scripts\python.exe -m demandiq baskets --dataset instacart
.\.venv\Scripts\python.exe -m demandiq reorders --dataset instacart
```

Tables, `summary.md` and `report.html` are saved to `data/reports/<dataset>/<analysis>/`. The results
describe patterns, not causes. The customers of Online Retail II and the users of Instacart are different
people and are never combined.

**Customer value.** Recency is the number of days from the last purchase to 2011-12-10, the day after the
last transaction. Frequency is the number of orders. Net value is sales minus cancellations and returns.

- Lines without a customer ID (233,126 product lines, £2.57 million net) and lines that are not products
  (5,813 lines, -£0.07 million net) are left out. The rest is 86.8% of the total net value.
- The source does not link cancellations to orders. A cancellation is matched to the latest earlier sale
  with the same customer, product, price and quantity. An order cancelled completely is not a purchase.
  Other cancellations only lower the net value.

**Segments.** The first rule that applies decides. "Active" means a purchase in the last 90 days.

| Segment | Rule | Customers | Share of net value |
| --- | --- | --- | --- |
| New | First purchase in the last 90 days | 591 (10.1%) | 2.3% |
| Champions | Active, at least 10 orders, net value in the top 20% | 708 (12.1%) | 60.9% |
| Loyal | Active, at least 4 orders | 1,087 (18.6%) | 15.1% |
| Occasional | Active, fewer than 4 orders | 490 (8.4%) | 2.6% |
| At risk | Last purchase 91 to 365 days ago, at least 4 orders | 544 (9.3%) | 8.5% |
| Cooling off | Last purchase 91 to 365 days ago, fewer than 4 orders | 830 (14.2%) | 3.3% |
| Lost | Last purchase more than 365 days ago | 1,589 (27.2%) | 7.2% |

The names are labels for these rules, not predictions. The limits are chosen by judgement.

**Clusters.** K-means runs on standardised logarithms of the same three values, for 2 to 8 clusters and ten
seeds each. The best silhouette wins among counts with at least 3 clusters, a mean agreement between seeds
of at least 0.9 and at least 5% of customers in every cluster. This selects four clusters. Their
silhouette of 0.37 is weak: they divide a continuous spread and are not distinct types. Two clusters
score 0.44 but only separate active from inactive customers. Agreement with the segments is partial
(adjusted Rand index 0.35), so the rule-based segments, which are easier to explain, are the main result.
The 57 outliers, possibly wholesale buyers, hold 28.5% of net value.

**Retention.** Of customers first seen after December 2009, 20.9% bought again one month later, 18.4% after
six months and 18.4% after twelve. The December 2009 cohort is reported separately because it includes
earlier customers, and the incomplete last month is left out of averages.

**Returns.** Return rates are units cancelled or returned per unit sold, ranked for products in at least 50
orders. `largest_return_share` shows when a single cancellation decides the rate, which is so for 12 of the
15 highest.

**Baskets.** Pairs are counted with sparse matrices in the prior orders and kept only from 1,000 orders.
Support is the share of orders with both products, confidence the share of orders with one that also have
the other, and lift the support divided by what independent products would give. Of 11,318 pairs with a
lift above 1, 91.9% are confirmed in the train orders, with an approximate 95% interval above 1. Those are
later orders of the same users, so they show that pairs persist, not that they hold for other people.
The highest lifts are mostly varieties of one product.

**Reorders.** 59.0% of items had been ordered before by the same user. `days_since_prior_order` is capped at
30, so the analysis gives the median and the share at the cap, not a mean.

### Price and promotion analysis

```powershell
.\.venv\Scripts\python.exe -m demandiq elasticity --dataset m5
.\.venv\Scripts\python.exe -m demandiq what-if FOODS_3_681 1.25 --dataset m5
.\.venv\Scripts\python.exe -m demandiq promotions --dataset favorita
.\.venv\Scripts\python.exe -m demandiq promotion-revenue --dataset rossmann
```

Tables, `summary.md` and `report.html` are saved to `data/reports/m5_<store>/elasticity/`,
`data/reports/favorita/promotions/` and `data/reports/rossmann/promotions/`. `what-if` reads the saved
elasticity results and only prints its answer.

**These are associations, not effects.** Prices and promotions are planned: promotions are often placed in
busy periods, and prices cut because a product sells badly or together with advertising that the data does
not record. There is no cost data, so profit and return on promotions are not calculated.

**Price changes, M5 store CA_1.** Prices are set per week. 31% of the 3,049 products never changed price, the
median number of changes in five years is 1 and the median change is 7.5%. 35 product-weeks with a price
over 3 times above or below the product's median are treated as errors and left out of the estimates.

**Elasticity by department.** A Poisson regression on weekly units, which allows weeks without sales. Every
product is compared with itself and has its own trend. Every week has its own level in each department,
which absorbs season, events and SNAP. Weeks before a product went on sale and the reserved test period
are not used. An elasticity of -2 means sales about 2% lower where the price is 1% higher.

| Department | Elasticity (95% interval) | First half | Second half |
| --- | --- | --- | --- |
| FOODS_1 | -2.9 (-4.0 to -1.8) | -2.5 | -2.4 |
| FOODS_2 | -1.4 (-2.1 to -0.7) | -1.3 | -2.3 |
| FOODS_3 | -2.5 (-2.9 to -2.1) | -2.2 | -2.4 |
| HOBBIES_1 | -1.5 (-2.3 to -0.7) | -1.0 | -1.9 |
| HOBBIES_2 | -1.2 (-2.0 to -0.3) | -1.0 | -1.5 |
| HOUSEHOLD_1 | -2.3 (-3.4 to -1.2) | -1.2 | -2.1 |
| HOUSEHOLD_2 | -0.7 (-1.3 to -0.2) | -1.1 | -0.1 |

Only FOODS_2 differs between the halves by more than chance explains. The intervals are wide, so agreement
is a weak confirmation, and in the second half HOUSEHOLD_2 shows no clear link with price.

**Elasticity by product.** 493 products have at least 4 price changes, a price range of 10%, 104 weeks on
sale and 52 weeks with sales. The other 2,556 are marked as not enough data. Doubtful estimates are kept
and marked:

| Result | Products |
| --- | --- |
| Extreme, beyond 5 in either direction | 117 |
| Wrong sign, higher prices with higher sales | 120 (146 with extreme ones) |
| Not precise, interval includes zero or is wider than 1.5 either side | 246 |
| Not stable, halves differ | 2 |
| Not checked, too little variation in one half | 3 |
| Reliable | 5 |

- The five are all in FOODS_3, and three of them share the same price history, so they are not five
  independent findings. For most products, use the department estimate as a rough guide only.
- Prices stay the same for months while sales drift, so usual standard errors are far too small. The error
  is measured instead, by moving the prices in time. With prices moved to wrong dates, 12% of products still
  seem to react where 5% are expected, so product intervals remain somewhat too narrow.
- Only clear results pass, so reliable estimates tend to be too large.

**What-if.** Works for reliable products only. The new price must lie within the prices seen, and the change
must not exceed the largest single cut or rise seen. The range covers uncertainty in the elasticity, not
normal ups and downs in sales.

**Promoted items, Favorita.** The number of promoted items is related to a family's unit sales, controlling
for every store's weekday pattern, calendar months, holidays, events and make-up workdays. Dates before
2014-04-01, when promotions are first recorded, are left out. 26 of 33 families have enough promotions; in
25 sales are clearly higher with more promoted items, and in BREAD/BAKERY the difference is not clear.
Against no promoted items, the usual number goes with a median of 9% higher sales (9% as well when stores
are compared on the same date). School and office supplies, 591% higher, show the limits: promotions there
probably coincide with the start of school.

**Promotion days, Rossmann.** This is revenue, not units. On open days, a store takes 38.8% more on promotion
days than on the same weekday without a promotion, and 38.9% (36.0% to 41.9%) after allowing for months and
holidays. The difference falls from 60% on Mondays to 21% on Fridays and is similar in every year.
Promotions never run at weekends, so nothing can be said about those days.

### Exploratory analysis

```powershell
.\.venv\Scripts\python.exe -m demandiq explore
```

For each converted store, this writes `summary.md`, `report.html` (interactive charts, viewable
offline) and one CSV file per table to `data/reports/m5_<store>/`. Rows before a product went on
sale are excluded. The results describe associations, not causes.

### Feature engineering

```powershell
.\.venv\Scripts\python.exe -m demandiq build-features
```

Features are saved to `data/features/m5_<store>.parquet`, with one row per product on sale and
date. `units_sold` is the target. With the default 28-day horizon the features are:

| Group | Features |
| --- | --- |
| Product | `category`, `department` |
| Sales lags | `sales_lag_28`, `_35`, `_42`, `_56`, `_364` |
| Rolling sales, 7, 28 and 56 days | `sales_mean_*`, `sales_std_*`, `sales_zero_share_*` |
| Calendar | `day_of_week` (Monday is 0), `is_weekend`, `day_of_month`, `week_of_year`, `month`, `year` |
| Events | `event_name_1`, `event_type_1`, `event_name_2`, `event_type_2`, `is_event`, `snap` |
| Price | `price`, `price_change_7`, `price_change_28`, `price_to_average` |

- **No sales leakage:** sales features use only sales at least one horizon before the target
  date. The four recent lags move with the horizon, in whole weeks.
- **Known future inputs:** event, SNAP and price features describe the target date. They assume
  the event calendar and prices for the forecast period are known when forecasting. If prices
  are not planned that far ahead, accuracy measured with these features will be optimistic.
- **Missing history:** lags and windows that reach before a product went on sale are left empty.
- **Price features:** `price_change_*` compares the price with 7 or 28 days earlier.
  `price_to_average` divides it by the product's average price up to that date.

### Statistical forecasting

```powershell
.\.venv\Scripts\python.exe -m demandiq forecast
```

The last forecast horizon in the data (28 days by default) is reserved as a final test period and
is not used. The horizon before it is the validation period, and models learn only from earlier
sales, starting when each product went on sale.

| Model | Forecast |
| --- | --- |
| `naive` | Last day repeated |
| `seasonal_naive` | Last week repeated |
| `moving_average_28` | Mean of the last 28 days |
| `ets` | Exponential smoothing with an additive weekly pattern |
| `arima` | ARIMA(1,0,1)(0,1,1) with a weekly season |

The first three run on every product. ETS and ARIMA run on a reproducible sample of 200 products,
stratified by category and sales volume. All five also run on total sales per department. If a
model fails, seasonal naive replaces it and the reason is recorded. Negative forecasts are set to
zero and counted.

Forecasts, metrics, diagnostics and the sample are saved to `data/forecasts/m5_<store>/`.
Forecasts have the columns `store_id`, `product_id`, `date`, `model`, `forecast` and
`forecast_origin`, the last day of sales that the model could use. In the department file,
`product_id` holds the department.

Validation results for store CA_1, 2016-03-28 to 2016-04-24:

| Model | WAPE, all 3,049 products | WAPE, 200-product sample | WAPE, 7 departments |
| --- | --- | --- | --- |
| `naive` | 93.2% | 90.0% | 26.7% |
| `seasonal_naive` | 88.8% | 86.7% | 15.5% |
| `moving_average_28` | 74.5% | 71.9% | 19.4% |
| `ets` | not run | 71.9% | 13.6% |
| `arima` | not run | 70.7% | 10.1% |

These come from a single 28-day period, so small differences between models are not conclusive.
WAPE is total absolute error divided by total units sold. The metrics file also has MAE, RMSE,
MASE, RMSSE and bias (positive means over-forecasting).

### Machine learning forecasting

Run `build-features` and `forecast` first, then:

```powershell
.\.venv\Scripts\python.exe -m demandiq train-models
```

Random Forest, XGBoost and LightGBM each learn one model across all products from the features
above. The steps keep later sales out of every decision:

1. Three or four fixed settings per model are trained on the earlier history and scored on the
   28 days before the forecast origin. The boosting models also stop adding trees there.
2. The settings with the lowest RMSSE are trained again on all history up to the origin.
3. The validation period is forecast once. The final test period is not used.

XGBoost and LightGBM use Tweedie or Poisson objectives, which suit sales that are often zero.
Random Forest trains on a random sample of 500,000 rows. Categories that were not seen in training
are treated as missing. One store takes about ten minutes and 3 to 4 GB of memory; set
`DEMANDIQ_TRAINING_DAYS` to use less history.

Models, forecasts, every tuning trial, metrics by category and sales volume, and feature
importance are saved to `data/models/m5_<store>/`. Model files use joblib, which can run code when
loaded, so only open files you created.

Validation results for store CA_1, 2016-03-28 to 2016-04-24:

| Model | RMSSE, all products | WAPE, all products | RMSE, all products | RMSSE, sample | WAPE, sample |
| --- | --- | --- | --- | --- | --- |
| `moving_average_28` | 0.713 | 74.5% | 2.260 | 0.749 | 71.9% |
| `lightgbm` | 0.717 | 74.5% | 2.167 | 0.744 | 71.4% |
| `xgboost` | 0.717 | 74.6% | 2.150 | 0.745 | 71.8% |
| `random_forest` | 0.722 | 75.2% | 2.174 | 0.747 | 72.1% |
| `arima` | not run | not run | not run | 0.733 | 70.7% |

On this period the machine learning models do not beat the 28-day moving average on RMSSE. They
have a lower RMSE and are more accurate for high-volume products, but less accurate for low-volume
ones. ARIMA is the most accurate on the product sample by RMSSE and WAPE. The differences are small
and come from one 28-day period.

### Rolling backtest

Run `train-models` first, then:

```powershell
.\.venv\Scripts\python.exe -m demandiq backtest
```

The backtest covers five consecutive forecast horizons ending just before the final test period,
which stays unused. Before each one, every model is refitted on earlier sales only. The machine
learning models keep their saved settings and number of rounds. MASE and RMSSE divide errors by the
typical day-to-day change in each product's earlier sales; products whose sales never changed have
no such scale, so they are left out and counted.

Each window is saved to `data/backtests/m5_<store>/windows/` when it finishes. Running the command
again continues from there, and repeats any window whose data, settings, code or library versions
have changed. The same directory holds `summary.txt`, `report.html` with charts, and CSV tables by
window, category, sales volume and forecast week. One store takes about 14 minutes.

Results for store CA_1, 2015-12-07 to 2016-04-24, as mean and standard deviation over the four
windows that were not used for tuning:

| Model | RMSSE, all products | WAPE, all products | Bias, all products | RMSSE, sample | Seconds per window |
| --- | --- | --- | --- | --- | --- |
| `moving_average_28` | 0.687 (0.018) | 77.5% | -2.4% | 0.714 (0.031) | 0.1 |
| `lightgbm` | 0.692 (0.020) | 76.9% | -2.3% | 0.716 (0.031) | 16 |
| `xgboost` | 0.694 (0.018) | 77.3% | -1.8% | 0.719 (0.030) | 33 |
| `random_forest` | 0.703 (0.015) | 79.6% | +0.4% | 0.725 (0.027) | 65 |
| `seasonal_naive` | 0.903 (0.029) | 91.6% | -0.9% | 0.932 (0.025) | 0.1 |
| `naive` | 0.909 (0.036) | 104.3% | +23.2% | 0.959 (0.043) | 0.1 |
| `ets` | not run | not run | not run | 0.710 (0.027) | 4, sample only |
| `arima` | not run | not run | not run | 0.710 (0.026) | 38, sample only |

Among these models the recommendation is `moving_average_28`. The rule, set before the results were known, takes the
fastest model within 1% of the lowest mean RMSSE, if its average bias is at most 5%. The leading
models are very close. LightGBM has the lowest WAPE and a 7% lower RMSE than the moving average, so
it is the better choice where large errors on high-volume products matter most.

The machine learning settings were chosen on the window starting 2016-02-29, which is why it is left
out of these averages. That window is also later than three of the others, so the settings were not
chosen using only data available at those times. Five windows covering five months do not
represent a whole year.

### LightGBM with one model per forecast week

```powershell
.\.venv\Scripts\python.exe -m demandiq backtest-weekly
```

The LightGBM model above serves all 28 days, so it can only use sales that are at least 28 days old.
This command trains one model for each forecast week instead. Weeks 1, 2, 3 and 4 use sales from at
least 7, 14, 21 and 28 days before the target date, so no model sees a sale after the forecast
origin. The LightGBM settings stay the same. Only the number of boosting rounds is chosen again, for
each week on its own seven days of the tuning window. `blend_50_50` is the plain average of
`lightgbm_weekly` and `moving_average_28`, with fixed weights.

The command uses the same five windows and reuses the saved results of the existing models, running
`backtest` first if they are missing or out of date. It resumes in the same way. Results are saved
to `data/backtests/m5_<store>/weekly/`. One store takes about 7 minutes.

Revenue RMSSE weights each product by its revenue in the 28 days before the forecast. It is not the
official M5 competition score. Results for store CA_1, all products, as means over the four windows
not used for tuning, with the standard deviation of RMSSE:

| Model | RMSSE | Revenue RMSSE | MASE | WAPE | RMSE | Bias | Seconds per window |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `blend_50_50` | 0.681 (0.019) | 0.809 | 0.924 | 75.8% | 2.173 | -2.1% | 50 |
| `moving_average_28` | 0.687 (0.018) | 0.844 | 0.904 | 77.5% | 2.326 | -2.4% | 0.1 |
| `lightgbm_weekly` | 0.687 (0.019) | 0.801 | 0.954 | 75.8% | 2.131 | -1.8% | 50 |
| `lightgbm` | 0.692 (0.020) | 0.808 | 0.947 | 76.9% | 2.162 | -2.3% | 16 |

Seconds cover training and forecasting. Building the features is not included.

#### Default model

The default model is `blend_50_50`, with `moving_average_28` as the fallback. Compared with the
moving average, over the four windows not used for tuning, the blend has:

- RMSSE 0.95% lower (0.681 against 0.687), and lower in all five windows by 0.4% to 1.2%
- revenue RMSSE 4.2% lower (0.809 against 0.844), and lower in all five windows by 2.9% to 4.9%
- RMSE 6.6% lower and WAPE 1.7 percentage points lower
- MASE 2.2% higher, which is worse. It is also less accurate for products with low sales.

This choice departs from the backtest's recommendation rule, which was set before any results were
known. The rule selects `moving_average_28`: its RMSSE is 0.96% above the blend's, just inside the
1% limit within which the faster model is preferred. The blend was chosen after seeing the results,
because it is lower on both RMSSE and revenue RMSSE and a run of a few minutes is acceptable. The
RMSSE gain is small. On the [final test period](#final-evaluation) the blend was again better than the
moving average, but weekly LightGBM and the LSTM were slightly better than the blend.

Prediction intervals are built for the default model. The backtest commands always compare all
models and do not use these settings, and no command uses the fallback yet.

Rounds were chosen on seven days per week, which is little data, and the limitations of the backtest
above apply here too.

### Neural network

```powershell
.\.venv\Scripts\python.exe -m demandiq backtest-lstm
```

This adds one small LSTM (about 75,000 weights) for all products to the same five windows, reusing
the saved results of the other models. It resumes after an interruption in the same way. Results,
models and tuning trials are saved to `data/backtests/m5_<store>/lstm/`.

- **Inputs:** the last 56 days of sales, price, calendar, events and SNAP, and embeddings for
  product, department and category. All 28 days are forecast at once from the calendar, events,
  SNAP and prices of the target dates, which are assumed to be known.
- **Scaling:** each product's sales are divided by its typical day-to-day change in the training
  data. Days before a product was on sale are excluded from scales and training targets, and are
  masked in the input.
- **Training:** a Tweedie loss, which suits sales that are often zero, on 100,000 random samples per
  epoch from the last 730 possible forecast origins. The network starts from the recent sales level
  and learns differences from it.
- **Tuning:** three settings with up to 10 epochs each, scored on the window starting 2016-02-29 and
  trained on earlier dates only. The three were almost equal (RMSSE 0.6881 to 0.6884). The model uses
  a hidden size of 96 and 9 epochs, and is trained again before every window.
- **Device:** a CUDA GPU if PyTorch finds one, otherwise the CPU. `requirements-dev.txt` installs the CPU
  version. One store takes about 20 minutes on an 8-core laptop CPU, of which tuning takes 7.

Results for store CA_1, all products, as means over the four windows not used for tuning, with the
standard deviation of RMSSE:

| Model | RMSSE | Revenue RMSSE | MASE | WAPE | RMSE | Bias | Seconds per window |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lstm` | 0.679 (0.017) | 0.807 | 0.897 | 75.7% | 2.189 | -2.3% | 136 |
| `blend_50_50` | 0.681 (0.019) | 0.809 | 0.924 | 75.8% | 2.173 | -2.1% | 50 |
| `moving_average_28` | 0.687 (0.018) | 0.844 | 0.904 | 77.5% | 2.326 | -2.4% | 0.1 |
| `lightgbm_weekly` | 0.687 (0.019) | 0.801 | 0.954 | 75.8% | 2.131 | -1.8% | 50 |

The LSTM is the most accurate single model on RMSSE and MASE, but it is not clearly better than the
blend, so the default model stays the same. Its RMSSE is 0.3% lower than the blend's and better in
three of these four windows, while its RMSE is 0.7% higher and it takes almost three times as long.
In the Christmas window the blend is better. A difference of 0.002 in RMSSE is no larger than the
changes between training epochs. The backtest's fixed rule also selects `blend_50_50` here.

Repeated runs give identical forecasts on the same computer, but not if a tool limits the number of
threads. The LSTM was trained with one random seed, so the variation between seeds is not known. It cannot be
selected as the default model, and prediction intervals do not cover it.

### Prediction intervals

```powershell
.\.venv\Scripts\python.exe -m demandiq forecast-quantiles
```

This creates the quantiles 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95 and 0.99 for the default model,
which give 50%, 80% and 90% intervals. It uses the saved backtest forecasts and takes about a minute
for one store, or longer if the backtests have to run first. Results are saved to
`data/backtests/m5_<store>/quantiles/`: quantiles as Parquet, metrics as CSV, `summary.txt` and
`report.html` with calibration charts.

Two methods are compared:

- `past_errors` takes the forecast errors of earlier backtest windows, divides them by the square
  root of the forecast and pools them by category, sales volume and forecast week (for totals, by
  category, sales volume and number of days). Groups with fewer than 200 errors leave out the
  category first, then use wider groups. The quantiles of these errors are scaled back and added to
  the forecast.
- `recent_sales` is the baseline: the quantiles of each product's own last 56 days.

Each window uses only errors from earlier windows. The first window therefore only supplies errors,
and four are evaluated. Quantiles for total demand over the next 7, 14 and 28 days are built from
errors in those totals, because adding up daily quantiles would give intervals that are far too
wide. Negative quantiles are raised to zero and counted, and quantiles never cross.

Results for store CA_1, 2016-01-04 to 2016-04-24:

| Forecast | Method | Pinball loss | 50% interval covers | 80% covers | 90% covers | 90% width |
| --- | --- | --- | --- | --- | --- | --- |
| Daily | `past_errors` | 0.279 | 50.4% | 79.2% | 89.7% | 3.9 |
| Daily | `recent_sales` | 0.284 | 78.2% | 90.0% | 94.0% | 3.7 |
| Total, 7 days | `past_errors` | 1.000 | 48.7% | 79.9% | 90.0% | 14.7 |
| Total, 7 days | `recent_sales` | 1.105 | 56.7% | 77.6% | 84.3% | 11.6 |
| Total, 14 days | `past_errors` | 1.735 | 50.1% | 80.7% | 90.3% | 25.7 |
| Total, 14 days | `recent_sales` | 2.104 | 47.5% | 67.3% | 74.1% | 16.3 |
| Total, 28 days | `past_errors` | 3.151 | 50.5% | 80.8% | 90.3% | 47.7 |
| Total, 28 days | `recent_sales` | 4.442 | 36.9% | 51.6% | 57.6% | 21.7 |

`past_errors` is recommended. For total demand it is clearly better. For daily sales its pinball loss
is only 1.7% lower, but its coverage is much closer to the targets.

Pooling by category corrected intervals that were too narrow for FOODS and too wide for the other
categories. Coverage of the 90% interval without and with it:

| Category | Daily | 7 days | 14 days | 28 days |
| --- | --- | --- | --- | --- |
| FOODS | 84.2% to 89.4% | 86.0% to 90.4% | 85.7% to 90.5% | 85.4% to 90.1% |
| HOBBIES | 92.8% to 90.3% | 92.3% to 90.2% | 93.2% to 90.7% | 93.8% to 91.6% |
| HOUSEHOLD | 94.9% to 89.6% | 94.9% to 89.3% | 95.3% to 89.8% | 94.8% to 89.9% |

It also lowered the mean pinball loss by 0.5% to 1.1%. The loss did not fall everywhere: it rose by
0.6% for daily HOUSEHOLD sales and 0.7% for 7-day HOBBIES totals. For FOODS, the loss of the 0.99
quantile rose by 4% to 8%, the price of higher upper quantiles.

Coverage is close to target on average but some under-coverage remains:

- **FOODS totals in the first evaluated window:** the 90% interval covers only 86% to 87% of totals,
  because errors of one earlier window were available. In later windows it covers 89% to 94%.
- **Products that sell almost every day:** for products with under 25% zero days, the daily 80%
  interval covers 74% and the 90% interval 86%. Most of the misses are below the interval; 96% of
  sales are at or below the 0.95 quantile. Totals for these products are on target.
- **Products that rarely sell:** for products with 75% or more zero days, 92% of totals are at or
  below the 0.95 quantile and 97% at or below the 0.99 quantile.
- **HOUSEHOLD in the last window:** the 90% interval covers 88% of 7-day totals and 89% of daily sales.
- **Daily sales with many zeros:** 55% of product days have no sales, and sales are whole numbers. An
  interval that starts at zero can only miss at the top, while one that starts just above zero
  misses every day without sales. The 50% interval covers 37% to 72% of days, depending on how often
  a product sells nothing. Totals are affected much less.
- **Low-volume and HOBBIES products:** the baseline still has the lower daily pinball loss.

The evaluation covers four windows in four months. The errors of the first window include the
Christmas closure.

### Final evaluation

```powershell
.\.venv\Scripts\python.exe -m demandiq evaluate-holdout
```

The last 28 days of the data, 2016-04-25 to 2016-05-22, were not used for any earlier result. This
command trains the models once more on sales up to 2016-04-24, with the settings saved by the
backtests, and forecasts that period. It needs the results of `backtest-lstm` and
`forecast-quantiles`, and takes about five minutes for one store. Results are saved to
`data/backtests/m5_<store>/holdout/`.

Test sales are removed from the data before any model sees it and are used only for scoring. All
settings are written to `frozen.json` before training. A later run reuses the saved forecasts and is
refused if settings, data, model code or library versions have changed, so the period cannot be used
to compare variants. The evaluation was run once, and nothing was changed afterwards.

Results for store CA_1, 3,049 products, with the backtest mean without the tuning window in
brackets:

| Model | RMSSE | Revenue RMSSE | WAPE | MAE | RMSE | Bias, units a day | Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lstm` | 0.743 (0.679) | 0.793 (0.807) | 71.9% (75.7%) | 1.129 (1.064) | 2.194 (2.189) | -0.060 | -3.8% |
| `lightgbm_weekly` | 0.750 (0.687) | 0.793 (0.801) | 72.7% (75.8%) | 1.141 (1.066) | 2.212 (2.131) | -0.070 | -4.4% |
| `blend_50_50` (default) | 0.751 (0.681) | 0.802 (0.809) | 73.0% (75.8%) | 1.146 (1.064) | 2.243 (2.173) | -0.070 | -4.5% |
| `moving_average_28` | 0.764 (0.687) | 0.832 (0.844) | 74.8% (77.5%) | 1.174 (1.087) | 2.347 (2.326) | -0.071 | -4.5% |
| `seasonal_naive` | 0.982 (0.903) | 1.048 (1.096) | 86.8% (91.6%) | 1.363 (1.286) | 2.738 (2.809) | -0.087 | -5.6% |

- **The default model is not the best here.** It beats the moving average on every accuracy metric
  (RMSSE by 1.8%, revenue RMSSE by 3.6%), but the LSTM and weekly LightGBM beat it on every one. The LSTM's
  RMSSE is 1.1% lower. The default was fixed before this evaluation and stays the same; changing it
  should rest on new data, not on this period.
- **RMSSE is about 10% higher than in the backtest, for every model**, and above all five backtest
  windows. RMSSE counts every product equally, and about two thirds of the increase comes from
  products with sales on at most a quarter of the previous 56 days. Many of them began to sell again:
  of 185 products without a sale in the 28 days before the period, 157 sold during it (85%, against
  28% to 50% in the backtest). For products that sold on more than half of the days, the blend's
  RMSSE is the same as in the backtest. The data does not show why the products returned.
- **WAPE and revenue RMSSE are slightly better than in the backtest**, because they give little
  weight to those products. MAE is higher because more units were sold per day.
- **All models forecast too little.** Units sold rose by 4.7% from the previous 28 days.

Intervals of the default model, built from the errors of the five backtest windows, with the coverage
in the backtest in brackets:

| Forecast | 50% interval covers | 80% covers | 90% covers | At or below 0.95 | At or below 0.99 | Pinball loss |
| --- | --- | --- | --- | --- | --- | --- |
| Daily | 46.3% (50.4%) | 77.2% (79.2%) | 88.6% (89.7%) | 94.1% (95.0%) | 98.8% (99.0%) | 0.300 (0.279) |
| Total, 7 days | 48.9% (48.7%) | 78.4% (79.9%) | 88.5% (90.0%) | 93.7% (94.9%) | 98.0% (98.8%) | 1.028 (1.000) |
| Total, 14 days | 47.9% (50.1%) | 78.7% (80.7%) | 88.5% (90.3%) | 92.9% (95.2%) | 98.3% (98.9%) | 1.853 (1.735) |
| Total, 28 days | 48.7% (50.5%) | 78.2% (80.8%) | 89.4% (90.3%) | 93.1% (95.2%) | 98.2% (99.0%) | 3.557 (3.151) |

Intervals are slightly too narrow: the 90% interval misses its target by 0.6 to 1.5 percentage points.
FOODS is close to target (89% daily, 90% to 91% for totals), while the 90% interval covers only 86% to
88% of HOUSEHOLD totals.
The weakest group is again products with 75% or more zero days: the 90% interval covers 83% of
their totals, and 86% are at or below the 0.95 quantile. Safety stock based on these quantiles would
be too low for products that rarely sell.

This is one store and one 28-day period, so small differences between models are not conclusive.

### Inventory analysis

```powershell
.\.venv\Scripts\python.exe -m demandiq sample-stock
.\.venv\Scripts\python.exe -m demandiq inventory
```

`inventory` needs the results of `evaluate-holdout` and a stock file. The first run trains the default model
once more, with its frozen settings, on all sales up to 2016-05-22, and forecasts 2016-05-23 to 2016-06-19.
This takes about 90 seconds; later runs reuse the forecast and take a few seconds. The events, SNAP days and
prices of those days come from the M5 files. Forecasts are saved to `data/forecasts/m5_<store>/future/`,
and product figures, summaries and `report.html` to `data/inventory/m5_<store>/`.

**Assumptions.** M5 has no stock levels, lead times, suppliers or costs. Lead time, review period, service
level, ordering cost, holding rate and unit cost are settings (see [Setup](#setup)). The defaults are
placeholders, not findings. They are repeated in the summary, the report and the tables that use them.

**Stock file.** `sample-stock` writes made-up stock, marked `simulated` in every row, and never replaces a
file with actual stock. A file of your own needs these columns, with one row per product:

| Column | Rules |
| --- | --- |
| `store_id`, `product_id` | A product of the store |
| `stock_date` | The last day of sales before the forecast |
| `on_hand`, `on_order` | Whole units, zero or more |
| `source` | `actual` or `simulated` |

**Classes.** ABC ranks products by revenue of the last 52 weeks: A up to 80% of it, B up to 95%, C the rest. XYZ
uses the coefficient of variation of weekly sales: X up to 0.5, Y up to 1, Z above. Weeks before a product
went on sale do not count. Products with fewer than 13 weeks are "New", and those without sales "No sales".

| Store CA_1, products (share of revenue) | X | Y | Z | New | No sales |
| --- | --- | --- | --- | --- | --- |
| A | 663 (50.0%) | 510 (26.5%) | 75 (3.5%) | 0 | 0 |
| B | 164 (2.8%) | 632 (10.1%) | 137 (2.1%) | 0 | 0 |
| C | 15 (0.1%) | 355 (2.6%) | 497 (2.3%) | 0 | 1 |

**Formulas**

- *Reorder point:* the quantile, at the service level, of total demand over lead time plus review period. It
  comes from past errors of forecast totals over the same number of days, from 1 to 28. Daily quantiles are
  never added up: that would give 65% more for CA_1.
- *Safety stock:* the reorder point minus expected demand, never below zero.
- *Order quantity (EOQ):* √(2DS/H), with D in units per year (mean daily forecast × 365), S the cost of an
  order and H the holding rate times unit cost. It is 0 without demand and empty without a price. It ignores
  shelf life and space, and exceeds 90 days of demand for 1,367 products.
- *Stockout risk:* the chance that demand is more than the stock on hand during the lead time, and more than
  the stock on hand and on order during lead time plus review period. The second assumes that everything on
  order arrives in time.
- *Days of cover:* stock divided by the mean daily forecast.
- *Overstock:* units on hand and on order beyond what demand over the 28 forecast days stays within, at the
  service level.

**Comparison with the z-score formula.** The textbook formula is z × σ × √days, with σ the standard deviation
of daily sales over the last 56 days. This is how often demand over 14 days stayed within the reorder point
in the four backtest windows that have earlier errors (target 95%):

| Sales volume | Forecast errors | z-score formula | Mean safety stock, units |
| --- | --- | --- | --- |
| Low | 95.2% | 89.5% | 5.9 against 3.6 |
| Medium | 95.4% | 87.6% | 11.0 against 6.2 |
| High | 94.9% | 84.6% | 29.0 against 15.2 |

- For every group, the formula assumes that errors of different days are independent. They are not: over 14
  days, errors are 1.45 to 1.8 times as large as it expects, although it is about right for a single day.
- Slow sellers have two more problems. Their sales are mostly zeros with rare peaks, which a normal curve
  misses. After 56 days without any variation, usually without sales, the formula asks for no safety stock,
  yet 26% of these products sold something in the next 14 days.
- A single unusual peak has the opposite effect and inflates σ, and with it the formula's safety stock.

**Limits.** Sales are not demand: when a product was out of stock, nobody could buy it, and M5 does not record
when. Forecasts and safety stock may therefore be too low. Lead time is treated as never varying.

### Order recommendations and simulation

```powershell
.\.venv\Scripts\python.exe -m demandiq recommend
.\.venv\Scripts\python.exe -m demandiq simulate
.\.venv\Scripts\python.exe -m demandiq scenarios
```

They use the forecast and stock file of `inventory` and take about 2, 30 and 25 seconds for CA_1. Tables,
`summary.md` and `report.html` go to `recommendations/`, `simulation/` and `scenarios/` in
`data/inventory/m5_<store>/`.

**Costs, lead times, order rules and starting stock are assumptions.** The amounts below are results of a
calculation, not savings of a real business.

**Order rules.** An order is due when stock on hand and on order is at or below the reorder point. The quantity
is the EOQ, or the gap to the reorder point if that is larger, up to the cover limit, in whole packs and not
below the minimum order. `decided_by` names the rule that decided. Two conflicts are flagged: the smallest
order exceeds the cover limit (it is still recommended), or the cover limit keeps stock below the reorder point.
With the simulated stock, 1,683 of 3,049 products are due. The cover limit decides 1,387 of these orders, and
148 products have a conflict.

**Budget.** Orders with the most avoided lost sales per unit of cost come first. In 300 small random examples
in the tests, this reaches on average more than 95% of the exact best choice, and never less than half. What is left out is
saved in `left_out.csv`.

**Newsvendor.** For one selling period without a second order, stock covers demand with probability
margin / (margin + loss on an unsold unit), which is 46% with the default costs.

**Simulation.** Each day has deliveries, then sales, then orders on review days. Unmet demand is lost. The simple
policy fills every product up to four weeks of recent sales at each review. There are two kinds of demand:

- *Simulated:* the forecast plus complete courses of past errors, so that errors persist as they did in reality.
  It is built around the forecast that the proposed policy uses, which favours that policy.
- *Replayed:* real sales of four consecutive backtest windows, with only the forecasts and errors of the time.
  The first two weeks are not scored.

| Demand | Policy | Fill rate | Stockout days | Average stock | Orders | Holding | Ordering | Lost margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Simulated | Proposed | 96.6% | 1.5% | 167,219 | 9,962 | 21,823 | 49,810 | 13,778 |
| Simulated | Fixed, 4 weeks | 95.3% | 4.4% | 129,474 | 20,190 | 16,503 | 100,951 | 19,142 |
| Simulated | Fixed, similar stock | 96.6% | 3.2% | 167,006 | 21,706 | 21,515 | 108,530 | 13,285 |
| Replayed | Proposed | 98.2% | 0.9% | 140,969 | 11,035 | 22,458 | 55,175 | 6,003 |
| Replayed | Fixed, 4 weeks | 95.4% | 8.9% | 87,786 | 23,366 | 13,884 | 116,830 | 17,242 |
| Replayed | Fixed, similar stock | 96.4% | 7.5% | 140,981 | 22,643 | 22,118 | 113,215 | 13,051 |

- **On simulated demand, the proposed policy does not fill more demand at similar stock** (-0.06 points, 90% of
  runs from -0.27 to +0.13). Its lower cost there comes only from placing half as many orders, and so from
  the assumed cost per order. At service levels of 80% and below it fills less than fixed cover would.
- On replayed sales it fills 1.8 points more at similar stock (95% range 1.5 to 2.2). Most of this comes from 662
  products that had paused before a forecast and that the simple policy does not restock (86.1% against 70.7%).
  For all other products the fill rates are 99.7% and 99.5%.

| Scenario, simulated demand | Fill rate: proposed | Fixed, 4 weeks | Assumed total cost: proposed | Fixed, 4 weeks |
| --- | --- | --- | --- | --- |
| Base | 96.6% | 95.3% | 85,411 | 136,596 |
| Demand +20%, not foreseen | 95.5% | 93.8% | 99,087 | 154,316 |
| Demand -20%, not foreseen | 97.5% | 96.6% | 73,527 | 120,570 |
| Lead time 14 days, planned | 94.2% | 90.7% | 121,830 | 150,732 |
| Lead time 14 days, unplanned | 91.9% | 90.7% | 99,152 | 150,732 |
| Service level 90% | 96.2% | 95.3% | 77,708 | 136,596 |
| Service level 99% | 97.3% | 95.3% | 117,340 | 136,596 |
| Budget 40,400 per review | 75.4% | 75.4% | 130,743 | 140,186 |
| Holding cost doubled | 96.5% | 95.3% | 107,001 | 153,098 |
| Ordering cost a fifth | 96.3% | 95.3% | 45,426 | 55,835 |

The policies hold different stock in this table. **With half the usual spending, the proposed policy is not
better:** the same fill rate with stockouts on 37% of product days against 25%, because it buys few large orders.

**Limits.** All products share one lead time, pack size, minimum order and cost structure. Deliveries are always
complete. Stock does not expire. Lost customers and substitutes are ignored. Real sales may already be
limited by empty shelves. The budget choice looks one review ahead and does not make orders smaller. The default
forecast model was chosen with the same backtest windows that are replayed, which may favour the proposed policy.
Each report comes from one set of assumptions; other costs can change the ranking.

### Database and API

Create an empty PostgreSQL database, set `DEMANDIQ_DATABASE_URL` in `.env`, then load the saved results and start
the API:

```powershell
.\.venv\Scripts\python.exe -m demandiq load-database
.\.venv\Scripts\python.exe -m uvicorn demandiq.api.app:create_app --factory --port 8000
```

The documentation, where every endpoint can be tried, is at <http://127.0.0.1:8000/docs>.

**Loading.** `load-database` creates or updates the tables, then replaces their contents with the results of the
commands above. It needs `explore`, `backtest-lstm`, `evaluate-holdout`, `inventory`, `recommend`, `simulate`,
`scenarios` and `elasticity` for M5, `promotions`, `promotion-revenue`, `segment-customers`, `retention` and
`baskets` for the other datasets, and names the command if something is missing. Everything happens in one
transaction: row counts and totals are compared with the source files, and any difference undoes the load. It can
be repeated at any time.

For store CA_1 it stores 775,971 rows in 101 MB and takes about 10 seconds. To stay small, the database has daily
totals by department for the whole period, but daily sales of single products for the last 180 days only. Raw
rows and single customers are not stored.

**Endpoints**, all below `/api/v1`:

| Endpoint | Content |
| --- | --- |
| `GET /live` | Whether the API itself runs, for process monitors |
| `GET /health` | Whether the API and its database work |
| `GET /datasets`, `/datasets/{name}` | The datasets and the analyses each one allows |
| `GET /overview` | Key figures of the store |
| `GET /products`, `/products/{product_id}`, `/products/{product_id}/sales` | Products and their daily sales |
| `GET /sales` | Sales by day, week or month and by store, category or department |
| `GET /forecasts`, `/forecasts/totals`, `/forecasts/{product_id}` | Forecasts, with quantiles for each product |
| `GET /models/comparison`, `/models/final-test` | Backtests of all models, and the final evaluation |
| `GET /inventory`, `/inventory/summary` | Stock figures by product, classes and assumptions |
| `GET /recommendations` | What to order, how much and why |
| `GET /simulation`, `/scenarios` | Saved policy comparison and scenarios |
| `POST /simulation/run` | A new simulation of some products with other assumptions |
| `GET /prices/departments`, `/prices/products`, `/prices/what-if` | Elasticities, and sales associated with another price |
| `GET /promotions` | Sales with and without promotions |
| `GET /customers` | Customer segments, clusters and retention |
| `GET /baskets` | Products bought together |

Lists of products and pairs have `page` and `page_size` (up to 200), filters and `sort`.

**Kinds of values.** Each response has `data`, `notes` with the limits of the values, and `value_types` with the
kind of every field:

| Kind | Meaning |
| --- | --- |
| `real` | Recorded in a dataset, or calculated from recorded values only, including estimates such as elasticities |
| `forecast` | Made by a forecasting model, or measures how well one did |
| `assumed` | A cost, lead time, rule or target that no dataset records, or a result that needs one |
| `simulated` | Made up, or calculated from made-up stock or demand |

A value calculated from several kinds has the last of them in this table. With the stock file of `sample-stock`,
stock levels and everything calculated from them are `simulated`.

**Simulator.** `POST /simulation/run` runs both order policies with the saved assumptions and with the given ones:

| Input | Limits |
| --- | --- |
| `product_ids`, or `category` or `department` with `product_limit` | Up to 50 products; by default the 20 with the most revenue |
| `lead_time_days` | 1 to 21, and with the review period no longer than the forecast |
| `service_level` | 0.5 to 0.99 |
| `demand_change` | -0.5 to 1, not foreseen by the policies |
| `holding_rate` | 0.01 to 1 |
| `order_budget` | 0 to 1,000,000 per review, for the selected products |
| `runs`, `days` | 10 to 100 (default 30), 28 to 84 (default 56) |

It uses the code of `scenarios` and gives the same figures for the same products, runs and days. The largest request
takes under a second on a laptop. One runs at a time, and each address may request 30 a minute
(`DEMANDIQ_SIMULATIONS_PER_MINUTE`). Behind a proxy, or through the dashboard, all users share one address.

**Errors** have the form `{"error": {"code", "message", "problems"}}`: 404 for something that does not exist, 422
for invalid input, 429 for too many simulations, and 503 when the database or its data is not available. They contain no internal details. The
API only reads the database, except for the lock that keeps it from reading during a load. It has no user
accounts, so do not put data in the database that may not be public.

**Migrations.** After a change to `demandiq/database/models.py`, create a revision with
`.\.venv\Scripts\python.exe -m alembic revision --autogenerate -m "describe the change"` and review it.
`load-database` applies it.

### Dashboard

Start the API as described above, then in a second window:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

It opens at <http://localhost:8501>. For an API at another address, set `DEMANDIQ_API_URL`. On Windows, prefer
`127.0.0.1` to `localhost`, which can add two seconds to each new connection.

| Group | Page | Content |
| --- | --- | --- |
| | Overview | Forecast demand, forecast improvement, stockouts, overstock, top orders, sales by category and weekday |
| Forecasting | Product Forecasts | Search and filters, past sales, forecast and prediction ranges of each product |
| | Model Comparison | Backtest and final test of all models, and whether the prediction ranges hold |
| Inventory | Stock Status | Stock against the order rules, ABC-XYZ classes and assumptions, with CSV download |
| | Recommendations | What to order and why, with filters and CSV download |
| | Simulator | Both order policies with other lead times, service levels, demand, holding rates and budgets |
| Market | Pricing | Price sensitivity, and a what-if for the products whose data allows one |
| | Promotions | Sales with and without promotions |
| | Customers | Segments, clusters and returning customers |
| | Baskets | Products bought together |
| Data | Datasets | Sources, limits and assumptions |

- All values come from the API. The dashboard reads no files and has no access to the database.
- Tags beside the titles say whether values are real, forecast, assumed or simulated, as stated by the API. For
  tables, the line below names the kind of each column. The notes of the API are at the end of each page.
- **The data is historical.** M5 ends in May 2016, and each page states the period of its data.
- The chart of the whole store has no prediction range, because ranges of single products cannot be added up. The
  Overview shows a range for one product instead.
- Answers are kept for 10 minutes. "Reload data" in the menu asks the API again, for example after a load.
- A hosted API that sleeps when idle is given 120 seconds to start, and the page loads when it answers. After that,
  the page says what is wrong and offers to try again. Simulations are never sent again without a click.

The theme is in `.streamlit/config.toml`; styles, cards, tables and charts are in `demandiq/dashboard/ui.py`.

### Pipeline

```powershell
.\.venv\Scripts\python.exe -m demandiq pipeline --plan
.\.venv\Scripts\python.exe -m demandiq pipeline
```

The first command shows what would run and why; the second runs it as one [Prefect](https://www.prefect.io) flow:
`ingest-m5`, `explore`, `build-features`, `forecast`, `train-models`, `backtest`, `backtest-weekly`,
`forecast-quantiles`, `backtest-lstm`, `check-holdout`, `sample-stock`, `inventory`, `recommend`, `simulate`,
`scenarios`, `elasticity`, `monitor`, `record-runs` and `load-database`. No Prefect server or account is needed.

- **Skipping:** a step is skipped while its input files, settings and results are unchanged. With nothing to do, a
  run takes about 15 seconds. `--rerun STEP` repeats a step. Changes to the code are not noticed.
- **Restarting:** after a failure, the next run continues with the step that failed. An unavailable database or a
  file held open by another program is tried again after 10 and 60 seconds; other errors stop the run at once.
- **No new tuning:** the steps from `ingest-m5` to `backtest-lstm`, apart from `explore`, are protected. If their inputs or results change, the
  pipeline stops instead of training again. Results made earlier by the single commands are accepted.
- **Final evaluation:** `check-holdout` only checks that the saved evaluation belongs to the present models. The
  pipeline never runs `evaluate-holdout`; on a new computer, it stops there and asks for it.
- **Database:** without `DEMANDIQ_DATABASE_URL`, `load-database` is left out. It needs the results of the
  [other datasets](#other-datasets) as well.

What was finished is recorded in `data/pipeline/`.

### Monitoring

```powershell
.\.venv\Scripts\python.exe -m demandiq monitor
```

The report is saved to `data/reports/m5_<store>/monitoring/`. The exit code is 1 if a check fails.

| Group | Compared | Warning | Fail |
| --- | --- | --- | --- |
| Data quality | Last 28 days: missing days, repeated rows, invalid sales | | Any |
| | Products on sale, against the year before | 5% change | 20% change |
| | Products on sale without a price | 1% | 5% |
| Input drift | Units, prices and sales by category, against the year before | Stability index 0.1 | 0.25 |
| | Units sold per day, against earlier 28-day periods | Outside their range | More than one range outside |
| Forecast | Error, RMSE and bias, against the backtest periods | Outside their range | More than one range outside |
| Interval coverage | 50%, 80% and 90% intervals for days and 28-day totals | 2 points from the target | 5 points |

For CA_1, 14 checks pass and 5 give a warning: sales in the last 28 days were above all earlier periods (4,787 a
day against at most 4,722), RMSE (2.243 against at most 2.192) and bias (-4.5% against at least -4.1%) are slightly
outside the backtest range, and the daily 50% and 80% intervals cover 46.3% and 77.2%. The limits were set before
these results. They compare the final evaluation period; M5 has no later sales to monitor.

### Experiment tracking

```powershell
.\.venv\Scripts\python.exe -m demandiq record-runs
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

The first command records the saved backtest and final test results of every model with settings, metrics,
interval coverage and data period. Nothing is trained, and results that are already recorded are not added again.
The second opens MLflow at <http://127.0.0.1:5000>. Everything stays in `data/mlflow/`.

### Containers

With Docker, choose a password of letters and digits and start PostgreSQL, the API and the dashboard:

```powershell
$env:DEMANDIQ_DB_PASSWORD = "<your password>"
docker compose up --detach --build --wait
$env:DEMANDIQ_DATABASE_URL = "postgresql://demandiq:$($env:DEMANDIQ_DB_PASSWORD)@127.0.0.1:5433/demandiq"
.\.venv\Scripts\python.exe -m demandiq load-database
```

The dashboard is at <http://localhost:8501> and the API at <http://localhost:8000/docs>. All ports are open to this
computer only. `docker compose down` stops everything and keeps the database.

The images contain only the code and what `requirements-api.txt` or `requirements.txt` install. They run as an
ordinary user with a read-only file system, and hold no data, results or secrets.

**Memory of the API** on Windows with the CA_1 results, as the working set of the process:

| | Before | Now |
| --- | --- | --- |
| After the start | 269 MB | 138 MB |
| Highest during simulations | 559 MB | 247 MB |

This needs the packages of `requirements-api.txt` only; with all packages installed, more is loaded. Outside the
containers, also set `OPENBLAS_NUM_THREADS=1`.

### Security

- **Access:** the API has no user accounts and only reads. Browsers may call it only from the websites in
  `DEMANDIQ_CORS_ORIGINS`, without wildcards or cookies.
- **Input:** all values have limits, bodies are limited to 20,000 bytes, a query to 10 seconds and simulations to
  one at a time. Errors do not reveal the server, the database or the query.
- **Secrets** belong in `.env` or the environment. They are not logged, and Prefect does not store them.
- **Checks:** each push searches the whole history for secrets and all dependencies for known vulnerabilities.

Two known vulnerabilities are accepted, because no fixed version exists and the affected functions are not used:

| Package | Vulnerability | Why it does not apply |
| --- | --- | --- |
| Pillow 13.0.0, used by Streamlit | CVE-2026-137940 | Needs image arithmetic (`ImageMath`), which the project never uses |
| LightGBM 4.7.0, development only | CVE-2026-92786 | Needs a manipulated model file; only models trained here are read |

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
.\.venv\Scripts\python.exe -m pytest -n 5 --dist loadfile
.\.venv\Scripts\python.exe -m ruff check .
```

`-n 5` uses five processes and takes about 4 minutes; leave out both options to use one.

The tests of the database, the API and the dashboard need `DEMANDIQ_TEST_DATABASE_URL` and are skipped without it. They delete
the contents of that database, and refuse to run if its name does not contain "test". No test can reach the
database in `DEMANDIQ_DATABASE_URL`.

GitHub Actions runs all of this for each push to `main` and each pull request, with a PostgreSQL service. It also
builds both images, starts them with `compose.yaml`, loads small synthetic data and checks the API and the dashboard,
including outages and restarts (`docker/test_compose.py`).

## Roadmap

- Hosted deployment
