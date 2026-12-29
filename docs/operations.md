# Operations

Settings, services, pipeline, monitoring and security.

## Installation

| File | Installs |
| --- | --- |
| `requirements.txt` | The dashboard only; Streamlit Community Cloud reads this file |
| `requirements-api.txt` | The API only, without PyTorch or training libraries |
| `requirements-dev.txt` | Everything: pipeline, training, API, dashboard and tests |

## Settings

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

## Database and API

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

## Dashboard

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

## Pipeline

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
  [other datasets](datasets.md#other-datasets) as well.

What was finished is recorded in `data/pipeline/`.

## Monitoring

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

## Experiment tracking

```powershell
.\.venv\Scripts\python.exe -m demandiq record-runs
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db
```

The first command records the saved backtest and final test results of every model with settings, metrics,
interval coverage and data period. Nothing is trained, and results that are already recorded are not added again.
The second opens MLflow at <http://127.0.0.1:5000>. Everything stays in `data/mlflow/`.

## Containers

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

## Security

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
