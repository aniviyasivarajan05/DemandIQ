# DemandIQ

Retail demand forecasting and inventory planning, from raw sales data to order recommendations.

**[Open the live dashboard](https://demandiq-retail.streamlit.app)** · [API documentation](https://demandiq-api-taic.onrender.com/docs) · [Release notes](CHANGELOG.md)

> The first visit can take about a minute, because the free API sleeps when nobody uses it and has to wake up.

![Overview page with forecast demand, stock figures, and past sales with the forecast](docs/images/overview.png)

## The problem

A shop has to order before it knows what it will sell. Too little stock loses sales, and too much ties up money and
space. This is hard for single products, because most sell rarely and irregularly: in the store used here, 55% of
product days have no sales.

DemandIQ forecasts daily sales for each product, states how uncertain each forecast is, and turns both into reorder
points, order quantities and a comparison of ordering policies. Every value in the API and the dashboard is marked as
real, forecast, assumed or simulated.

## Main results

All results are for store CA_1 of the M5 dataset: 3,049 products and 7.8 million units from January 2011 to May 2016.

**Forecasts.** The backtest is the mean of four 28-day periods that were not used for tuning. The final test is a
reserved 28-day period that was used once, after all choices were made. Lower is better.

| Model | Backtest RMSSE | Final test RMSSE | Final test WAPE |
| --- | --- | --- | --- |
| LSTM | 0.679 | 0.742 | 71.9% |
| Weekly LightGBM | 0.687 | 0.750 | 72.7% |
| **Blend** (in use) | 0.681 | 0.751 | 73.0% |
| 28-day moving average | 0.687 | 0.764 | 74.8% |
| Seasonal naive (repeats last week) | 0.903 | 0.982 | 86.8% |

- RMSSE compares errors with the day-to-day change in each product's past sales. WAPE is total error divided by total
  sales. The Blend is the average of weekly LightGBM and the 28-day moving average.
- The Blend's RMSSE in the final test is 24% lower than that of seasonal naive, but only 1.8% lower than that of the
  moving average.
- The 90% prediction intervals contained 88.6% of daily sales and 88.5% to 89.4% of 7, 14 and 28-day totals.

**Inventory.** On real past sales, the proposed order policy met 98.2% of demand, against 96.4% for a simple policy with
similar stock. Most of the gain comes from products that had paused in sales. On simulated demand there was no clear
difference (both 96.6%). Costs, lead times and starting stock are assumptions, so these are not savings of a real business.

Details: [forecasting](docs/forecasting.md), [inventory](docs/inventory.md), and [customers, baskets, prices and promotions](docs/analysis.md).

### Why the Blend and not the LSTM

The LSTM has the lower RMSSE in both evaluations. The Blend is in use for these reasons:

- **The selection rule picks it.** The [rule in the code](demandiq/evaluation/backtest_report.py) treats models within 1%
  of the lowest backtest RMSSE as equal and takes the fastest one with an average bias of at most 5%. The LSTM leads by
  0.3%, and takes 136 seconds per period to train and forecast, against 50 for the Blend.
- **The lead is not conclusive.** The gap of 0.002 is small beside the variation between periods (standard deviation
  0.017 to 0.019). The LSTM was better in three of the four periods, but was trained with one random seed only.
- **The final test was not used to choose.** The Blend was fixed before that test. Switching because of its result would
  turn the only untouched period into a selection period.

Two facts limit this argument. The same rule had earlier preferred the moving average to the Blend, and was set aside
because the Blend had lower errors. Also, the prediction intervals and stock figures were only ever built for the Blend,
which is a reason that switching takes work, not evidence that the Blend is better. The LSTM may well be the better
model; new data and several seeds would be needed to decide.

## Screenshots

| Product Forecasts | Model Comparison |
| --- | --- |
| ![Sales of one product and its forecast with 50% and 90% ranges](docs/images/forecasts.png) | ![RMSSE of each model in the backtest and the final test](docs/images/models.png) |

**Recommendations**

![Order recommendations with quantities, costs and the reason for each order](docs/images/recommendations.png)

## Architecture

```mermaid
flowchart LR
    A[Source files] --> B[Validation and conversion]
    B --> C[Features and models]
    C --> D[Backtests and intervals]
    D --> E[Inventory and simulation]
    B --> F[Customers, baskets, prices, promotions]
    E --> G[(PostgreSQL)]
    F --> G
    G --> H[FastAPI]
    H --> I[Streamlit dashboard]
```

Training runs offline. The API serves saved results and runs small simulations, and the dashboard reads only from the API.

| Path | Content |
| --- | --- |
| `demandiq/ingestion/`, `demandiq/validation/` | Dataset adapters, checks and quality reports |
| `demandiq/features/`, `demandiq/forecasting/`, `demandiq/evaluation/` | Features, models, backtests and prediction intervals |
| `demandiq/inventory/`, `demandiq/analytics/` | Stock rules and simulation; customer, basket, price and promotion analyses |
| `demandiq/database/`, `demandiq/api/`, `demandiq/dashboard/` | Storage, HTTP endpoints and pages |
| `demandiq/pipeline.py`, `demandiq/monitoring.py`, `demandiq/tracking.py` | Prefect flow, checks and MLflow records |

The hosted version uses Neon, Render and Streamlit Community Cloud; see [hosting](docs/hosting.md).

## Datasets

| Dataset | Used for |
| --- | --- |
| [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) | Forecasts, inventory, price sensitivity |
| [Favorita store sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) | Promotions and unit sales |
| [Rossmann store sales](https://www.kaggle.com/competitions/rossmann-store-sales) | Promotions and revenue |
| [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | Customer segments, retention and returns |
| Instacart Market Basket Analysis (Kaggle) | Products bought together and reorders |

The files are not part of this repository; check the terms of each source. See [datasets](docs/datasets.md) for the
expected files, and for the format of a CSV file of your own.

## Local setup

Requires Python 3.12. Commands are for Windows PowerShell.

```powershell
git clone https://github.com/aniviyasivarajan05/DemandIQ.git
cd DemandIQ
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m demandiq
```

The last command checks the configuration. To see the dashboard without any data, use the hosted API:

```powershell
$env:DEMANDIQ_API_URL = "https://demandiq-api-taic.onrender.com"
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

To produce the results yourself, add the [dataset files](docs/datasets.md) and follow [operations](docs/operations.md),
which covers settings, the pipeline, the database, the API, monitoring, Docker and security.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -n 5 --dist loadfile
.\.venv\Scripts\python.exe -m ruff check .
```

Tests of the database, the API and the dashboard need an empty PostgreSQL database in `DEMANDIQ_TEST_DATABASE_URL`, whose
name contains "test", and are skipped without it. They delete the contents of that database.

GitHub Actions runs the tests and linting for each push to `main` and each pull request. It also searches for secrets and
known vulnerabilities, builds both images and tests the running containers.

## Limitations

- **Historical data:** M5 ends in May 2016. Nothing here is a live forecast.
- **One store and few periods:** the results come from store CA_1, four backtest periods in five months and one final
  test. Small differences between models are not conclusive.
- **Known inputs:** the models assume that prices and events of the forecast period are known in advance.
- **Sales are not demand:** M5 does not record empty shelves, so forecasts and safety stock may be too low.
- **Slow sellers:** intervals are too narrow for products that rarely sell. In the final test, the 90% interval contained
  83% of their totals.
- **Assumed inventory inputs:** M5 has no stock, lead times or costs. The stock shown is made up.
- **Associations only:** the price and promotion results do not show causes.
- **Open API:** it has no user accounts, so its database must not hold private data.

## Roadmap

- Compare the LSTM with the Blend on more M5 stores and with several random seeds
- Smaller orders when the budget is short, where the proposed policy is no better than the simple one
