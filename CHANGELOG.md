# Release notes

## 1.0.0

The first release, with a [live dashboard](https://demandiq-retail.streamlit.app) and a
[live API](https://demandiq-api-taic.onrender.com/docs).

### Included

- **Data:** adapters with validation and quality reports for M5, Favorita, Rossmann, Online Retail II, Instacart and CSV
  files in the common format.
- **Forecasting:** statistical models, Random Forest, XGBoost, LightGBM, weekly LightGBM models, a blend and an LSTM,
  compared in rolling backtests and once on a reserved test period.
- **Uncertainty:** prediction intervals for daily sales and for totals of 7, 14 and 28 days, checked for coverage.
- **Inventory:** ABC-XYZ classes, reorder points, safety stock, order recommendations, policy simulation and scenarios.
- **Analyses:** customer segments, retention, returns, baskets, reorders, price sensitivity and promotions.
- **Services:** a read-only API on PostgreSQL and a dashboard with eleven pages, both hosted.
- **Operations:** a pipeline, monitoring, experiment tracking, containers and automated checks for each push.

### Changed since the last development version

- The toolbar of Streamlit Community Cloud no longer covers the "Historical data, not live" label.
- The README is shorter, with screenshots and the reasons for the model choice. Details moved to `docs/`, with a new
  [hosting guide](docs/hosting.md).
- Four figures of the final evaluation that were rounded wrongly are corrected, each by 0.001. A statement that the blend
  beats the moving average on every measure is corrected as well: it does not on MASE.

### Known limits

The data is historical and covers one store, and stock, lead times and costs are assumptions. See
[Limitations](README.md#limitations).
