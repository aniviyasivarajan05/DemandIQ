# Hosting

| Part | Service | Address |
| --- | --- | --- |
| Dashboard | [Streamlit Community Cloud](https://streamlit.io/cloud) | <https://demandiq-retail.streamlit.app> |
| API | [Render](https://render.com) | `https://demandiq-api-taic.onrender.com` ([health](https://demandiq-api-taic.onrender.com/api/v1/health), [documentation](https://demandiq-api-taic.onrender.com/docs)) |
| Database | [Neon](https://neon.com), PostgreSQL | Not public |

The browser talks to the dashboard, the dashboard to the API, and the API to the database. Only the API knows the address
of the database. Models are trained and results are made on a local computer; nothing is trained on the hosts.

The steps below set up a copy. Passwords and addresses with passwords belong in the settings of each service or in the
local `.env` file, never in the repository.

## 1. Database

1. Create a PostgreSQL project in Neon and copy its connection address, including `sslmode=require`.
2. On the computer with the results, set `DEMANDIQ_DATABASE_URL` to that address and run:

   ```powershell
   .\.venv\Scripts\python.exe -m demandiq load-database
   ```

This creates the tables and loads the results in one transaction, about 100 MB for one store. Repeat it after new
results. [Database and API](operations.md#database-and-api) lists the results it needs.

## 2. API

Create a Python web service in Render from this repository:

| Setting | Value |
| --- | --- |
| Build command | `pip install -r requirements-api.txt` |
| Start command | `python -m uvicorn demandiq.api.app:create_app --factory --host 0.0.0.0 --port $PORT --no-server-header` |
| Health check path | `/api/v1/live` |

| Environment variable | Value |
| --- | --- |
| `PYTHON_VERSION` | A full 3.12 version, such as `3.12.8` |
| `DEMANDIQ_DATABASE_URL` | The address from Neon, as a secret |
| `OPENBLAS_NUM_THREADS` | `1`, which lowers the memory use |
| `MALLOC_ARENA_MAX` | `2`, for the same reason |

`/api/v1/live` does not ask the database, so a database that is not available does not restart the API. Use
`/api/v1/health` to check both. `DEMANDIQ_CORS_ORIGINS` is not needed for the dashboard, whose server calls the API; it is
only for other websites that call the API from a browser.

## 3. Dashboard

Create an app in Streamlit Community Cloud from this repository, with `streamlit_app.py` as the main file and Python 3.12.
It installs `requirements.txt`. Add one line to its secrets:

```toml
DEMANDIQ_API_URL = "https://<name of the API>.onrender.com"
```

## Behavior of the free services

- The API sleeps when it is not used. The dashboard waits up to 120 seconds for it, so the first visit can take about a
  minute.
- The dashboard may sleep after a longer time without visitors and then shows a button to wake it.
- Through the dashboard, all visitors share one limit of 30 simulations a minute.

## Check after a change

```powershell
curl.exe https://demandiq-api-taic.onrender.com/api/v1/health
```

The answer has `"status":"ok"`, `"database":"ok"`, the version, and the time of the last load. Then open the dashboard.
