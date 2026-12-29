"""The running containers with small synthetic data: loading, reading, outages and restarts.

Not part of the usual tests, because it needs Docker and deletes the contents of the database:

    docker compose -p demandiq-test up --detach --build --wait
    python -m pytest docker/test_compose.py
"""

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from demandiq.database.load import load_database
from tests.test_api import saved  # noqa: F401  (fixture)
from tests.test_backtest import SALES
from tests.test_holdout import finished, prepared  # noqa: F401  (fixtures)
from tests.test_inventory import ready  # noqa: F401  (fixture)

COMPOSE = ("docker", "compose", "-p", "demandiq-test")
API = f"http://127.0.0.1:{os.environ.get('DEMANDIQ_API_PORT', '8000')}/api/v1"
DASHBOARD = f"http://127.0.0.1:{os.environ.get('DEMANDIQ_DASHBOARD_PORT', '8501')}"
# Opens the first page inside the container and prints what it shows.
PAGE = """
import json
from streamlit.testing.v1 import AppTest
from demandiq.dashboard import client
client.START_SECONDS = SECONDS
app = AppTest.from_file("/app/streamlit_app.py", default_timeout=120).run()
print("PAGE" + json.dumps({"errors": [item.value for item in app.error], "exceptions": len(app.exception),
                           "text": " ".join(item.value for item in app.markdown)}))
"""


def compose(*command: str) -> str:
    done = subprocess.run([*COMPOSE, *command], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def call(path: str, body: dict | None = None) -> tuple[int, dict]:
    request = urllib.request.Request(
        API + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def wait_for(path: str, status: int) -> dict:
    deadline = time.monotonic() + 60
    while True:
        try:
            found, body = call(path)
        except OSError:  # Nothing listens yet.
            found, body = 0, {}
        if found == status:
            return body
        assert time.monotonic() < deadline, f"{path} answers {found}, not {status}"
        time.sleep(1)


def page(seconds: int = 5) -> dict:
    """What the first page shows, when it gives the API this long to start."""
    code = PAGE.replace("= SECONDS", f"= {seconds}")
    lines = compose("exec", "-T", "dashboard", "python", "-c", code).splitlines()
    return json.loads(next(line for line in lines if line.startswith("PAGE")).removeprefix("PAGE"))


@pytest.fixture(scope="module")
def loaded(saved):  # noqa: F811
    status, body = call("/health")  # The API runs before there is any data.
    assert status == 503 and body["error"]["message"] == "The database has not been prepared"
    assert call("/live")[0] == 200
    port = os.environ.get("DEMANDIQ_DB_PORT", "5433")
    address = f"postgresql+psycopg://demandiq:{os.environ['DEMANDIQ_DB_PASSWORD']}@127.0.0.1:{port}/demandiq"
    return load_database(replace(saved, database_url=address))


def test_images_are_small_in_content_and_rights():
    for service in ("api", "dashboard"):
        assert compose("exec", "-T", service, "id", "-u") == "10001"
        files = compose("exec", "-T", service, "find", "/app", "-type", "f").splitlines()
        assert any(file.endswith("demandiq/config.py") for file in files)
        assert not [file for file in files if not file.endswith((".py", ".mako", ".txt", ".toml"))]
    packages = compose("exec", "-T", "api", "python", "-m", "pip", "list", "--format", "freeze").lower()
    assert "fastapi==" in packages
    assert not [name for name in ("torch", "scikit-learn", "lightgbm", "xgboost", "statsmodels", "prefect", "mlflow",
                                  "streamlit") if f"{name}==" in packages]


def test_api_answers_from_the_loaded_data(loaded, capsys):
    assert call("/health")[0] == 200
    status, products = call("/products")
    assert status == 200 and products["page"]["total"] == SALES["product_id"].nunique()
    status, simulation = call("/simulation/run", {"product_limit": 50, "runs": 100, "days": 84})
    assert status == 200 and len(simulation["data"]["product_ids"]) == SALES["product_id"].nunique()
    now, peak = (int(compose("exec", "-T", "api", "cat", f"/sys/fs/cgroup/memory.{name}")) / 1e6
                 for name in ("current", "peak"))
    with capsys.disabled():  # A notice of the GitHub Actions run.
        print(f"\n::notice title=API memory with synthetic data::{now:.0f} MB after the largest simulation, "
              f"{peak:.0f} MB at the highest")


def test_dashboard_shows_the_loaded_data(loaded):
    with urllib.request.urlopen(f"{DASHBOARD}/_stcore/health", timeout=30) as response:
        assert response.status == 200
    with urllib.request.urlopen(DASHBOARD, timeout=30) as response:
        assert "<title>" in response.read().decode()
    shown = page()
    assert not shown["errors"] and not shown["exceptions"] and shown["text"]


def test_database_outage_and_recovery(loaded):
    compose("stop", "database")
    try:
        assert wait_for("/health", 503)["error"]["message"] == "The database is not available"
        assert call("/live")[0] == 200
        assert "The database is not available" in page()["errors"][0]
    finally:
        compose("start", "database")
    wait_for("/health", 200)
    assert call("/products")[1]["page"]["total"] == SALES["product_id"].nunique()  # The data is still there.
    assert not page()["errors"]


def test_api_outage_and_restart(loaded):
    compose("stop", "api")
    try:
        assert "The API cannot be reached" in page()["errors"][0]
        with ThreadPoolExecutor() as pool:
            opened = pool.submit(page, 90)  # Opened while the API is away, it loads when the API is back.
            time.sleep(10)
            assert not opened.done()
            compose("start", "api")
            shown = opened.result()
        assert not shown["errors"] and not shown["exceptions"] and shown["text"]
    finally:
        compose("start", "api")
    wait_for("/health", 200)
    assert not page()["errors"]
    compose("restart")
    wait_for("/health", 200)
