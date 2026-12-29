"""Reads everything the dashboard shows from the REST API."""

import json
import logging
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx2
import streamlit as st

from demandiq.config import load_settings
from demandiq.errors import DemandIQError

logger = logging.getLogger(__name__)

CACHE_SECONDS = 600
PAGE_SIZE = 200  # The largest page that the API gives.
FIRST_SECONDS = 5  # A sleeping service holds requests, so the first try is short. A slow answer gets a second try.
ANSWER_SECONDS = 20
START_SECONDS = 120  # A hosted API that slept needs about a minute.
PAUSE_SECONDS = 2
STARTING = "Starting the service, this can take about a minute"
KINDS = ("real", "forecast", "assumed", "simulated")


class ApiError(DemandIQError):
    """The API answered with something the dashboard cannot use."""


class ApiUnavailable(ApiError):
    """The API, or its database, cannot be reached."""


class ApiStarting(ApiUnavailable):
    """Nothing came from the API itself, which may still be starting."""


class ApiNotFound(ApiError):
    """The API does not know the item."""


class ApiRejected(ApiError):
    """The API refused the input. The message says why."""


@dataclass(frozen=True)
class Reply:
    data: dict | list
    types: dict[str, str]
    notes: tuple[str, ...] = ()
    total: int = 0
    pages: int = 0

    def kind(self, *fields: str) -> str:
        """The kind of a value made from these fields, by the rule of the API: the last kind wins."""
        return max((self.types[field] for field in fields), key=KINDS.index)


@st.cache_resource(show_spinner=False)
def connect(address: str) -> httpx2.Client:
    return httpx2.Client(base_url=address, timeout=FIRST_SECONDS)


def _request(address: str, method: str, path: str, **options) -> dict:
    """Send one request and turn every failure into an ApiError that a reader can act on."""
    start = time.perf_counter()
    try:
        response = connect(address).request(method, f"/api/v1{path}", **options)
    except httpx2.TimeoutException as exc:
        logger.warning("%s %s took too long", method, path)
        raise ApiStarting("The API took too long to answer") from exc
    except httpx2.HTTPError as exc:
        logger.warning("%s %s failed: %s", method, path, type(exc).__name__)
        raise ApiStarting("The API cannot be reached") from exc
    logger.info("%s %s %s %.0f ms", method, path, response.status_code, (time.perf_counter() - start) * 1e3)
    try:
        body = response.json()
        if response.status_code == 200:
            return body
        error = body["error"]
        message = error["message"]
        problems = [f"{item['field']}: {item['message']}" for item in error["problems"]]
    except (ValueError, KeyError, TypeError) as exc:
        # Gateways answer for a service that is starting, some with a waiting page that looks like a success.
        page = response.status_code == 200 and response.headers.get("content-type", "").startswith("text/html")
        if response.status_code > 500 or page:
            raise ApiStarting("The API is not working at the moment") from exc
        if response.status_code == 500:
            raise ApiUnavailable("The API is not working at the moment") from exc
        raise ApiError("The API gave an answer that the dashboard does not understand") from exc
    message = ". ".join([message, *problems])
    kinds = {404: ApiNotFound, 422: ApiRejected, 429: ApiRejected, 503: ApiUnavailable}
    raise kinds.get(response.status_code, ApiError)(message)


def _reply(body: dict) -> Reply:
    try:
        page = body.get("page") or {}
        return Reply(body["data"], body["value_types"], tuple(body["notes"]), page.get("total", 0),
                     page.get("pages", 0))
    except (AttributeError, KeyError, TypeError) as exc:
        raise ApiError("The API gave an answer that the dashboard does not understand") from exc


def _is_awake(address: str) -> bool:
    try:
        response = connect(address).request("GET", "/api/v1/live")
        return response.status_code == 200 and response.json()["status"] == "ok"
    except (httpx2.HTTPError, ValueError, KeyError, TypeError):
        return False


def _wait_for_start(address: str) -> bool:
    """Ask until the API answers or the time is over, and say so on the page."""
    start = time.monotonic()
    with st.spinner(STARTING, show_time=True):
        signal = st.empty()
        while not _is_awake(address):
            if time.monotonic() - start + PAUSE_SECONDS >= START_SECONDS:
                logger.warning("The API did not start within %s seconds", START_SECONDS)
                return False
            time.sleep(PAUSE_SECONDS)
            signal.empty()  # Streamlit can end this run only at a command, for example when the reader changes the page.
    logger.info("The API answered after %.0f s", time.monotonic() - start)
    return True


# Failures are not cached, so the next run asks the API again.
@st.cache_data(ttl=CACHE_SECONDS, max_entries=500, show_spinner="Loading data")
def _get(address: str, path: str, params: tuple, _options: dict) -> Reply:
    return _reply(_request(address, "GET", path, params=params, **_options))


@st.cache_data(ttl=CACHE_SECONDS, max_entries=50, show_spinner="Running the simulation")
def _simulate(address: str, body: str) -> Reply:
    if not _is_awake(address):
        raise ApiStarting("The API cannot be reached")
    try:
        return _reply(_request(address, "POST", "/simulation/run", json=json.loads(body), timeout=ANSWER_SECONDS))
    except ApiStarting as exc:  # The request was sent, so it must not be repeated.
        raise ApiUnavailable(str(exc)) from exc


def get(path: str, **params) -> Reply:
    """Return the answer of an endpoint. Parameters that are None are left out."""
    given = tuple(sorted((name, str(value).lower() if isinstance(value, bool) else value)
                         for name, value in params.items() if value is not None))
    address = load_settings().api_url
    try:
        return _get(address, path, given, {})
    except ApiStarting:
        if not _wait_for_start(address):
            raise
    return _get(address, path, given, {"timeout": ANSWER_SECONDS})


def get_all(path: str, **params) -> Reply:
    """Return every row of an endpoint that has pages."""
    first = get(path, page=1, page_size=PAGE_SIZE, **params)
    rows = list(first.data)
    for number in range(2, first.pages + 1):
        rows += get(path, page=number, page_size=PAGE_SIZE, **params).data
    if len(rows) != first.total:
        st.cache_data.clear()
        raise ApiUnavailable("The data changed while it was being read")
    return Reply(rows, first.types, first.notes, first.total, 1)


def product_path(product_id: str, *more: str) -> str:
    return "/".join(("/products", quote(product_id, safe=""), *more))


def forecast_path(product_id: str) -> str:
    return f"/forecasts/{quote(product_id, safe='')}"


def simulate(inputs: dict) -> Reply:
    """Run the simulator of the API. The same inputs always give the same result.

    The API is known to be awake before the request is sent, and the request is sent only once.
    """
    address, body = load_settings().api_url, json.dumps(inputs, sort_keys=True)
    try:
        return _simulate(address, body)
    except ApiStarting:
        if not _wait_for_start(address):
            raise
    return _simulate(address, body)
