"""The API. Start it with `uvicorn demandiq.api.app:create_app --factory`."""

import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from starlette.exceptions import HTTPException

from demandiq import __version__
from demandiq.api import routes
from demandiq.api.database import NotFound, PastErrors, Refused, RequestLimit, TooMany, Unavailable
from demandiq.config import Settings, load_settings
from demandiq.database.engine import database_url, make_engine, reason
from demandiq.logging_config import configure_logging

logger = logging.getLogger(__name__)

NOT_PREPARED = ("42P01", "42703")  # Undefined table or column.
MAX_BODY_BYTES = 20_000
DESCRIPTION = """
Saved results of DemandIQ: forecasts, model tests, inventory, orders, simulations, prices, promotions,
customers and baskets.

**Every value states what it is.** `value_types` in each response gives, for every field of `data`:

| Type | Meaning |
| --- | --- |
| `real` | Recorded in a dataset, or calculated from recorded values only |
| `forecast` | Made by a forecasting model, or measures how well one did |
| `assumed` | A cost, lead time, rule or target that no dataset records, or a result that needs one |
| `simulated` | Made up, or calculated from made-up stock or demand |

A value calculated from several types has the last of them in this table. `notes` lists the limits of the
values. Shares are fractions: 0.25 is 25%.

**Errors** have the form `{"error": {"code", "message", "problems"}}`: 404 for something that does not
exist, 422 for input that is not valid, 429 for too many simulations in a minute, 503 when the database or its data is not available.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    configure_logging(settings.log_level)
    engine = make_engine(database_url(settings))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("DemandIQ API %s started", __version__)
        yield
        engine.dispose()

    app = FastAPI(
        title="DemandIQ API", version=__version__, description=DESCRIPTION, lifespan=lifespan,
        openapi_tags=routes.TAGS)
    app.state.engine = engine
    app.state.past_errors = PastErrors()
    # A simulation takes under a second but much memory, so they run one after the other.
    app.state.simulations = threading.BoundedSemaphore(1)
    app.state.request_limit = RequestLimit(settings.simulations_per_minute)
    app.include_router(routes.router, prefix="/api/v1")
    add_error_handlers(app)
    app.middleware("http")(log_request)
    app.add_middleware(GZipMiddleware, minimum_size=1_000)
    app.add_middleware(
        CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"], allow_credentials=False)
    return app


async def log_request(request: Request, call_next):
    """Log each request without its query, and answer unexpected errors without details."""
    started = time.perf_counter()
    length = request.headers.get("content-length", "")
    if request.headers.get("transfer-encoding"):
        response = error(411, "length_required", "Send the request with a Content-Length")
    elif length.isdecimal() and int(length) > MAX_BODY_BYTES:
        response = error(413, "too_large", f"The request body is limited to {MAX_BODY_BYTES:,} bytes")
    else:
        try:
            response = await call_next(request)
        except Exception as exc:
            # Database errors are named only, because their messages may contain the server and query.
            known = isinstance(exc, SQLAlchemyError)
            logger.error("Unexpected error: %s", reason(exc), exc_info=None if known else exc)
            response = error(500, "internal_error", "The request failed. It has been logged")
    # Line breaks in a path could fake log lines.
    path = request.url.path.encode("unicode_escape").decode("ascii")[:200]
    logger.info("%s %s %d %.0f ms", request.method, path, response.status_code,
                (time.perf_counter() - started) * 1000)
    return response


def error(
    status: int, code: str, message: str, problems: list[dict] | None = None, wait: int | None = None,
) -> JSONResponse:
    wait = 10 if status == 503 else wait
    headers = {"Retry-After": str(wait)} if wait else None
    return JSONResponse(
        {"error": {"code": code, "message": message, "problems": problems or []}}, status, headers)


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(NotFound)
    def not_found(request: Request, exc: NotFound):
        return error(404, "not_found", str(exc))

    @app.exception_handler(Refused)
    def refused(request: Request, exc: Refused):
        return error(422, "invalid_input", str(exc))

    @app.exception_handler(Unavailable)
    def unavailable(request: Request, exc: Unavailable):
        return error(503, "unavailable", str(exc))

    @app.exception_handler(TooMany)
    def too_many(request: Request, exc: TooMany):
        return error(429, "too_many_requests", str(exc), wait=exc.wait)

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, exc: RequestValidationError):
        # Only the place and the rule: the default answer would also repeat the input.
        problems = [
            {"field": ".".join(str(part) for part in item["loc"][1:]) or str(item["loc"][0]),
             "message": item["msg"]} for item in exc.errors()]
        return error(422, "invalid_input", "The input is not valid", problems)

    @app.exception_handler(HTTPException)
    def http(request: Request, exc: HTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        message = {404: "There is nothing at this address"}.get(exc.status_code, str(exc.detail))
        return error(exc.status_code, code, message)

    @app.exception_handler(SQLAlchemyError)
    def database(request: Request, exc: SQLAlchemyError):
        state = getattr(getattr(exc, "orig", None), "sqlstate", None)
        lost = isinstance(exc, DBAPIError) and exc.connection_invalidated
        if state in NOT_PREPARED:
            logger.error("The database tables are missing or outdated (%s)", reason(exc))
            return error(503, "unavailable", "The database has not been prepared")
        if lost or isinstance(exc, (OperationalError, InterfaceError, PoolTimeoutError)):
            logger.error("The database is not available (%s)", reason(exc))
            return error(503, "unavailable", "The database is not available")
        raise exc
