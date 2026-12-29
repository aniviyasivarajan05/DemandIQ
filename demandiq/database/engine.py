"""Connections to PostgreSQL. Nothing here logs or repeats an address, because it holds a password."""

import logging
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

from demandiq.config import Settings
from demandiq.errors import ConfigurationError, DatabaseError

logger = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).parent / "migrations"
CONNECT_SECONDS = 5
LOAD_LOCK = 7_215_001  # Any fixed number. A load holds this lock alone; requests share it.


def database_url(settings: Settings) -> str:
    if not settings.database_url:
        raise ConfigurationError(
            "DEMANDIQ_DATABASE_URL is not set. Add the address of a PostgreSQL database to .env")
    return settings.database_url


def make_engine(url: str) -> Engine:
    return create_engine(
        url, pool_size=5, max_overflow=5, pool_timeout=5, pool_pre_ping=True, pool_recycle=300,
        # Values stay out of error messages. Prepared statements do not work with every hosted pooler.
        hide_parameters=True,
        connect_args={"connect_timeout": CONNECT_SECONDS, "prepare_threshold": None})


def is_test_database(url: str | None) -> bool:
    """Whether the database itself, not the server or the user, is named as a test database."""
    return bool(url) and "test" in (make_url(url).database or "").lower()


def reason(error: Exception) -> str:
    """Name an error without its message, which may contain the server, the user or the query."""
    original = getattr(error, "orig", None) or error
    state = getattr(original, "sqlstate", None)
    name = type(original).__name__
    return f"{name}, SQLSTATE {state}" if state else name


def migrate(engine: Engine, revision: str = "head") -> None:
    """Bring the tables to a revision, in one transaction."""
    # Imported here because the API uses this module and never changes the tables.
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS).replace("%", "%%"))
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            if revision == "base":
                command.downgrade(config, revision)
            else:
                command.upgrade(config, revision)
    except DBAPIError as exc:
        raise DatabaseError(f"The database tables could not be prepared ({reason(exc)})") from None
    logger.info("Database tables are at revision %s", revision)
