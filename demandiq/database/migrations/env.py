"""Alembic environment. The address comes from the configuration and is never written to a file."""

from alembic import context

from demandiq.config import load_settings
from demandiq.database.engine import database_url, make_engine
from demandiq.database.models import Base


def run(connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


given = context.config.attributes.get("connection")
if context.is_offline_mode():
    raise SystemExit("Offline migrations are not supported")
if given is not None:
    run(given)
else:
    with make_engine(database_url(load_settings())).begin() as opened:
        run(opened)
