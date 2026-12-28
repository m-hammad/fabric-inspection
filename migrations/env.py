"""Alembic: run it through `fabric migrate`, which passes an open connection."""

from alembic import context
from sqlalchemy import create_engine

from fabric.config import get_settings


def run() -> None:
    connection = context.config.attributes.get("connection")
    if connection is None:
        connection = create_engine(get_settings().db_url()).connect()
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("Offline mode is not supported: run `fabric migrate`.")
run()
