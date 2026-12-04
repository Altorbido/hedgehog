"""Alembic environment. Run through ``hedgehog db upgrade`` or ``Database.migrate()``."""

from alembic import context
from sqlalchemy import create_engine

import hedgehog.accounts.models  # noqa: F401  (registers tables on Base.metadata)
from hedgehog.db import Base

config = context.config
target_metadata = Base.metadata


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        _run(connection)
        return
    url = config.get_main_option("sqlalchemy.url")
    with create_engine(url).begin() as conn:
        _run(conn)


def _run(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=connection.dialect.name == "sqlite",  # SQLite can't ALTER much
    )
    with context.begin_transaction():
        context.run_migrations()


run_migrations_online()
