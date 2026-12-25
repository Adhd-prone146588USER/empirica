"""Alembic environment. The database URL always comes from the application."""

from alembic import context

from empirica_server.db import Base, Database

config = context.config


def run() -> None:
    database = Database(config.attributes["database_url"])
    with database.engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata,
                          render_as_batch=connection.dialect.name == "sqlite")
        with context.begin_transaction():
            context.run_migrations()
    database.engine.dispose()


run()
