from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from app.config import get_settings

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
#
# disable_existing_loggers=False is not optional here: fileConfig's default
# is True, which disables every logger not named in alembic.ini's [loggers]
# section. Running a migration in-process (a test, or an app that migrates
# on startup) would therefore silently switch off application logging for
# the rest of the process. Caught by the logging tests failing only when the
# full suite ran in one process.
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# The connection string comes from app settings, not alembic.ini, so
# migrations and the application can never drift onto different databases —
# and `alembic upgrade head` picks up .env exactly like the app does.
#
# The URL is passed straight to create_engine rather than through
# `config.set_main_option`: alembic.ini is a configparser file, so a '%' in a
# password would be swallowed as interpolation syntax.
settings = get_settings()

# No ORM models exist yet. Migrations are written by hand with explicit
# `op.*` calls; target_metadata stays None until mapped classes exist in
# infrastructure/db/models.py, at which point autogenerate diffs against it.
target_metadata = None


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    context.configure(
        url=settings.database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    # NullPool: a migration run is a single short-lived connection. Pooling
    # would only keep a connection open after the process is done with it.
    connectable = create_engine(
        settings.database_url,
        poolclass=pool.NullPool,
        connect_args={"connect_timeout": settings.db_connect_timeout_seconds},
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
