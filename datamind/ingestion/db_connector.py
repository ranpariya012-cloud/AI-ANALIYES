"""Read-only database connectors for SQLite, PostgreSQL, and MySQL."""

from __future__ import annotations

from typing import Literal
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from datamind.config import settings
from datamind.core.security import validate_read_only_sql
from datamind.logging_config import get_logger

logger = get_logger(__name__)

DbType = Literal["sqlite", "postgresql", "mysql"]


def build_connection_url(
    db_type: DbType,
    host: str = "localhost",
    port: int | None = None,
    database: str = "",
    username: str = "",
    password: str = "",
) -> str:
    """Construct a SQLAlchemy URL without logging credentials."""
    if db_type == "sqlite":
        if not database:
            raise ValueError("SQLite database file path is required.")
        return f"sqlite:///{database}"
    user_enc = quote_plus(username)
    pass_enc = quote_plus(password)
    if db_type == "postgresql":
        p = port or 5432
        return f"postgresql+psycopg2://{user_enc}:{pass_enc}@{host}:{p}/{database}"
    if db_type == "mysql":
        p = port or 3306
        return f"mysql+pymysql://{user_enc}:{pass_enc}@{host}:{p}/{database}"
    raise ValueError(f"Unsupported database type: {db_type}")


def create_readonly_engine(url: str) -> Engine:
    """Create a SQLAlchemy engine with conservative timeouts."""
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args = {"timeout": settings.db_timeout_seconds}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


def list_database_tables(url: str) -> list[str]:
    """Inspect and return table names from a database."""
    engine = create_readonly_engine(url)
    try:
        insp = inspect(engine)
        return sorted(insp.get_table_names())
    finally:
        engine.dispose()


def query_database_readonly(
    url: str,
    sql: str,
    row_limit: int = 100_000,
) -> pd.DataFrame:
    """Execute a validated read-only SQL query and return a DataFrame."""
    safe_sql = validate_read_only_sql(sql)
    engine = create_readonly_engine(url)
    try:
        with engine.connect() as conn:
            result = conn.execute(text(safe_sql))
            rows = result.fetchmany(row_limit)
            cols = list(result.keys())
            return pd.DataFrame(rows, columns=cols)
    finally:
        engine.dispose()
