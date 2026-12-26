"""DuckDB read-only SQL execution engine with schema browser and query guardrails."""

from __future__ import annotations

import time
from typing import Any

import duckdb
import pandas as pd

from datamind.core.security import validate_read_only_sql


def execute_sql_over_datasets(
    datasets: dict[str, pd.DataFrame],
    sql: str,
    row_limit: int = 50_000,
) -> tuple[pd.DataFrame, float]:
    """Execute a validated read-only SQL query against in-memory workspace DataFrames."""
    safe_sql = validate_read_only_sql(sql)
    t0 = time.perf_counter()
    con = duckdb.connect(database=":memory:")
    try:
        for name, df in datasets.items():
            # Register both exact name and sanitized SQL-friendly table name
            con.register(name, df)
        rel = con.sql(safe_sql)
        result_df = rel.limit(row_limit).df()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return result_df, round(elapsed_ms, 2)
    finally:
        con.close()


def get_schema_overview(datasets: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Return table names, row counts, and column schemas for the SQL Lab browser."""
    overview = []
    for name, df in datasets.items():
        overview.append(
            {
                "table_name": name,
                "rows": len(df),
                "columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
            }
        )
    return overview
