"""Tests for file ingestion and security guardrails."""

import io
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from datamind.core.security import (
    SecurityValidationError,
    sanitize_dataframe_for_export,
    validate_read_only_sql,
    validate_safe_expression,
    validate_uploaded_file,
)
from datamind.ingestion.loader import load_file_bytes


def test_validate_uploaded_file_rejects_bad_inputs():
    with pytest.raises(SecurityValidationError):
        validate_uploaded_file("../secret.csv", 100)
    with pytest.raises(SecurityValidationError):
        validate_uploaded_file("malware.exe", 100)
    with pytest.raises(SecurityValidationError):
        validate_uploaded_file("empty.csv", 0)
    assert validate_uploaded_file("sales 2026.csv", 1024) == "sales_2026.csv"


def test_read_only_sql_blocks_destructive_queries():
    assert validate_read_only_sql("SELECT * FROM t LIMIT 10;") == "SELECT * FROM t LIMIT 10"
    assert validate_read_only_sql("WITH cte AS (SELECT 1) SELECT * FROM cte").startswith("WITH")

    for bad in [
        "DROP TABLE users",
        "DELETE FROM users WHERE id = 1",
        "UPDATE users SET role='admin'",
        "INSERT INTO users VALUES (1)",
        "PRAGMA table_info(users)",
        "SELECT 1; DROP TABLE users",
        "COPY users TO '/tmp/out.csv'",
    ]:
        with pytest.raises(SecurityValidationError):
            validate_read_only_sql(bad)


def test_safe_expression_blocks_code_injection():
    validate_safe_expression("(revenue - cost) / revenue", ["revenue", "cost"])
    for bad in [
        "__import__('os').system('ls')",
        "eval('1+1')",
        "open('/etc/passwd')",
        "unknown_col + 1",
    ]:
        with pytest.raises(SecurityValidationError):
            validate_safe_expression(bad, ["revenue", "cost"])


def test_formula_injection_sanitization():
    df = pd.DataFrame({"note": ["=CMD()", "+1+1", "@SUM(A1)", "normal"]})
    out = sanitize_dataframe_for_export(df)
    assert out["note"].iloc[0].startswith("'=")
    assert out["note"].iloc[1].startswith("'+")
    assert out["note"].iloc[2].startswith("'@")
    assert out["note"].iloc[3] == "normal"


def test_ingestion_csv_excel_json_parquet_sqlite():
    base = pd.DataFrame({"id": [1, 2, 3], "val": [10.5, 20.0, 30.5], "grp": ["A", "B", "A"]})

    # CSV
    df_csv, _ = load_file_bytes("test.csv", base.to_csv(index=False).encode("utf-8"))
    assert len(df_csv) == 3

    # JSON
    df_json, _ = load_file_bytes("test.json", base.to_json(orient="records").encode("utf-8"))
    assert len(df_json) == 3

    # Parquet
    pq_buf = io.BytesIO()
    base.to_parquet(pq_buf, index=False)
    df_pq, _ = load_file_bytes("test.parquet", pq_buf.getvalue())
    assert len(df_pq) == 3

    # Excel
    xl_buf = io.BytesIO()
    base.to_excel(xl_buf, index=False)
    df_xl, _ = load_file_bytes("test.xlsx", xl_buf.getvalue())
    assert len(df_xl) == 3

    # SQLite
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "sample.sqlite"
        conn = sqlite3.connect(db_path)
        base.to_sql("items", conn, index=False)
        conn.close()
        df_sq, meta = load_file_bytes("sample.sqlite", db_path.read_bytes(), sqlite_table="items")
        assert len(df_sq) == 3
        assert meta["table"] == "items"
