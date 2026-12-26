"""File ingestion for CSV, TSV, Excel (XLSX/XLS), JSON, Parquet, and SQLite."""

from __future__ import annotations

import io
import sqlite3
import tempfile
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import polars as pl

from datamind.config import settings
from datamind.core.security import validate_uploaded_file
from datamind.logging_config import get_logger

logger = get_logger(__name__)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure column names are strings, stripped, and unique."""
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for idx, col in enumerate(df.columns):
        base = str(col).strip() or f"column_{idx}"
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            new_cols.append(base)
    df.columns = new_cols
    return df


def list_excel_sheets(raw_bytes: bytes) -> list[str]:
    """Return sheet names from an Excel file buffer."""
    xl = pd.ExcelFile(io.BytesIO(raw_bytes))
    return [str(s) for s in xl.sheet_names]


def list_sqlite_tables(raw_bytes: bytes) -> list[str]:
    """Return table names from an uploaded SQLite database buffer."""
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "upload.sqlite"
        db_path.write_bytes(raw_bytes)
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
        try:
            cur = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            return [row[0] for row in cur.fetchall()]
        finally:
            conn.close()


def load_file_bytes(
    filename: str,
    raw_bytes: bytes,
    sheet_name: str | None = None,
    sqlite_table: str | None = None,
    delimiter: str | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load validated file bytes into a Pandas DataFrame with metadata.

    Uses Polars for large CSV/Parquet files when beneficial, converting cleanly
    to Pandas for downstream compatibility with Statsmodels/Scikit-learn.
    """
    safe_name = validate_uploaded_file(filename, len(raw_bytes), max_mb=settings.max_upload_mb)
    ext = Path(safe_name).suffix.lower()
    meta: dict[str, str] = {"filename": safe_name, "format": ext.lstrip(".")}

    if ext in {".csv", ".tsv"}:
        sep = delimiter or ("\t" if ext == ".tsv" else ",")
        try:
            pl_df = pl.read_csv(
                io.BytesIO(raw_bytes),
                separator=sep,
                try_parse_dates=True,
                ignore_errors=True,
                infer_schema_length=5000,
            )
            df = pl_df.to_pandas()
            meta["engine"] = "polars"
        except Exception as exc:
            logger.warning("Polars CSV fallback to Pandas for %s: %s", safe_name, exc)
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, low_memory=False)
            meta["engine"] = "pandas"

    elif ext in {".xlsx", ".xls"}:
        target_sheet = sheet_name or 0
        df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=target_sheet)
        meta["engine"] = "openpyxl"
        meta["sheet"] = str(target_sheet)

    elif ext == ".json":
        try:
            df = pd.read_json(io.BytesIO(raw_bytes))
        except ValueError:
            df = pd.read_json(io.BytesIO(raw_bytes), lines=True)
        meta["engine"] = "pandas"

    elif ext == ".parquet":
        pl_df = pl.read_parquet(io.BytesIO(raw_bytes))
        df = pl_df.to_pandas()
        meta["engine"] = "polars"

    elif ext in {".db", ".sqlite", ".sqlite3"}:
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / f"upload{ext}"
            db_path.write_bytes(raw_bytes)
            conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
            try:
                tables = [
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                    ).fetchall()
                ]
                if not tables:
                    raise ValueError("SQLite database contains no user tables.")
                chosen = sqlite_table if sqlite_table in tables else tables[0]
                # Quote identifier safely
                quoted = '"' + chosen.replace('"', '""') + '"'
                df = pd.read_sql_query(f"SELECT * FROM {quoted}", conn)
                meta["engine"] = "sqlite3"
                meta["table"] = chosen
            finally:
                conn.close()
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    if df.empty and len(df.columns) == 0:
        raise ValueError("Loaded dataset has no columns or data.")

    df = _normalize_columns(df)
    logger.info("Ingested %s (%d rows x %d cols) via %s", safe_name, len(df), len(df.columns), meta.get("engine"))
    return df, meta


def load_file_path(path: Path, **kwargs) -> tuple[pd.DataFrame, dict[str, str]]:
    """Convenience wrapper to load a local file path."""
    raw = path.read_bytes()
    return load_file_bytes(path.name, raw, **kwargs)
