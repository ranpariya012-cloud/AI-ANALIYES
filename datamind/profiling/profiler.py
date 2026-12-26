"""Automated dataset profiling, semantic type detection, and quality scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ColumnProfile:
    """Detailed statistical and structural profile of a single column."""

    name: str
    dtype: str
    semantic_type: str
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_pct: float
    sample_values: list[Any] = field(default_factory=list)
    mean: float | None = None
    std: float | None = None
    min_val: Any = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max_val: Any = None
    skewness: float | None = None
    zero_count: int | None = None
    negative_count: int | None = None
    outlier_count_iqr: int | None = None
    top_values: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class DatasetProfile:
    """Overall profile and quality summary of a dataset."""

    row_count: int
    col_count: int
    memory_mb: float
    duplicate_rows: int
    duplicate_pct: float
    total_missing_cells: int
    total_missing_pct: float
    quality_score: float
    columns: list[ColumnProfile] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_summary_dataframe(self) -> pd.DataFrame:
        """Return a tabular summary of all column profiles."""
        rows = []
        for c in self.columns:
            rows.append(
                {
                    "Column": c.name,
                    "Dtype": c.dtype,
                    "Semantic Type": c.semantic_type,
                    "Missing": c.missing_count,
                    "Missing %": round(c.missing_pct, 2),
                    "Unique": c.unique_count,
                    "Mean": round(c.mean, 4) if c.mean is not None else None,
                    "Std": round(c.std, 4) if c.std is not None else None,
                    "Min": c.min_val,
                    "Median": round(c.median, 4) if c.median is not None else None,
                    "Max": c.max_val,
                    "Outliers (IQR)": c.outlier_count_iqr,
                    "Warnings": "; ".join(c.warnings),
                }
            )
        return pd.DataFrame(rows)


def infer_semantic_type(series: pd.Series, col_name: str) -> str:
    """Infer semantic role of a column (numeric, categorical, datetime, boolean, identifier, text)."""
    n = len(series)
    non_null = series.dropna()
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        if n > 0 and non_null.nunique() == n and any(
            k in col_name.lower() for k in ("id", "key", "code", "uuid")
        ):
            return "identifier"
        if non_null.nunique() <= 2 and set(non_null.unique()).issubset({0, 1}):
            return "boolean"
        if pd.api.types.is_integer_dtype(series) and non_null.nunique() <= 20:
            return "numeric_discrete"
        return "numeric_continuous"

    # Object / string / category
    if len(non_null) == 0:
        return "categorical"

    # Check if parseable as datetime (sample up to 200 values)
    sample = non_null.astype(str).head(200)
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.85:
            return "datetime"
    except Exception:
        pass

    nunique = non_null.nunique()
    avg_len = sample.str.len().mean()
    if n > 0 and nunique / max(len(non_null), 1) > 0.95 and avg_len < 40 and any(
        k in col_name.lower() for k in ("id", "uuid", "code", "email", "key")
    ):
        return "identifier"
    if avg_len > 60 and nunique > 20:
        return "text"
    return "categorical"


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Compute a comprehensive profile and quality score for a DataFrame."""
    row_count, col_count = df.shape
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))
    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = (duplicate_rows / row_count * 100.0) if row_count else 0.0

    total_cells = max(row_count * col_count, 1)
    total_missing = int(df.isna().sum().sum())
    total_missing_pct = total_missing / total_cells * 100.0

    col_profiles: list[ColumnProfile] = []
    global_warnings: list[str] = []

    if duplicate_rows > 0:
        global_warnings.append(f"{duplicate_rows} exact duplicate rows ({duplicate_pct:.1f}%).")

    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        missing_count = int(s.isna().sum())
        missing_pct = (missing_count / row_count * 100.0) if row_count else 0.0
        unique_count = int(non_null.nunique())
        unique_pct = (unique_count / len(non_null) * 100.0) if len(non_null) else 0.0
        sem_type = infer_semantic_type(s, str(col))
        warnings: list[str] = []

        if missing_pct > 20:
            warnings.append(f"High missingness ({missing_pct:.1f}%)")
        if unique_count <= 1 and row_count > 1:
            warnings.append("Constant / zero-variance column")

        cp = ColumnProfile(
            name=str(col),
            dtype=str(s.dtype),
            semantic_type=sem_type,
            non_null_count=int(len(non_null)),
            missing_count=missing_count,
            missing_pct=missing_pct,
            unique_count=unique_count,
            unique_pct=unique_pct,
            sample_values=[_safe_scalar(v) for v in non_null.head(5).tolist()],
            warnings=warnings,
        )

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and len(non_null) > 0:
            vals = non_null.astype(float)
            cp.mean = float(vals.mean())
            cp.std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            cp.min_val = float(vals.min())
            cp.q25 = float(vals.quantile(0.25))
            cp.median = float(vals.median())
            cp.q75 = float(vals.quantile(0.75))
            cp.max_val = float(vals.max())
            cp.skewness = float(vals.skew()) if len(vals) > 2 else 0.0
            cp.zero_count = int((vals == 0).sum())
            cp.negative_count = int((vals < 0).sum())
            iqr = cp.q75 - cp.q25
            if iqr > 0:
                lower = cp.q25 - 1.5 * iqr
                upper = cp.q75 + 1.5 * iqr
                outliers = int(((vals < lower) | (vals > upper)).sum())
                cp.outlier_count_iqr = outliers
                if outliers > 0 and (outliers / len(vals)) > 0.05:
                    warnings.append(f"{outliers} IQR outliers ({outliers / len(vals) * 100:.1f}%)")
            else:
                cp.outlier_count_iqr = 0
        elif len(non_null) > 0:
            vc = non_null.astype(str).value_counts().head(10)
            cp.top_values = {str(k): int(v) for k, v in vc.items()}
            if sem_type == "datetime":
                parsed = pd.to_datetime(non_null, errors="coerce")
                if parsed.notna().any():
                    cp.min_val = str(parsed.min())
                    cp.max_val = str(parsed.max())
            elif sem_type == "categorical":
                # Check whitespace/case inconsistencies
                raw_unique = non_null.astype(str).nunique()
                norm_unique = non_null.astype(str).str.strip().str.lower().nunique()
                if norm_unique < raw_unique:
                    warnings.append(
                        f"Case/whitespace category inconsistency ({raw_unique} -> {norm_unique} normalized)"
                    )

        col_profiles.append(cp)

    # Quality score (100 minus weighted penalties for missingness, duplicates, warnings)
    constant_cols = sum(1 for c in col_profiles if "Constant / zero-variance column" in c.warnings)
    penalty = min(40.0, total_missing_pct * 0.8) + min(25.0, duplicate_pct * 0.7) + min(20.0, constant_cols * 4.0)
    quality_score = round(max(0.0, 100.0 - penalty), 1)

    return DatasetProfile(
        row_count=row_count,
        col_count=col_count,
        memory_mb=round(memory_mb, 3),
        duplicate_rows=duplicate_rows,
        duplicate_pct=round(duplicate_pct, 2),
        total_missing_cells=total_missing,
        total_missing_pct=round(total_missing_pct, 2),
        quality_score=quality_score,
        columns=col_profiles,
        warnings=global_warnings,
    )


def _safe_scalar(val: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-safe Python primitives."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (pd.Timestamp,)):
        return val.isoformat()
    return str(val) if not isinstance(val, (int, float, bool, str)) else val
