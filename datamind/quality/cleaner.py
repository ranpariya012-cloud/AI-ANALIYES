"""Data cleaning, validation rules, and change-preview engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd


@dataclass
class CleaningPreview:
    """Summary of changes before applying a cleaning operation."""

    operation: str
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    missing_before: int
    missing_after: int
    details: str
    cleaned_df: pd.DataFrame


def drop_duplicates(df: pd.DataFrame, subset: list[str] | None = None, keep: Literal["first", "last"] = "first") -> CleaningPreview:
    """Remove duplicate rows."""
    out = df.drop_duplicates(subset=subset or None, keep=keep).reset_index(drop=True)
    removed = len(df) - len(out)
    return CleaningPreview(
        operation="drop_duplicates",
        rows_before=len(df),
        rows_after=len(out),
        cols_before=len(df.columns),
        cols_after=len(out.columns),
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(out.isna().sum().sum()),
        details=f"Removed {removed} duplicate rows (keep='{keep}').",
        cleaned_df=out,
    )


def impute_missing(
    df: pd.DataFrame,
    columns: list[str],
    strategy: Literal["mean", "median", "mode", "constant", "ffill", "bfill", "drop_rows"],
    fill_value: Any = None,
) -> CleaningPreview:
    """Impute or drop missing values for specified columns."""
    out = df.copy()
    target_cols = [c for c in columns if c in out.columns]
    if not target_cols:
        raise ValueError("No valid columns selected for missing-value handling.")

    if strategy == "drop_rows":
        out = out.dropna(subset=target_cols).reset_index(drop=True)
        detail = f"Dropped rows with missing values in {target_cols}."
    else:
        for col in target_cols:
            if strategy == "mean":
                if not pd.api.types.is_numeric_dtype(out[col]):
                    raise ValueError(f"Mean imputation requires numeric column; '{col}' is {out[col].dtype}.")
                out[col] = out[col].fillna(out[col].mean())
            elif strategy == "median":
                if not pd.api.types.is_numeric_dtype(out[col]):
                    raise ValueError(f"Median imputation requires numeric column; '{col}' is {out[col].dtype}.")
                out[col] = out[col].fillna(out[col].median())
            elif strategy == "mode":
                mode_vals = out[col].mode(dropna=True)
                if not mode_vals.empty:
                    out[col] = out[col].fillna(mode_vals.iloc[0])
            elif strategy == "constant":
                out[col] = out[col].fillna(fill_value)
            elif strategy == "ffill":
                out[col] = out[col].ffill()
            elif strategy == "bfill":
                out[col] = out[col].bfill()
        detail = f"Imputed {target_cols} using strategy='{strategy}'."

    return CleaningPreview(
        operation="impute_missing",
        rows_before=len(df),
        rows_after=len(out),
        cols_before=len(df.columns),
        cols_after=len(out.columns),
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(out.isna().sum().sum()),
        details=detail,
        cleaned_df=out,
    )


def cast_column_type(
    df: pd.DataFrame,
    column: str,
    target_type: Literal["int", "float", "string", "datetime", "boolean", "category"],
) -> CleaningPreview:
    """Safely cast a column to a target dtype."""
    out = df.copy()
    if column not in out.columns:
        raise ValueError(f"Column '{column}' not found.")

    if target_type == "float":
        out[column] = pd.to_numeric(out[column], errors="coerce").astype("float64")
    elif target_type == "int":
        out[column] = pd.to_numeric(out[column], errors="coerce").round().astype("Int64")
    elif target_type == "string":
        out[column] = out[column].astype("string")
    elif target_type == "datetime":
        out[column] = pd.to_datetime(out[column], errors="coerce", format="mixed")
    elif target_type == "boolean":
        mapping = {"true": True, "1": True, "yes": True, "y": True, "false": False, "0": False, "no": False, "n": False}
        if pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].astype("boolean")
        else:
            out[column] = out[column].astype(str).str.strip().str.lower().map(mapping).astype("boolean")
    elif target_type == "category":
        out[column] = out[column].astype("category")

    return CleaningPreview(
        operation="cast_column_type",
        rows_before=len(df),
        rows_after=len(out),
        cols_before=len(df.columns),
        cols_after=len(out.columns),
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(out.isna().sum().sum()),
        details=f"Cast '{column}' to {target_type}.",
        cleaned_df=out,
    )


def handle_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    action: Literal["cap", "remove"] = "cap",
    factor: float = 1.5,
) -> CleaningPreview:
    """Cap (winsorize) or remove IQR outliers on a numeric column."""
    if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' must be numeric.")
    out = df.copy()
    q1 = out[column].quantile(0.25)
    q3 = out[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    mask_outlier = (out[column] < lower) | (out[column] > upper)
    n_out = int(mask_outlier.sum())

    if action == "cap":
        out[column] = out[column].clip(lower=lower, upper=upper)
        detail = f"Capped {n_out} outliers in '{column}' to [{lower:.3f}, {upper:.3f}]."
    else:
        out = out.loc[~mask_outlier].reset_index(drop=True)
        detail = f"Removed {n_out} outlier rows in '{column}' outside [{lower:.3f}, {upper:.3f}]."

    return CleaningPreview(
        operation="handle_outliers_iqr",
        rows_before=len(df),
        rows_after=len(out),
        cols_before=len(df.columns),
        cols_after=len(out.columns),
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(out.isna().sum().sum()),
        details=detail,
        cleaned_df=out,
    )


def standardize_text_categories(
    df: pd.DataFrame,
    columns: list[str],
    case: Literal["none", "lower", "upper", "title"] = "title",
    strip_ws: bool = True,
) -> CleaningPreview:
    """Normalize whitespace and casing in categorical/text columns."""
    out = df.copy()
    for col in columns:
        if col in out.columns:
            s = out[col].astype("string")
            if strip_ws:
                s = s.str.strip().str.replace(r"\s+", " ", regex=True)
            if case == "lower":
                s = s.str.lower()
            elif case == "upper":
                s = s.str.upper()
            elif case == "title":
                s = s.str.title()
            out[col] = s

    return CleaningPreview(
        operation="standardize_text_categories",
        rows_before=len(df),
        rows_after=len(out),
        cols_before=len(df.columns),
        cols_after=len(out.columns),
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(out.isna().sum().sum()),
        details=f"Standardized {columns} (strip={strip_ws}, case='{case}').",
        cleaned_df=out,
    )


def drop_columns(df: pd.DataFrame, columns: list[str]) -> CleaningPreview:
    """Drop selected columns."""
    to_drop = [c for c in columns if c in df.columns]
    out = df.drop(columns=to_drop)
    return CleaningPreview(
        operation="drop_columns",
        rows_before=len(df),
        rows_after=len(out),
        cols_before=len(df.columns),
        cols_after=len(out.columns),
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(out.isna().sum().sum()),
        details=f"Dropped columns: {to_drop}.",
        cleaned_df=out,
    )


def evaluate_validation_rules(
    df: pd.DataFrame,
    rules: list[dict[str, Any]],
) -> pd.DataFrame:
    """Evaluate data validation rules and return a summary report DataFrame.

    Supported rule types:
      - not_null: {"column": col, "rule": "not_null"}
      - range: {"column": col, "rule": "range", "min": a, "max": b}
      - unique: {"column": col, "rule": "unique"}
      - allowed_values: {"column": col, "rule": "allowed_values", "values": [...]}
    """
    results = []
    for r in rules:
        col = r.get("column", "")
        rule_type = r.get("rule", "")
        if col not in df.columns:
            results.append({"Column": col, "Rule": rule_type, "Status": "ERROR", "Violations": len(df), "Detail": "Column missing"})
            continue
        s = df[col]
        if rule_type == "not_null":
            viol = int(s.isna().sum())
        elif rule_type == "unique":
            viol = int(s.dropna().duplicated().sum())
        elif rule_type == "range":
            lo = r.get("min", -np.inf)
            hi = r.get("max", np.inf)
            num = pd.to_numeric(s, errors="coerce")
            viol = int(((num < lo) | (num > hi)).sum())
        elif rule_type == "allowed_values":
            allowed = set(r.get("values", []))
            viol = int((~s.dropna().isin(allowed)).sum())
        else:
            viol = 0
        results.append(
            {
                "Column": col,
                "Rule": rule_type,
                "Status": "PASS" if viol == 0 else "FAIL",
                "Violations": viol,
                "Detail": f"{viol} violating rows" if viol else "All rows valid",
            }
        )
    return pd.DataFrame(results)
