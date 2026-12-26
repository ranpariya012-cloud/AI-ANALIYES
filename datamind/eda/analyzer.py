"""Exploratory Data Analysis: descriptive stats, correlations, group-by, cross-tab, time trends, and outliers."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute extended descriptive statistics for all numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        return pd.DataFrame()

    rows = []
    for col in num_df.columns:
        s = num_df[col].dropna().astype(float)
        if s.empty:
            continue
        mean = float(s.mean())
        std = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        q25 = float(s.quantile(0.25))
        q50 = float(s.median())
        q75 = float(s.quantile(0.75))
        rows.append(
            {
                "Column": str(col),
                "Count": int(len(s)),
                "Mean": round(mean, 4),
                "Std": round(std, 4),
                "CV %": round((std / abs(mean) * 100.0), 2) if mean != 0 else np.nan,
                "Min": round(float(s.min()), 4),
                "Q25": round(q25, 4),
                "Median": round(q50, 4),
                "Q75": round(q75, 4),
                "Max": round(float(s.max()), 4),
                "IQR": round(q75 - q25, 4),
                "Skewness": round(float(s.skew()), 4) if len(s) > 2 else np.nan,
                "Kurtosis": round(float(s.kurtosis()), 4) if len(s) > 3 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def correlation_matrix(
    df: pd.DataFrame,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
) -> pd.DataFrame:
    """Compute correlation matrix for numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return pd.DataFrame()
    return num_df.corr(method=method)


def covariance_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute covariance matrix for numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return pd.DataFrame()
    return num_df.cov()


def frequency_table(df: pd.DataFrame, column: str, top_n: int = 25) -> pd.DataFrame:
    """Return frequency counts and percentages for a column."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")
    vc = df[column].fillna("<Missing>").astype(str).value_counts().head(top_n)
    total = max(len(df), 1)
    out = pd.DataFrame(
        {
            "Value": vc.index,
            "Count": vc.values,
            "Percentage %": np.round(vc.values / total * 100.0, 2),
            "Cumulative %": np.round(np.cumsum(vc.values) / total * 100.0, 2),
        }
    )
    return out


def groupby_analysis(
    df: pd.DataFrame,
    group_cols: list[str],
    agg_col: str,
    agg_funcs: list[str] | None = None,
) -> pd.DataFrame:
    """Run group-by aggregation and return a flat DataFrame."""
    funcs = agg_funcs or ["count", "mean", "median", "sum", "std"]
    grouped = df.groupby(group_cols, dropna=False)[agg_col].agg(funcs).reset_index()
    return grouped


def cross_tabulation(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    normalize: Literal[False, "all", "index", "columns"] = False,
) -> pd.DataFrame:
    """Compute cross-tabulation between two categorical columns."""
    ct = pd.crosstab(df[row_col], df[col_col], normalize=normalize, margins=True)
    return ct


def time_trend_analysis(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    freq: str = "ME",
    agg: Literal["sum", "mean", "count", "median"] = "sum",
) -> pd.DataFrame:
    """Aggregate a numeric metric over time periods with period-over-period change."""
    tmp = df[[date_col, value_col]].copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=[date_col]).sort_values(date_col)
    if tmp.empty:
        return pd.DataFrame()
    resampled = tmp.set_index(date_col)[value_col].resample(freq).agg(agg).reset_index()
    resampled.columns = ["Period", value_col]
    resampled["Pct_Change_%"] = resampled[value_col].pct_change() * 100.0
    return resampled


def detect_outliers_multimethod(df: pd.DataFrame, column: str, z_thresh: float = 3.0) -> dict:
    """Detect outliers using IQR, Z-score, and Modified Z-score (MAD)."""
    if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' must be numeric.")
    s = df[column].dropna().astype(float)
    if len(s) < 4:
        return {"count_iqr": 0, "count_zscore": 0, "count_mad": 0, "bounds_iqr": (None, None)}

    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_count = int(((s < lo) | (s > hi)).sum())

    std = float(s.std(ddof=1))
    z_count = int(((s - s.mean()).abs() / std > z_thresh).sum()) if std > 0 else 0

    med = float(s.median())
    mad = float((s - med).abs().median())
    if mad > 0:
        mod_z = 0.6745 * (s - med).abs() / mad
        mad_count = int((mod_z > 3.5).sum())
    else:
        mad_count = 0

    return {
        "column": column,
        "n": int(len(s)),
        "count_iqr": iqr_count,
        "bounds_iqr": (round(lo, 4), round(hi, 4)),
        "count_zscore": z_count,
        "count_mad": mad_count,
    }
