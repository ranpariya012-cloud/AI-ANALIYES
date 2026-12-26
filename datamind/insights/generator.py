"""Local deterministic insight engine and optional Ollama/OpenAI-compatible Q&A."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats

from datamind.config import settings
from datamind.profiling.profiler import DatasetProfile, profile_dataset


@dataclass
class InsightReport:
    """Grounded, explainable insights derived from computed dataset statistics."""

    executive_summary: str
    key_findings: list[str] = field(default_factory=list)
    key_drivers: list[dict[str, Any]] = field(default_factory=list)
    segment_comparisons: list[str] = field(default_factory=list)
    anomalies_and_risks: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    methodology_note: str = (
        "All insights are computed deterministically from your dataset using descriptive statistics, "
        "correlation tests, and group-difference tests. Statistical association does not imply causation."
    )


def generate_local_insights(
    df: pd.DataFrame,
    profile: DatasetProfile | None = None,
    target_col: str | None = None,
) -> InsightReport:
    """Generate explainable, zero-fabrication insights locally without external APIs."""
    prof = profile or profile_dataset(df)
    findings: list[str] = []
    drivers: list[dict[str, Any]] = []
    segments: list[str] = []
    risks: list[str] = []
    recs: list[str] = []

    exec_summary = (
        f"The dataset contains {prof.row_count:,} rows and {prof.col_count} columns "
        f"({prof.memory_mb:.2f} MB in memory) with an overall Data Quality Score of {prof.quality_score}/100. "
        f"Missing cells account for {prof.total_missing_pct:.2f}% of values, and {prof.duplicate_rows:,} duplicate rows were detected."
    )

    # Quality risks & recommendations
    if prof.duplicate_rows > 0:
        risks.append(f"{prof.duplicate_rows:,} exact duplicate rows ({prof.duplicate_pct:.1f}%) may inflate counts or bias models.")
        recs.append("Review and deduplicate exact duplicate rows in Data Quality before modeling.")
    for c in prof.columns:
        if c.missing_pct > 15:
            risks.append(f"Column '{c.name}' has {c.missing_pct:.1f}% missing values.")
            recs.append(f"Impute or evaluate missingness mechanism for '{c.name}' before statistical testing.")
        if c.outlier_count_iqr and c.non_null_count > 0 and (c.outlier_count_iqr / c.non_null_count) > 0.05:
            risks.append(f"Column '{c.name}' has {c.outlier_count_iqr} IQR outliers ({c.outlier_count_iqr / c.non_null_count * 100:.1f}%).")

    # Top numeric correlations
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        corr = num_df.corr(method="spearman")
        pairs = []
        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if pd.notna(val):
                    pairs.append((cols[i], cols[j], float(val)))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for a, b, r in pairs[:3]:
            if abs(r) >= 0.3:
                direction = "positive" if r > 0 else "negative"
                findings.append(
                    f"Strongest monotonic association: '{a}' and '{b}' show a {direction} Spearman correlation (rho = {r:.3f})."
                )

    # Target drivers if target_col is numeric
    if target_col and target_col in num_df.columns:
        for col in num_df.columns:
            if col == target_col:
                continue
            pair = df[[target_col, col]].dropna()
            if len(pair) >= 5:
                r, p = stats.spearmanr(pair[target_col], pair[col])
                if pd.notna(r):
                    drivers.append({"feature": col, "spearman_r": round(float(r), 4), "p_value": round(float(p), 6)})
        drivers.sort(key=lambda d: abs(d["spearman_r"]), reverse=True)
        if drivers:
            top = drivers[0]
            findings.append(
                f"Top numeric correlate of '{target_col}': '{top['feature']}' (Spearman r = {top['spearman_r']:.3f}, p = {top['p_value']:.4g})."
            )

    # Segment comparisons across categoricals
    cat_cols = [c.name for c in prof.columns if c.semantic_type in ("categorical", "boolean") and 2 <= c.unique_count <= 10]
    metric_col = target_col if (target_col and target_col in num_df.columns) else (num_df.columns[0] if len(num_df.columns) > 0 else None)
    if metric_col and cat_cols:
        for cat in cat_cols[:2]:
            grp = df.groupby(cat, dropna=True)[metric_col].agg(["count", "mean", "median"]).dropna()
            if len(grp) >= 2:
                top_seg = grp["mean"].idxmax()
                bot_seg = grp["mean"].idxmin()
                segments.append(
                    f"Across '{cat}', '{top_seg}' has the highest mean '{metric_col}' ({grp.loc[top_seg, 'mean']:,.2f}) "
                    f"while '{bot_seg}' has the lowest ({grp.loc[bot_seg, 'mean']:,.2f})."
                )

    # Time trend detection
    dt_cols = [c.name for c in prof.columns if c.semantic_type == "datetime"]
    if dt_cols and metric_col:
        dt = dt_cols[0]
        tmp = df[[dt, metric_col]].copy()
        tmp[dt] = pd.to_datetime(tmp[dt], errors="coerce")
        tmp = tmp.dropna().sort_values(dt)
        if len(tmp) >= 6:
            first_half = tmp.iloc[: len(tmp) // 2][metric_col].mean()
            second_half = tmp.iloc[len(tmp) // 2 :][metric_col].mean()
            if first_half != 0:
                pct = (second_half - first_half) / abs(first_half) * 100.0
                direction = "increased" if pct > 0 else "decreased"
                findings.append(
                    f"Over '{dt}', mean '{metric_col}' {direction} by {abs(pct):.1f}% between the first and second half of observations."
                )

    if not recs:
        recs.append("Dataset quality is healthy; proceed to hypothesis testing in Statistics Lab or predictive modeling in ML Studio.")

    return InsightReport(
        executive_summary=exec_summary,
        key_findings=findings or ["No strong linear/monotonic patterns exceeded threshold |rho| >= 0.30."],
        key_drivers=drivers[:8],
        segment_comparisons=segments or ["No low-cardinality categorical segments available for comparison."],
        anomalies_and_risks=risks or ["No major data quality risks detected."],
        recommendations=recs,
    )


def answer_question_over_data(
    question: str,
    df: pd.DataFrame,
    profile: DatasetProfile | None = None,
) -> str:
    """Answer natural-language questions over the dataset using grounded local analytics or optional LLM."""
    q = question.strip()
    if not q:
        return "Please enter a question about your dataset."

    prof = profile or profile_dataset(df)
    q_low = q.lower()

    # Optional external/local LLM path if configured
    if settings.llm_provider != "none":
        llm_resp = _query_optional_llm(q, df, prof)
        if llm_resp:
            return llm_resp

    # Deterministic local grounded Q&A
    matched_cols = [c for c in df.columns if c.lower() in q_low]

    if any(w in q_low for w in ("how many rows", "row count", "shape", "size", "columns")):
        return (
            f"The dataset has **{prof.row_count:,} rows** and **{prof.col_count} columns** "
            f"({', '.join(df.columns[:12])}{'...' if len(df.columns) > 12 else ''})."
        )

    if "missing" in q_low or "null" in q_low:
        miss = df.isna().sum()
        miss = miss[miss > 0].sort_values(ascending=False)
        if miss.empty:
            return "There are **no missing values** in the current dataset."
        lines = [f"- `{col}`: {cnt:,} ({cnt / len(df) * 100:.1f}%)" for col, cnt in miss.head(10).items()]
        return "Columns with missing values:\n" + "\n".join(lines)

    if "duplicate" in q_low:
        return f"There are **{prof.duplicate_rows:,} exact duplicate rows** ({prof.duplicate_pct:.2f}%)."

    if "correlat" in q_low or "relationship" in q_low:
        num_df = df.select_dtypes(include=[np.number])
        if num_df.shape[1] < 2:
            return "Not enough numeric columns to compute correlations."
        corr = num_df.corr(method="spearman")
        if len(matched_cols) >= 2 and all(c in corr.columns for c in matched_cols[:2]):
            a, b = matched_cols[0], matched_cols[1]
            return f"The Spearman correlation between `{a}` and `{b}` is **{corr.loc[a, b]:.4f}** (association only, not causation)."
        pairs = []
        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pairs.append((cols[i], cols[j], float(corr.iloc[i, j])))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        top_lines = [f"- `{a}` vs `{b}`: rho = {r:.3f}" for a, b, r in pairs[:5]]
        return "Top Spearman correlations:\n" + "\n".join(top_lines)

    if matched_cols:
        col = matched_cols[0]
        if pd.api.types.is_numeric_dtype(df[col]):
            s = df[col].dropna()
            return (
                f"Summary for numeric column `{col}` (n={len(s):,}):\n"
                f"- Mean: **{s.mean():,.4f}**, Median: **{s.median():,.4f}**\n"
                f"- Std: **{s.std():,.4f}**, Min: **{s.min():,.4f}**, Max: **{s.max():,.4f}**"
            )
        vc = df[col].fillna("<Missing>").astype(str).value_counts().head(5)
        lines = [f"- `{k}`: {v:,} ({v / len(df) * 100:.1f}%)" for k, v in vc.items()]
        return f"Top categories for `{col}` ({df[col].nunique()} unique):\n" + "\n".join(lines)

    # Fallback: return grounded executive summary
    report = generate_local_insights(df, prof)
    return (
        f"**Dataset Summary:** {report.executive_summary}\n\n"
        "**Key Findings:**\n" + "\n".join(f"- {f}" for f in report.key_findings)
    )


def _query_optional_llm(question: str, df: pd.DataFrame, prof: DatasetProfile) -> str | None:
    """Query optional Ollama or OpenAI-compatible local/remote endpoint with summary stats only."""
    summary_payload = {
        "rows": prof.row_count,
        "columns": [
            {
                "name": c.name,
                "semantic_type": c.semantic_type,
                "missing_pct": round(c.missing_pct, 2),
                "mean": c.mean,
                "median": c.median,
                "top_values": c.top_values,
            }
            for c in prof.columns[:25]
        ],
    }
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    payload = {
        "model": settings.llm_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are DATAMIND AI, a rigorous data analyst. Answer ONLY using the provided dataset summary. "
                    "Never invent numbers or claim causation from correlation."
                ),
            },
            {
                "role": "user",
                "content": f"Dataset Summary JSON:\n{json.dumps(summary_payload)}\n\nQuestion: {question}",
            },
        ],
        "temperature": 0.1,
    }
    try:
        url = settings.llm_base_url.rstrip("/") + "/chat/completions"
        resp = requests.post(url, headers=headers, json=payload, timeout=15)
        if resp.ok:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
    except Exception:
        return None
    return None
