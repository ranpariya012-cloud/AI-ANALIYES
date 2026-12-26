"""Tests for profiling, data quality, reversible cleaning, and project persistence."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from datamind.core.project import ProjectWorkspace
from datamind.profiling.profiler import profile_dataset
from datamind.quality.cleaner import (
    cast_column_type,
    drop_duplicates,
    evaluate_validation_rules,
    handle_outliers_iqr,
    impute_missing,
    standardize_text_categories,
)


def test_profiling_and_reversible_cleaning():
    df = pd.DataFrame(
        {
            "region": ["North", " north ", "South", "South", "South"],
            "revenue": [100.0, 110.0, np.nan, 120.0, 120.0],
            "date_str": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-04"],
        }
    )
    # Add exact duplicate row
    df = pd.concat([df, df.iloc[[3]]], ignore_index=True)

    ws = ProjectWorkspace("Test Project")
    entry = ws.add_dataset("sales", df)
    prof = profile_dataset(entry.working_df)
    assert prof.duplicate_rows == 2
    assert prof.total_missing_cells == 1

    # Deduplicate & apply
    prev_dup = drop_duplicates(entry.working_df)
    assert prev_dup.rows_after == 4
    entry.push_version(prev_dup.details, prev_dup.cleaned_df)

    # Impute median
    prev_imp = impute_missing(entry.working_df, ["revenue"], "median")
    assert prev_imp.missing_after == 0
    entry.push_version(prev_imp.details, prev_imp.cleaned_df)

    # Standardize categories
    prev_std = standardize_text_categories(entry.working_df, ["region"], case="title")
    assert prev_std.cleaned_df["region"].nunique() == 2

    # Cast date
    prev_dt = cast_column_type(prev_std.cleaned_df, "date_str", "datetime")
    assert pd.api.types.is_datetime64_any_dtype(prev_dt.cleaned_df["date_str"])

    # Undo & Reset preserve original_df
    entry.undo()
    assert entry.working_df["revenue"].isna().sum() == 1
    entry.reset_to_original()
    assert len(entry.working_df) == 6
    assert len(entry.original_df) == 6

    # Validation rules
    rules_df = evaluate_validation_rules(df, [{"column": "revenue", "rule": "not_null"}])
    assert rules_df.iloc[0]["Status"] == "FAIL"
    assert rules_df.iloc[0]["Violations"] == 1

    # Outlier capping
    out_df = pd.DataFrame({"x": [10, 11, 12, 13, 12, 11, 1000]})
    capped = handle_outliers_iqr(out_df, "x", action="cap")
    assert capped.cleaned_df["x"].max() < 1000

    # Save & load project
    with tempfile.TemporaryDirectory() as td:
        saved = ws.save_to_disk(Path(td))
        loaded = ProjectWorkspace.load_from_disk(saved)
        assert loaded.name == "Test Project"
        assert "sales" in loaded.datasets
