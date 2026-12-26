"""Data Profiling, Validation Rules, and Reversible Data Quality Studio."""

from __future__ import annotations

import streamlit as st

from datamind.profiling.profiler import profile_dataset
from datamind.quality.cleaner import (
    cast_column_type,
    drop_columns,
    drop_duplicates,
    evaluate_validation_rules,
    handle_outliers_iqr,
    impute_missing,
    standardize_text_categories,
)
from datamind.ui.state import get_workspace
from datamind.ui.theme import render_kpi_card


def render() -> None:
    st.title("Data Quality & Profiling")
    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        st.warning("Load a dataset in Upload & Workspace first.")
        return

    df = entry.working_df
    prof = profile_dataset(df)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Quality Score", f"{prof.quality_score}/100", "Completeness & consistency")
    with k2:
        render_kpi_card("Missing Cells", f"{prof.total_missing_cells:,}", f"{prof.total_missing_pct:.2f}% of all cells")
    with k3:
        render_kpi_card("Duplicate Rows", f"{prof.duplicate_rows:,}", f"{prof.duplicate_pct:.2f}% of rows")
    with k4:
        render_kpi_card("Memory Footprint", f"{prof.memory_mb:.2f} MB", f"{prof.row_count:,} x {prof.col_count}")

    u1, u2 = st.columns([1, 1])
    with u1:
        if st.button("Undo Last Cleaning Step", disabled=len(entry.history) == 0, use_container_width=True):
            reverted = entry.undo()
            ws.log_event("undo_cleaning", entry.name, {"reverted": reverted})
            st.success(f"Reverted: {reverted}")
            st.rerun()
    with u2:
        if st.button("Reset to Immutable Original", use_container_width=True):
            entry.reset_to_original()
            ws.log_event("reset_to_original", entry.name)
            st.success("Restored original uploaded dataset.")
            st.rerun()

    tab_prof, tab_clean, tab_rules, tab_audit = st.tabs(
        ["Column Profile", "Reversible Cleaning", "Validation Rules", "Audit Trail"]
    )

    with tab_prof:
        st.dataframe(prof.to_summary_dataframe(), use_container_width=True)
        if prof.warnings:
            for w in prof.warnings:
                st.warning(w)

    with tab_clean:
        action = st.selectbox(
            "Select Cleaning Operation",
            [
                "Remove Duplicate Rows",
                "Handle Missing Values",
                "Cast Column Type / Parse Dates",
                "Handle Outliers (IQR)",
                "Standardize Text Categories",
                "Drop Columns",
            ],
        )

        preview = None
        if action == "Remove Duplicate Rows":
            keep = st.radio("Keep", ["first", "last"], horizontal=True)
            subset = st.multiselect("Subset Columns (leave empty for full row)", df.columns.tolist())
            if st.button("Preview Deduplication"):
                preview = drop_duplicates(df, subset=subset or None, keep=keep)

        elif action == "Handle Missing Values":
            cols = st.multiselect("Target Columns", df.columns.tolist())
            strat = st.selectbox("Strategy", ["median", "mean", "mode", "constant", "ffill", "bfill", "drop_rows"])
            const_val = st.text_input("Constant Value (if strategy='constant')", value="Unknown")
            if st.button("Preview Imputation") and cols:
                try:
                    preview = impute_missing(df, cols, strat, fill_value=const_val)
                except Exception as exc:
                    st.error(str(exc))

        elif action == "Cast Column Type / Parse Dates":
            col = st.selectbox("Column", df.columns.tolist())
            tgt = st.selectbox("Target Type", ["datetime", "float", "int", "string", "boolean", "category"])
            if st.button("Preview Type Cast"):
                preview = cast_column_type(df, col, tgt)

        elif action == "Handle Outliers (IQR)":
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if not num_cols:
                st.info("No numeric columns available.")
            else:
                col = st.selectbox("Numeric Column", num_cols)
                act = st.radio("Action", ["cap", "remove"], horizontal=True)
                factor = st.slider("IQR Multiplier", 1.0, 3.0, 1.5, 0.25)
                if st.button("Preview Outlier Handling"):
                    preview = handle_outliers_iqr(df, col, action=act, factor=factor)

        elif action == "Standardize Text Categories":
            cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
            cols = st.multiselect("Text/Category Columns", cat_cols)
            case = st.selectbox("Casing", ["title", "lower", "upper", "none"])
            if st.button("Preview Standardization") and cols:
                preview = standardize_text_categories(df, cols, case=case)

        elif action == "Drop Columns":
            cols = st.multiselect("Columns to Drop", df.columns.tolist())
            if st.button("Preview Drop") and cols:
                preview = drop_columns(df, cols)

        if preview is not None:
            st.session_state["pending_clean_preview"] = preview

        pending = st.session_state.get("pending_clean_preview")
        if pending is not None:
            st.info(
                f"**Preview ({pending.operation}):** {pending.details} | "
                f"Rows: {pending.rows_before} -> {pending.rows_after} | "
                f"Missing: {pending.missing_before} -> {pending.missing_after}"
            )
            st.dataframe(pending.cleaned_df.head(20), use_container_width=True)
            if st.button("Apply Cleaning Change", type="primary"):
                entry.push_version(pending.details, pending.cleaned_df)
                entry.cleaning_steps.append({"op": pending.operation, "details": pending.details})
                ws.log_event("cleaning_applied", entry.name, {"op": pending.operation, "details": pending.details})
                st.session_state.pop("pending_clean_preview", None)
                st.success("Cleaning step applied! Original data remains preserved.")
                st.rerun()

    with tab_rules:
        r_col = st.selectbox("Column to Validate", df.columns.tolist(), key="rule_col")
        r_type = st.selectbox("Rule", ["not_null", "unique", "range"])
        rule = {"column": r_col, "rule": r_type}
        if r_type == "range":
            rc1, rc2 = st.columns(2)
            rule["min"] = rc1.number_input("Min Allowed", value=0.0)
            rule["max"] = rc2.number_input("Max Allowed", value=1000000.0)
        if st.button("Run Validation Check"):
            res_df = evaluate_validation_rules(df, [rule])
            st.dataframe(res_df, use_container_width=True)

    with tab_audit:
        if ws.audit_log:
            st.dataframe([ev.model_dump() for ev in reversed(ws.audit_log)], use_container_width=True)
        else:
            st.info("No audit events recorded yet.")
