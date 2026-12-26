"""SQL Lab (DuckDB Read-Only) and Data Transformation Pipeline Studio."""

from __future__ import annotations

import streamlit as st

from datamind.sql_lab.executor import execute_sql_over_datasets, get_schema_overview
from datamind.transform.pipeline import (
    add_calculated_column,
    append_datasets,
    join_datasets,
    pivot_dataset,
    unpivot_dataset,
)
from datamind.ui.state import get_workspace


def render() -> None:
    st.title("SQL Lab & Data Transformation")
    ws = get_workspace()
    if not ws.datasets:
        st.warning("Load at least one dataset in Upload & Workspace first.")
        return

    tab_sql, tab_trans = st.tabs(["Read-Only SQL Lab (DuckDB)", "Data Transformation Studio"])

    with tab_sql:
        st.info("DuckDB in-memory SQL Lab. Destructive SQL (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `COPY`, `PRAGMA`) is blocked.")
        datasets_map = {name: entry.working_df for name, entry in ws.datasets.items()}

        col_schema, col_editor = st.columns([1, 2])
        with col_schema:
            st.subheader("Schema Browser")
            for tbl in get_schema_overview(datasets_map):
                with st.expander(f"{tbl['table_name']} ({tbl['rows']:,} rows)", expanded=True):
                    for c in tbl["columns"]:
                        st.caption(f"`{c['name']}` — {c['dtype']}")

        with col_editor:
            first_tbl = next(iter(datasets_map.keys()))
            default_sql = f"SELECT * FROM {first_tbl} LIMIT 100"
            sql_text = st.text_area("SQL Query", value=default_sql, height=160)
            c_run, c_save = st.columns([1, 1])
            with c_run:
                run_clicked = st.button("Run Read-Only Query", type="primary", use_container_width=True)
            with c_save:
                q_name = st.text_input("Query Name", value="My Query", label_visibility="collapsed")
                if st.button("Save Query", use_container_width=True):
                    ws.saved_queries.append({"name": q_name, "sql": sql_text})
                    st.success(f"Saved query '{q_name}'.")

            if ws.saved_queries:
                st.caption("Saved Queries: " + ", ".join(q["name"] for q in ws.saved_queries))

            if run_clicked:
                try:
                    res_df, ms = execute_sql_over_datasets(datasets_map, sql_text)
                    st.success(f"Returned {len(res_df):,} rows in {ms} ms.")
                    st.dataframe(res_df, use_container_width=True)
                    if st.button("Save Query Result as New Dataset"):
                        ws.add_dataset("sql_result", res_df, source_type="sql_lab", source_detail=sql_text[:80])
                        st.rerun()
                except Exception as exc:
                    st.error(f"SQL Error: {exc}")

    with tab_trans:
        entry = ws.get_active_dataset()
        if entry is None:
            return
        df = entry.working_df

        op = st.selectbox("Transformation", ["Calculated Column (Safe Formula)", "Join Two Datasets", "Append Datasets", "Pivot Table", "Unpivot (Melt)"])

        if op == "Calculated Column (Safe Formula)":
            st.caption("Allowed functions: `abs`, `round`, `min`, `max`, `log`, `log10`, `sqrt`, `exp`. Example: `profit / revenue`")
            new_col = st.text_input("New Column Name", value="profit_margin")
            expr = st.text_input("Formula Expression", value="")
            if st.button("Apply Calculated Column", type="primary") and expr:
                try:
                    out = add_calculated_column(df, new_col, expr)
                    entry.push_version(f"Calc col '{new_col}'", out)
                    entry.transform_steps.append({"op": "calculated_column", "col": new_col, "expr": expr})
                    ws.log_event("transform_applied", entry.name, {"op": "calculated_column", "col": new_col})
                    st.success(f"Added column `{new_col}`.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Formula error: {exc}")

        elif op == "Join Two Datasets":
            names = list(ws.datasets.keys())
            if len(names) < 2:
                st.info("Load at least 2 datasets to join.")
            else:
                l_name = st.selectbox("Left Dataset", names, index=0)
                r_name = st.selectbox("Right Dataset", names, index=1)
                l_df, r_df = ws.datasets[l_name].working_df, ws.datasets[r_name].working_df
                l_on = st.selectbox("Left Join Key", l_df.columns.tolist())
                r_on = st.selectbox("Right Join Key", r_df.columns.tolist())
                how = st.selectbox("Join Type", ["inner", "left", "right", "outer"])
                if st.button("Execute Join", type="primary"):
                    joined = join_datasets(l_df, r_df, l_on, r_on, how=how)
                    ws.add_dataset(f"{l_name}_{how}_{r_name}", joined, source_type="transform", source_detail="join")
                    st.success(f"Created joined dataset ({len(joined):,} rows).")
                    st.rerun()

        elif op == "Append Datasets":
            names = list(ws.datasets.keys())
            if len(names) < 2:
                st.info("Load at least 2 datasets to append.")
            else:
                d1 = st.selectbox("Top Dataset", names, index=0)
                d2 = st.selectbox("Bottom Dataset", names, index=1)
                if st.button("Append Datasets", type="primary"):
                    app = append_datasets(ws.datasets[d1].working_df, ws.datasets[d2].working_df)
                    ws.add_dataset(f"{d1}_appended", app, source_type="transform", source_detail="append")
                    st.success(f"Created appended dataset ({len(app):,} rows).")
                    st.rerun()

        elif op == "Pivot Table":
            cols = df.columns.tolist()
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if len(cols) >= 2 and num_cols:
                idx_c = st.selectbox("Index (Rows)", cols)
                col_c = st.selectbox("Columns", [c for c in cols if c != idx_c])
                val_c = st.selectbox("Values", num_cols)
                agg = st.selectbox("Aggregation", ["sum", "mean", "count", "median"])
                if st.button("Create Pivot", type="primary"):
                    pt = pivot_dataset(df, idx_c, col_c, val_c, aggfunc=agg)
                    st.dataframe(pt, use_container_width=True)
                    ws.add_dataset(f"{entry.name}_pivot", pt, source_type="transform", source_detail="pivot")
                    st.success("Saved pivot as new dataset.")

        elif op == "Unpivot (Melt)":
            cols = df.columns.tolist()
            id_v = st.multiselect("ID Columns (keep fixed)", cols)
            val_v = st.multiselect("Value Columns (unpivot)", [c for c in cols if c not in id_v])
            if st.button("Execute Unpivot", type="primary") and val_v:
                melted = unpivot_dataset(df, id_v, val_v)
                ws.add_dataset(f"{entry.name}_unpivoted", melted, source_type="transform", source_detail="unpivot")
                st.success(f"Created unpivoted dataset ({len(melted):,} rows).")
                st.rerun()
