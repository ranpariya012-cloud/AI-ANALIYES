"""Upload Center, Database Connections, Sample Datasets, and Project Workspace management."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from datamind.config import settings
from datamind.core.project import ProjectWorkspace
from datamind.ingestion.db_connector import build_connection_url, list_database_tables, query_database_readonly
from datamind.ingestion.loader import list_excel_sheets, list_sqlite_tables, load_file_bytes
from datamind.ui.state import get_workspace, set_workspace
from datamind.ui.theme import render_kpi_card
from sample_data.generate_samples import generate_customer_churn, generate_retail_sales


def render() -> None:
    st.title("Upload & Project Workspace")
    st.caption("Ingest files, connect read-only databases, load sample datasets, or manage saved projects.")

    ws = get_workspace()

    col_p1, col_p2, col_p3 = st.columns([2, 1, 1])
    with col_p1:
        ws.name = st.text_input("Project Name", value=ws.name)
    with col_p2:
        if st.button("Save Project to Disk", use_container_width=True):
            saved_path = ws.save_to_disk()
            st.success(f"Saved project to `{saved_path}`")
    with col_p3:
        existing_projects = sorted([p.name for p in settings.workspace_dir.glob("proj_*") if (p / "project.json").exists()]) if settings.workspace_dir.exists() else []
        if existing_projects:
            chosen_proj = st.selectbox("Load Saved Project", options=["-- Select --"] + existing_projects)
            if chosen_proj != "-- Select --" and st.button("Load Selected", use_container_width=True):
                loaded = ProjectWorkspace.load_from_disk(settings.workspace_dir / chosen_proj)
                set_workspace(loaded)
                st.success(f"Loaded project '{loaded.name}'")
                st.rerun()

    tab_upload, tab_db, tab_sample = st.tabs(["File Upload", "Database Connection (Read-Only)", "Sample Datasets"])

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Upload CSV, TSV, Excel (XLSX/XLS), JSON, Parquet, or SQLite",
            type=["csv", "tsv", "xlsx", "xls", "json", "parquet", "db", "sqlite", "sqlite3"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            for uf in uploaded_files:
                raw = uf.getvalue()
                ext = Path(uf.name).suffix.lower()
                sheet = None
                table = None
                with st.expander(f"Configure `{uf.name}` ({len(raw) / 1024:.1f} KB)", expanded=True):
                    if ext in {".xlsx", ".xls"}:
                        try:
                            sheets = list_excel_sheets(raw)
                            sheet = st.selectbox(f"Sheet for {uf.name}", sheets, key=f"sheet_{uf.name}")
                        except Exception as exc:
                            st.error(f"Could not read Excel sheets: {exc}")
                    elif ext in {".db", ".sqlite", ".sqlite3"}:
                        try:
                            tables = list_sqlite_tables(raw)
                            table = st.selectbox(f"Table for {uf.name}", tables, key=f"tbl_{uf.name}")
                        except Exception as exc:
                            st.error(f"Could not inspect SQLite tables: {exc}")

                    ds_name = st.text_input("Dataset Name", value=Path(uf.name).stem, key=f"name_{uf.name}")
                    if st.button(f"Load `{uf.name}` into Workspace", key=f"btn_{uf.name}", type="primary"):
                        try:
                            df, meta = load_file_bytes(uf.name, raw, sheet_name=sheet, sqlite_table=table)
                            ws.add_dataset(ds_name, df, source_type=meta.get("format", "file"), source_detail=uf.name)
                            st.success(f"Loaded `{ds_name}` ({len(df):,} rows x {len(df.columns)} cols).")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Ingestion failed: {exc}")

    with tab_db:
        st.info("All database connections enforce strict read-only SQL validation (`SELECT`/`WITH` only).")
        db_type = st.selectbox("Database Engine", ["sqlite", "postgresql", "mysql"])
        c1, c2 = st.columns(2)
        with c1:
            host = st.text_input("Host", value="localhost", disabled=(db_type == "sqlite"))
            database = st.text_input("Database Name or SQLite File Path")
        with c2:
            port = st.number_input("Port", value=5432 if db_type == "postgresql" else 3306, step=1, disabled=(db_type == "sqlite"))
            username = st.text_input("Username", disabled=(db_type == "sqlite"))
        password = st.text_input("Password", type="password", disabled=(db_type == "sqlite"))
        sql_query = st.text_area("Read-Only SQL Query", value="SELECT * FROM my_table LIMIT 5000")
        db_ds_name = st.text_input("Target Dataset Name", value="db_extract")

        b1, b2 = st.columns(2)
        with b1:
            if st.button("List Tables"):
                try:
                    url = build_connection_url(db_type, host, int(port), database, username, password)
                    tables = list_database_tables(url)
                    st.write("Tables found:", tables)
                except Exception as exc:
                    st.error(f"Connection failed: {exc}")
        with b2:
            if st.button("Execute & Import", type="primary"):
                try:
                    url = build_connection_url(db_type, host, int(port), database, username, password)
                    df = query_database_readonly(url, sql_query)
                    ws.add_dataset(db_ds_name, df, source_type=db_type, source_detail="database_query")
                    st.success(f"Imported {len(df):,} rows into `{db_ds_name}`.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Query failed: {exc}")

    with tab_sample:
        st.write("Load built-in realistic datasets to explore all DATAMIND AI capabilities immediately:")
        sc1, sc2 = st.columns(2)
        with sc1:
            if st.button("Load Retail Sales Demo (605 rows)", use_container_width=True, type="primary"):
                ws.add_dataset("retail_sales", generate_retail_sales(), source_type="sample", source_detail="Built-in Retail Sales")
                st.success("Loaded `retail_sales`.")
                st.rerun()
        with sc2:
            if st.button("Load Customer Churn Demo (500 rows)", use_container_width=True, type="primary"):
                ws.add_dataset("customer_churn", generate_customer_churn(), source_type="sample", source_detail="Built-in Customer Churn")
                st.success("Loaded `customer_churn`.")
                st.rerun()

    st.markdown("---")
    entry = ws.get_active_dataset()
    if entry is not None:
        st.subheader(f"Active Dataset Preview: `{entry.name}`")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Rows", f"{len(entry.working_df):,}", f"Original: {len(entry.original_df):,}")
        with k2:
            render_kpi_card("Columns", f"{len(entry.working_df.columns)}", f"Source: {entry.source_type}")
        with k3:
            render_kpi_card("Missing Cells", f"{int(entry.working_df.isna().sum().sum()):,}", "Current working copy")
        with k4:
            render_kpi_card("Undo Steps", f"{len(entry.history)}", "Reversible snapshots")

        st.dataframe(entry.working_df.head(100), use_container_width=True)
    else:
        st.info("No dataset loaded yet. Upload a file or load a sample dataset above.")
