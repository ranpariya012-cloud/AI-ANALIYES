"""DATAMIND AI — Main Streamlit Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from datamind.ui.pages import (
    ai_insights,
    bi_dashboard,
    data_quality,
    eda_studio,
    ml_studio,
    report_center,
    sql_and_transform,
    stats_lab,
    upload_workspace,
)
from datamind.ui.state import get_theme_mode, get_workspace, init_session_state
from datamind.ui.theme import inject_theme_css

st.set_page_config(
    page_title="DATAMIND AI — Analytics & BI Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
theme_mode = get_theme_mode()
inject_theme_css(theme_mode)

PAGES = {
    "1. Upload & Workspace": upload_workspace,
    "2. Data Quality & Profiling": data_quality,
    "3. Exploratory Data Analysis": eda_studio,
    "4. Statistical Testing Lab": stats_lab,
    "5. ML & Forecasting Studio": ml_studio,
    "6. AI Insights & Q&A": ai_insights,
    "7. BI Dashboard Studio": bi_dashboard,
    "8. SQL Lab & Transform": sql_and_transform,
    "9. Report & Export Center": report_center,
}

with st.sidebar:
    st.markdown("## DATAMIND AI")
    st.caption("Local-First Analytics, Statistics & BI")

    ws = get_workspace()
    if ws.datasets:
        ds_names = list(ws.datasets.keys())
        curr_idx = ds_names.index(ws.active_dataset_name) if ws.active_dataset_name in ds_names else 0
        selected_ds = st.selectbox("Active Dataset", ds_names, index=curr_idx)
        ws.active_dataset_name = selected_ds
    else:
        st.info("No dataset loaded")

    st.markdown("---")
    nav_choice = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
    st.markdown("---")

    new_theme = st.toggle("Light Theme", value=(theme_mode == "light"))
    desired = "light" if new_theme else "dark"
    if desired != theme_mode:
        st.session_state["theme_mode"] = desired
        st.rerun()

    st.caption("Privacy: 100% Local Processing")

PAGES[nav_choice].render()
