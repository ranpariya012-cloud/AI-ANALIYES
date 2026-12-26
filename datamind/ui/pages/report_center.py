"""Report Studio & Multi-Format Export Center (HTML, PDF, Excel, CSV)."""

from __future__ import annotations

import streamlit as st

from datamind.insights.generator import generate_local_insights
from datamind.profiling.profiler import profile_dataset
from datamind.reporting.exporter import (
    export_csv_bytes,
    export_excel_bytes,
    export_html_report,
    export_pdf_report,
)
from datamind.ui.state import get_theme_mode, get_workspace
from datamind.visualization.charts import auto_generate_dashboard_spec, build_chart


def render() -> None:
    st.title("Report Studio & Export Center")
    st.caption("Export executive reports, statistical results, quality profiles, and sanitized datasets.")

    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        st.warning("Load a dataset in Upload & Workspace first.")
        return

    df = entry.working_df
    prof = profile_dataset(df)
    insight_report = generate_local_insights(df, prof)
    stat_history = st.session_state.get("stat_history", [])
    ml_history = st.session_state.get("ml_history", [])

    st.subheader("Report Contents Preview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Data Quality Score", f"{prof.quality_score}/100")
    c2.metric("Statistical Tests Included", len(stat_history))
    c3.metric("ML Models Included", len(ml_history))

    with st.expander("Executive Summary & Methodology", expanded=True):
        st.write(insight_report.executive_summary)
        st.caption(insight_report.methodology_note)

    dash_spec = auto_generate_dashboard_spec(df, prof)
    figs = [
        build_chart(df, ch["chart_type"], x=ch.get("x"), y=ch.get("y"), color=ch.get("color"), title=ch.get("title", ""), agg=ch.get("agg", "sum"), theme_mode="light")
        for ch in dash_spec["charts"][:3]
    ]

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        html_bytes = export_html_report(entry.name, prof, insight_report, stat_history, ml_history, figures=figs)
        st.download_button("Export HTML Report", data=html_bytes, file_name=f"{entry.name}_report.html", mime="text/html", use_container_width=True, type="primary")
    with d2:
        pdf_bytes = export_pdf_report(entry.name, prof, insight_report, stat_history, ml_history)
        st.download_button("Export PDF Report", data=pdf_bytes, file_name=f"{entry.name}_report.pdf", mime="application/pdf", use_container_width=True, type="primary")
    with d3:
        xlsx_bytes = export_excel_bytes(df, prof, stat_history, insight_report)
        st.download_button("Export Excel Workbook", data=xlsx_bytes, file_name=f"{entry.name}_workbook.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    with d4:
        csv_bytes = export_csv_bytes(df)
        st.download_button("Export Cleaned CSV", data=csv_bytes, file_name=f"{entry.name}_cleaned.csv", mime="text/csv", use_container_width=True)
