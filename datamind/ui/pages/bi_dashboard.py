"""Interactive BI Dashboard Studio with Auto-Generation, Slicers, Custom Builder, and Export."""

from __future__ import annotations

import streamlit as st

from datamind.profiling.profiler import profile_dataset
from datamind.ui.state import get_theme_mode, get_workspace
from datamind.ui.theme import render_kpi_card
from datamind.visualization.charts import (
    auto_generate_dashboard_spec,
    build_chart,
    export_dashboard_html,
    export_figure_png,
)


def render() -> None:
    st.title("BI Dashboard Studio")
    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        st.warning("Load a dataset in Upload & Workspace first.")
        return

    df = entry.working_df
    prof = profile_dataset(df)
    theme = get_theme_mode()

    if st.session_state.get("custom_dashboard") is None:
        st.session_state["custom_dashboard"] = auto_generate_dashboard_spec(df, prof, title=f"{entry.name} — Executive BI")

    spec = st.session_state["custom_dashboard"]

    # Interactive Slicers
    with st.expander("Interactive Slicers & Filters", expanded=False):
        cat_cols = [c.name for c in prof.columns if c.semantic_type in ("categorical", "boolean") and 2 <= c.unique_count <= 30]
        filtered_df = df.copy()
        if cat_cols:
            slicer_col = st.selectbox("Filter by Category", ["None"] + cat_cols)
            if slicer_col != "None":
                opts = sorted(filtered_df[slicer_col].dropna().astype(str).unique().tolist())
                chosen = st.multiselect(f"Values for {slicer_col}", opts, default=opts)
                if chosen:
                    filtered_df = filtered_df[filtered_df[slicer_col].astype(str).isin(chosen)]
        st.caption(f"Showing {len(filtered_df):,} of {len(df):,} rows after filters.")

    # Top Actions
    a1, a2, a3 = st.columns([1, 1, 1])
    with a1:
        if st.button("Auto-Regenerate Dashboard", use_container_width=True):
            st.session_state["custom_dashboard"] = auto_generate_dashboard_spec(df, prof, title=f"{entry.name} — Executive BI")
            st.rerun()
    with a2:
        if st.button("Save Dashboard Version", use_container_width=True):
            ws.dashboards.append(spec)
            ws.log_event("dashboard_saved", entry.name, {"title": spec["title"]})
            st.success(f"Saved dashboard version ({len(ws.dashboards)} total).")
    with a3:
        if ws.dashboards:
            idx = st.selectbox("Load Saved Version", range(len(ws.dashboards)), format_func=lambda i: f"v{i+1}: {ws.dashboards[i]['title']}")
            if st.button("Load Version"):
                st.session_state["custom_dashboard"] = ws.dashboards[idx]
                st.rerun()

    # KPI Row
    kpis = spec.get("kpis", [])
    if kpis:
        k_cols = st.columns(len(kpis))
        for i, k in enumerate(kpis):
            with k_cols[i]:
                render_kpi_card(k["label"], k["value"], k.get("sub", ""))

    # Render Charts in 2-column Grid
    figs = []
    charts = spec.get("charts", [])
    for i in range(0, len(charts), 2):
        row_cols = st.columns(2)
        for j in range(2):
            if i + j < len(charts):
                ch = charts[i + j]
                fig = build_chart(
                    filtered_df,
                    ch["chart_type"],
                    x=ch.get("x"),
                    y=ch.get("y"),
                    color=ch.get("color"),
                    title=ch.get("title", ""),
                    agg=ch.get("agg", "sum"),
                    theme_mode=theme,
                )
                figs.append(fig)
                with row_cols[j]:
                    st.plotly_chart(fig, use_container_width=True)

    # Custom Chart Builder
    with st.expander("Add Custom Chart to Dashboard"):
        all_cols = df.columns.tolist()
        c1, c2, c3, c4 = st.columns(4)
        ct = c1.selectbox("Chart Type", ["Bar", "Line", "Area", "Scatter", "Histogram", "Box", "Violin", "Pie"])
        cx = c2.selectbox("X Axis", all_cols)
        cy = c3.selectbox("Y Axis (optional)", ["None"] + all_cols)
        cc = c4.selectbox("Color (optional)", ["None"] + all_cols)
        ctitle = st.text_input("Chart Title", value=f"{ct}: {cx}")
        if st.button("Add Chart", type="primary"):
            spec["charts"].append(
                {
                    "chart_type": ct,
                    "x": cx,
                    "y": None if cy == "None" else cy,
                    "color": None if cc == "None" else cc,
                    "title": ctitle,
                    "agg": "sum",
                }
            )
            st.rerun()

    # Export Controls
    st.markdown("---")
    ex1, ex2 = st.columns(2)
    with ex1:
        html_bytes = export_dashboard_html(spec["title"], kpis, figs)
        st.download_button(
            "Download Interactive Dashboard (HTML)",
            data=html_bytes,
            file_name=f"{entry.name}_dashboard.html",
            mime="text/html",
            use_container_width=True,
        )
    with ex2:
        if figs:
            try:
                png_bytes = export_figure_png(figs[0])
                st.download_button(
                    "Download Lead Chart (PNG)",
                    data=png_bytes,
                    file_name=f"{entry.name}_lead_chart.png",
                    mime="image/png",
                    use_container_width=True,
                )
            except Exception:
                st.caption("PNG export requires Kaleido/Chrome runtime; HTML export is always available.")
