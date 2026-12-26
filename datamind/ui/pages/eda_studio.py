"""Exploratory Data Analysis (EDA) Studio."""

from __future__ import annotations

import streamlit as st

from datamind.eda.analyzer import (
    correlation_matrix,
    covariance_matrix,
    cross_tabulation,
    descriptive_statistics,
    detect_outliers_multimethod,
    frequency_table,
    groupby_analysis,
    time_trend_analysis,
)
from datamind.ui.state import get_theme_mode, get_workspace
from datamind.visualization.charts import build_chart


def render() -> None:
    st.title("Exploratory Data Analysis (EDA)")
    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        st.warning("Load a dataset in Upload & Workspace first.")
        return

    df = entry.working_df
    theme = get_theme_mode()
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    t1, t2, t3, t4, t5 = st.tabs(
        ["Descriptive Stats", "Distributions & Outliers", "Correlations", "Group-By & Cross-Tab", "Time Trends"]
    )

    with t1:
        desc = descriptive_statistics(df)
        if desc.empty:
            st.info("No numeric columns found.")
        else:
            st.dataframe(desc, use_container_width=True)

        if cat_cols:
            sel_cat = st.selectbox("Frequency Table Column", cat_cols)
            st.dataframe(frequency_table(df, sel_cat), use_container_width=True)

    with t2:
        if not num_cols:
            st.info("No numeric columns available.")
        else:
            col = st.selectbox("Numeric Variable", num_cols, key="eda_dist_col")
            grp = st.selectbox("Optional Grouping", ["None"] + cat_cols, key="eda_dist_grp")
            color_arg = None if grp == "None" else grp
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(build_chart(df, "Histogram", x=col, color=color_arg, title=f"Histogram: {col}", theme_mode=theme), use_container_width=True)
            with c2:
                st.plotly_chart(build_chart(df, "Box", x=color_arg, y=col, title=f"Box Plot: {col}", theme_mode=theme), use_container_width=True)

            out_info = detect_outliers_multimethod(df, col)
            st.json(out_info)

    with t3:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns for correlation analysis.")
        else:
            method = st.radio("Correlation Method", ["pearson", "spearman", "kendall"], horizontal=True)
            corr = correlation_matrix(df, method=method)
            st.plotly_chart(build_chart(df, "Heatmap", title=f"{method.title()} Correlation Matrix", theme_mode=theme), use_container_width=True)
            with st.expander("View Correlation & Covariance Tables"):
                st.write("**Correlation Matrix**")
                st.dataframe(corr.round(4), use_container_width=True)
                st.write("**Covariance Matrix**")
                st.dataframe(covariance_matrix(df).round(4), use_container_width=True)

    with t4:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Group-By Aggregation")
            if cat_cols and num_cols:
                g_cols = st.multiselect("Group By", cat_cols, default=[cat_cols[0]])
                a_col = st.selectbox("Aggregate Column", num_cols)
                if g_cols:
                    st.dataframe(groupby_analysis(df, g_cols, a_col), use_container_width=True)
        with c2:
            st.subheader("Cross-Tabulation")
            if len(cat_cols) >= 2:
                r_c = st.selectbox("Row Variable", cat_cols, index=0)
                c_c = st.selectbox("Column Variable", cat_cols, index=1)
                norm = st.selectbox("Normalize", [False, "all", "index", "columns"])
                st.dataframe(cross_tabulation(df, r_c, c_c, normalize=norm), use_container_width=True)

    with t5:
        if not num_cols:
            st.info("Need a numeric metric for time-trend analysis.")
        else:
            d_col = st.selectbox("Date/Time Column", df.columns.tolist())
            v_col = st.selectbox("Metric Column", num_cols, key="trend_val")
            freq = st.selectbox("Resample Frequency", ["D", "W", "ME", "QE", "YE"], index=2)
            agg = st.selectbox("Aggregation", ["sum", "mean", "count", "median"])
            if st.button("Compute Time Trend"):
                trend_df = time_trend_analysis(df, d_col, v_col, freq=freq, agg=agg)
                if trend_df.empty:
                    st.warning("Could not parse valid dates from the selected column.")
                else:
                    st.plotly_chart(build_chart(trend_df, "Line", x="Period", y=v_col, title=f"{v_col} ({agg}) Over Time", theme_mode=theme), use_container_width=True)
                    st.dataframe(trend_df, use_container_width=True)
