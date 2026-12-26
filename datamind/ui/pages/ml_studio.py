"""Machine Learning, Clustering, PCA, Time-Series Forecasting, and Anomaly Detection Studio."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from datamind.ml.models import (
    run_anomaly_detection,
    run_clustering,
    run_pca,
    run_time_series_forecast,
    train_classification_model,
    train_regression_model,
)
from datamind.ui.state import add_ml_summary, get_theme_mode, get_workspace


def render() -> None:
    st.title("Advanced Analytics & ML Studio")
    st.caption("Leakage-safe Scikit-learn & Statsmodels pipelines with cross-validation and deterministic seeds.")

    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        st.warning("Load a dataset in Upload & Workspace first.")
        return

    df = entry.working_df
    theme = get_theme_mode()
    template = "plotly_dark" if theme == "dark" else "plotly_white"
    all_cols = df.columns.tolist()
    num_cols = df.select_dtypes(include="number").columns.tolist()

    tab_reg, tab_clf, tab_clu, tab_pca, tab_fc, tab_anom = st.tabs(
        ["Regression", "Classification", "Clustering", "PCA", "Forecasting", "Anomaly Detection"]
    )

    with tab_reg:
        if not num_cols:
            st.info("No numeric target columns available.")
        else:
            tgt = st.selectbox("Target (Numeric)", num_cols, key="ml_reg_y")
            feats = st.multiselect("Features", [c for c in all_cols if c != tgt], default=[c for c in all_cols if c != tgt][:6], key="ml_reg_x")
            algo = st.selectbox("Algorithm", ["random_forest", "gradient_boosting", "ridge"], key="ml_reg_alg")
            if st.button("Train Regression Model", type="primary") and feats:
                try:
                    res = train_regression_model(df, tgt, feats, algorithm=algo)
                    add_ml_summary(res.task, res.model_name, res.metrics)
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Test R²", res.metrics["test_r2"])
                    c2.metric("CV R² (Mean)", res.metrics["cv_r2_mean"])
                    c3.metric("Test RMSE", res.metrics["test_rmse"])
                    c4.metric("Test MAE", res.metrics["test_mae"])
                    if not res.feature_importance.empty:
                        fig = px.bar(res.feature_importance.head(12), x="Importance", y="Feature", orientation="h", title="Top Feature Importances", template=template)
                        st.plotly_chart(fig, use_container_width=True)
                    fig_sc = px.scatter(res.predictions_df, x="Actual", y="Predicted", title="Actual vs Predicted (Test Set)", template=template)
                    st.plotly_chart(fig_sc, use_container_width=True)
                    for lim in res.limitations:
                        st.caption(f"Note: {lim}")
                except Exception as exc:
                    st.error(f"Regression failed: {exc}")

    with tab_clf:
        tgt = st.selectbox("Target (Categorical / Binary)", all_cols, key="ml_clf_y")
        feats = st.multiselect("Features", [c for c in all_cols if c != tgt], default=[c for c in all_cols if c != tgt][:6], key="ml_clf_x")
        algo = st.selectbox("Algorithm", ["random_forest", "gradient_boosting", "logistic"], key="ml_clf_alg")
        if st.button("Train Classification Model", type="primary") and feats:
            try:
                res = train_classification_model(df, tgt, feats, algorithm=algo)
                add_ml_summary(res.task, res.model_name, res.metrics)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Test Accuracy", res.metrics["test_accuracy"])
                c2.metric("Test F1 (Weighted)", res.metrics["test_f1_weighted"])
                c3.metric("CV F1 (Mean)", res.metrics["cv_f1_mean"])
                c4.metric("ROC-AUC", str(res.metrics["test_roc_auc"]) if res.metrics["test_roc_auc"] is not None else "Multi-class")
                st.write("**Confusion Matrix (Test Set)**")
                st.dataframe(res.extra["confusion_matrix"], use_container_width=True)
                if not res.feature_importance.empty:
                    fig = px.bar(res.feature_importance.head(12), x="Importance", y="Feature", orientation="h", title="Top Feature Importances", template=template)
                    st.plotly_chart(fig, use_container_width=True)
                for lim in res.limitations:
                    st.caption(f"Note: {lim}")
            except Exception as exc:
                st.error(f"Classification failed: {exc}")

    with tab_clu:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns.")
        else:
            feats = st.multiselect("Numeric Features", num_cols, default=num_cols[:3], key="ml_clu_x")
            method = st.radio("Method", ["kmeans", "dbscan"], horizontal=True)
            k = st.slider("Number of Clusters (K-Means)", 2, 10, 3)
            if st.button("Run Clustering", type="primary") and len(feats) >= 2:
                try:
                    res = run_clustering(df, feats, method=method, n_clusters=k)
                    add_ml_summary(res.task, res.model_name, res.metrics)
                    st.write("**Metrics:**", res.metrics)
                    st.write("**Cluster Profiles (Mean Values):**")
                    st.dataframe(res.extra["cluster_profiles"], use_container_width=True)
                    fig = px.scatter(res.predictions_df, x=feats[0], y=feats[1], color="Cluster", title=f"{res.model_name}: {feats[0]} vs {feats[1]}", template=template)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as exc:
                    st.error(f"Clustering failed: {exc}")

    with tab_pca:
        if len(num_cols) < 2:
            st.info("Need at least 2 numeric columns.")
        else:
            feats = st.multiselect("Numeric Features for PCA", num_cols, default=num_cols[:4], key="ml_pca_x")
            n_comp = st.slider("Components", 2, min(6, max(2, len(num_cols))), 2)
            if st.button("Run PCA", type="primary") and len(feats) >= 2:
                try:
                    res = run_pca(df, feats, n_components=n_comp)
                    add_ml_summary(res.task, res.model_name, res.metrics)
                    st.write("**Explained Variance Ratio:**", res.metrics["explained_variance_ratio"], "| Cumulative:", res.metrics["cumulative_variance"])
                    fig = px.scatter(res.predictions_df, x="PC1", y="PC2", title="PCA 2D Projection", template=template)
                    st.plotly_chart(fig, use_container_width=True)
                    st.write("**Component Loadings**")
                    st.dataframe(res.extra["loadings"], use_container_width=True)
                except Exception as exc:
                    st.error(f"PCA failed: {exc}")

    with tab_fc:
        if not num_cols:
            st.info("Need a numeric target for forecasting.")
        else:
            d_col = st.selectbox("Date Column", all_cols, key="fc_date")
            v_col = st.selectbox("Metric Column", num_cols, key="fc_val")
            freq = st.selectbox("Frequency", ["D", "W", "ME", "QE"], index=2, key="fc_freq")
            horizon = st.slider("Forecast Horizon (periods)", 2, 24, 6)
            if st.button("Generate Forecast", type="primary"):
                try:
                    res = run_time_series_forecast(df, d_col, v_col, freq=freq, horizon=horizon)
                    add_ml_summary(res.task, res.model_name, res.metrics)
                    st.write("**Holdout Validation:**", res.metrics)
                    fig = px.line(res.predictions_df, x="Period", y="Value", color="Type", markers=True, title=f"Forecast: {v_col}", template=template)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as exc:
                    st.error(f"Forecasting failed: {exc}")

    with tab_anom:
        if not num_cols:
            st.info("Need numeric columns for anomaly detection.")
        else:
            feats = st.multiselect("Features", num_cols, default=num_cols[:3], key="anom_x")
            contam = st.slider("Expected Contamination", 0.01, 0.20, 0.05, 0.01)
            if st.button("Detect Anomalies", type="primary") and feats:
                try:
                    res = run_anomaly_detection(df, feats, contamination=contam)
                    add_ml_summary(res.task, res.model_name, res.metrics)
                    st.write("**Summary:**", res.metrics)
                    flagged = res.predictions_df[res.predictions_df["Is_Anomaly"]]
                    st.dataframe(flagged.head(50), use_container_width=True)
                except Exception as exc:
                    st.error(f"Anomaly detection failed: {exc}")
