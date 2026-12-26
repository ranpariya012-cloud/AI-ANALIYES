"""Tests for leakage-safe ML, clustering, PCA, forecasting, and anomaly detection."""

import numpy as np
import pandas as pd

from datamind.ml.models import (
    run_anomaly_detection,
    run_clustering,
    run_pca,
    run_time_series_forecast,
    train_classification_model,
    train_regression_model,
)
from sample_data.generate_samples import generate_customer_churn, generate_retail_sales


def test_ml_pipelines_end_to_end():
    churn = generate_customer_churn(n=200)
    clf = train_classification_model(
        churn,
        target_col="churned",
        feature_cols=["plan_tier", "tenure_months", "monthly_spend", "support_tickets", "weekly_active_hrs"],
        algorithm="logistic",
    )
    assert clf.metrics["test_accuracy"] > 0.5
    assert clf.metrics["test_roc_auc"] is not None

    sales = generate_retail_sales(n=200)
    reg = train_regression_model(
        sales,
        target_col="revenue",
        feature_cols=["category", "units_sold", "unit_price", "discount_rate"],
        algorithm="random_forest",
    )
    assert reg.metrics["test_r2"] > 0.7

    clu = run_clustering(sales, ["units_sold", "unit_price", "revenue"], method="kmeans", n_clusters=3)
    assert clu.metrics["n_clusters_found"] == 3

    pca = run_pca(sales, ["units_sold", "unit_price", "revenue", "profit"], n_components=2)
    assert pca.metrics["cumulative_variance"] > 0.5

    anom = run_anomaly_detection(sales, ["revenue", "profit"], contamination=0.05)
    assert anom.metrics["anomalies_detected"] >= 1

    # Forecasting
    dates = pd.date_range("2024-01-01", periods=24, freq="ME")
    ts_df = pd.DataFrame({"dt": dates, "sales": np.linspace(100, 220, 24)})
    fc = run_time_series_forecast(ts_df, "dt", "sales", freq="ME", horizon=4)
    assert len(fc.predictions_df) == 28
