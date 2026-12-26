"""Leakage-safe Scikit-learn & Statsmodels ML pipelines with deterministic seeds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from datamind.config import settings


@dataclass
class MLResult:
    """Structured result for supervised and unsupervised ML runs."""

    task: str
    model_name: str
    metrics: dict[str, Any]
    feature_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    extra: dict[str, Any] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)


def _build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create a leakage-safe ColumnTransformer for numeric and categorical features."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop"), num_cols, cat_cols


def _extract_feature_importance(pipe: Pipeline) -> pd.DataFrame:
    """Extract feature names and importances/coefficients from a fitted Pipeline."""
    pre: ColumnTransformer = pipe.named_steps["pre"]
    model = pipe.named_steps["model"]
    try:
        feat_names = pre.get_feature_names_out()
    except Exception:
        feat_names = []

    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        vals = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return pd.DataFrame()

    if len(feat_names) != len(vals):
        feat_names = [f"feature_{i}" for i in range(len(vals))]

    df_imp = pd.DataFrame({"Feature": feat_names, "Importance": vals})
    return df_imp.sort_values("Importance", ascending=False).head(25).reset_index(drop=True)


def train_regression_model(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    algorithm: Literal["ridge", "random_forest", "gradient_boosting"] = "random_forest",
    test_size: float = 0.2,
    cv_folds: int = 5,
    seed: int | None = None,
) -> MLResult:
    """Train a leakage-safe regression pipeline with train/test split and k-fold CV."""
    rs = settings.random_seed if seed is None else seed
    clean_feats = [c for c in feature_cols if c != target_col and c in df.columns]
    if not clean_feats:
        raise ValueError("Select at least one valid feature column.")

    sub = df[clean_feats + [target_col]].dropna(subset=[target_col]).copy()
    if len(sub) < 20:
        raise ValueError("Need at least 20 non-null target rows for regression.")

    X = sub[clean_feats]
    y = pd.to_numeric(sub[target_col], errors="coerce")
    valid_mask = y.notna()
    X, y = X.loc[valid_mask], y.loc[valid_mask]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=rs)
    pre, _, _ = _build_preprocessor(X_train)

    if algorithm == "ridge":
        est = Ridge(random_state=rs)
        label = "Ridge Linear Regression"
    elif algorithm == "gradient_boosting":
        est = GradientBoostingRegressor(random_state=rs)
        label = "Gradient Boosting Regressor"
    else:
        est = RandomForestRegressor(n_estimators=150, random_state=rs, n_jobs=-1)
        label = "Random Forest Regressor"

    pipe = Pipeline([("pre", pre), ("model", est)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    k = min(cv_folds, max(2, len(X_train) // 5))
    cv = KFold(n_splits=k, shuffle=True, random_state=rs)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")

    pred_df = pd.DataFrame({"Actual": y_test.values, "Predicted": preds, "Residual": y_test.values - preds})
    return MLResult(
        task="regression",
        model_name=label,
        metrics={
            "test_r2": round(r2, 4),
            "test_rmse": round(rmse, 4),
            "test_mae": round(mae, 4),
            "cv_r2_mean": round(float(cv_scores.mean()), 4),
            "cv_r2_std": round(float(cv_scores.std()), 4),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
        feature_importance=_extract_feature_importance(pipe),
        predictions_df=pred_df,
        limitations=[
            "Predictive importance reflects association in historical data, not causal effect.",
            "All preprocessing (imputation, scaling, encoding) was fit inside training/CV folds to prevent data leakage.",
        ],
    )


def train_classification_model(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    algorithm: Literal["logistic", "random_forest", "gradient_boosting"] = "random_forest",
    test_size: float = 0.2,
    cv_folds: int = 5,
    seed: int | None = None,
) -> MLResult:
    """Train a leakage-safe classification pipeline with stratified split and CV."""
    rs = settings.random_seed if seed is None else seed
    clean_feats = [c for c in feature_cols if c != target_col and c in df.columns]
    if not clean_feats:
        raise ValueError("Select at least one valid feature column.")

    sub = df[clean_feats + [target_col]].dropna(subset=[target_col]).copy()
    if len(sub) < 20:
        raise ValueError("Need at least 20 non-null target rows for classification.")

    X = sub[clean_feats]
    y = sub[target_col].astype(str)
    if y.nunique() < 2:
        raise ValueError("Target column must have at least 2 distinct classes.")

    # Drop classes with < 2 rows so stratify works cleanly
    counts = y.value_counts()
    valid_classes = counts[counts >= 2].index
    mask = y.isin(valid_classes)
    X, y = X.loc[mask], y.loc[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=rs, stratify=y
    )
    pre, _, _ = _build_preprocessor(X_train)

    if algorithm == "logistic":
        est = LogisticRegression(max_iter=1000, random_state=rs)
        label = "Logistic Regression"
    elif algorithm == "gradient_boosting":
        est = GradientBoostingClassifier(random_state=rs)
        label = "Gradient Boosting Classifier"
    else:
        est = RandomForestClassifier(n_estimators=150, random_state=rs, n_jobs=-1)
        label = "Random Forest Classifier"

    pipe = Pipeline([("pre", pre), ("model", est)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="weighted"))
    roc_auc = None
    if y.nunique() == 2 and hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(X_test)[:, 1]
        y_bin = (y_test == pipe.classes_[1]).astype(int)
        roc_auc = round(float(roc_auc_score(y_bin, probs)), 4)

    min_class_count = int(y_train.value_counts().min())
    k = min(cv_folds, max(2, min_class_count))
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=rs)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted")

    labels_sorted = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, preds, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=[f"True:{c}" for c in labels_sorted], columns=[f"Pred:{c}" for c in labels_sorted])

    return MLResult(
        task="classification",
        model_name=label,
        metrics={
            "test_accuracy": round(acc, 4),
            "test_f1_weighted": round(f1, 4),
            "test_roc_auc": roc_auc,
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
        feature_importance=_extract_feature_importance(pipe),
        predictions_df=pd.DataFrame({"Actual": y_test.values, "Predicted": preds}),
        extra={"confusion_matrix": cm_df},
        limitations=[
            "Check class imbalance; accuracy alone can be misleading on imbalanced targets.",
            "All preprocessing was fit strictly on training folds to prevent leakage.",
        ],
    )


def run_clustering(
    df: pd.DataFrame,
    feature_cols: list[str],
    method: Literal["kmeans", "dbscan"] = "kmeans",
    n_clusters: int = 3,
    eps: float = 0.5,
    min_samples: int = 5,
    seed: int | None = None,
) -> MLResult:
    """Run K-Means or DBSCAN clustering on scaled numeric features."""
    rs = settings.random_seed if seed is None else seed
    num_feats = [c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(num_feats) < 2:
        raise ValueError("Select at least 2 numeric columns for clustering.")

    sub = df[num_feats].dropna().copy()
    if len(sub) < 10:
        raise ValueError("Need at least 10 complete rows for clustering.")

    X_scaled = StandardScaler().fit_transform(sub)
    if method == "kmeans":
        k = min(n_clusters, len(sub) - 1)
        model = KMeans(n_clusters=k, n_init=10, random_state=rs)
        labels = model.fit_predict(X_scaled)
        model_label = f"K-Means (k={k})"
    else:
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X_scaled)
        model_label = f"DBSCAN (eps={eps}, min_samples={min_samples})"

    n_unique = len(set(labels) - {-1})
    sil = float(silhouette_score(X_scaled, labels)) if n_unique >= 2 and len(set(labels)) < len(sub) else None

    out_df = sub.copy()
    out_df["Cluster"] = labels.astype(str)
    profile = out_df.groupby("Cluster")[num_feats].mean().round(3).reset_index()

    return MLResult(
        task="clustering",
        model_name=model_label,
        metrics={
            "n_clusters_found": n_unique,
            "silhouette_score": round(sil, 4) if sil is not None else None,
            "rows_clustered": len(sub),
        },
        predictions_df=out_df,
        extra={"cluster_profiles": profile},
        limitations=["Clusters depend on feature scaling and chosen hyperparameters; validate domain meaning."],
    )


def run_pca(df: pd.DataFrame, feature_cols: list[str], n_components: int = 3) -> MLResult:
    """Perform Principal Component Analysis (PCA) on standardized numeric features."""
    num_feats = [c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(num_feats) < 2:
        raise ValueError("PCA requires at least 2 numeric columns.")
    sub = df[num_feats].dropna()
    if len(sub) < 5:
        raise ValueError("Insufficient complete rows for PCA.")

    k = min(n_components, len(num_feats), len(sub))
    X_scaled = StandardScaler().fit_transform(sub)
    pca = PCA(n_components=k, random_state=settings.random_seed)
    comps = pca.fit_transform(X_scaled)

    comp_cols = [f"PC{i+1}" for i in range(k)]
    proj_df = pd.DataFrame(comps, columns=comp_cols, index=sub.index)
    loadings_df = pd.DataFrame(pca.components_.T, index=num_feats, columns=comp_cols).round(4)

    return MLResult(
        task="pca",
        model_name=f"PCA ({k} components)",
        metrics={
            "explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
            "cumulative_variance": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        },
        predictions_df=proj_df,
        extra={"loadings": loadings_df},
        limitations=["PCA captures linear variance only and is sensitive to outliers."],
    )


def run_anomaly_detection(
    df: pd.DataFrame,
    feature_cols: list[str],
    contamination: float = 0.05,
    seed: int | None = None,
) -> MLResult:
    """Detect multivariate anomalies using Isolation Forest."""
    rs = settings.random_seed if seed is None else seed
    num_feats = [c for c in feature_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not num_feats:
        raise ValueError("Select at least 1 numeric column for anomaly detection.")
    sub = df[num_feats].dropna()
    if len(sub) < 10:
        raise ValueError("Need at least 10 complete rows for Isolation Forest.")

    X_scaled = StandardScaler().fit_transform(sub)
    iso = IsolationForest(contamination=contamination, random_state=rs)
    preds = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)

    out_df = df.loc[sub.index].copy()
    out_df["Is_Anomaly"] = preds == -1
    out_df["Anomaly_Score"] = np.round(scores, 4)

    n_anom = int((preds == -1).sum())
    return MLResult(
        task="anomaly_detection",
        model_name="Isolation Forest",
        metrics={
            "total_rows": len(sub),
            "anomalies_detected": n_anom,
            "anomaly_pct": round(n_anom / len(sub) * 100.0, 2),
        },
        predictions_df=out_df,
        limitations=["Contamination parameter sets expected anomaly rate; verify flagged records with domain context."],
    )


def run_time_series_forecast(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    freq: str = "ME",
    horizon: int = 6,
) -> MLResult:
    """Aggregate time series and forecast future periods using Exponential Smoothing / Holt."""
    tmp = df[[date_col, value_col]].copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp[value_col] = pd.to_numeric(tmp[value_col], errors="coerce")
    tmp = tmp.dropna().sort_values(date_col)
    if len(tmp) < 8:
        raise ValueError("Need at least 8 valid dated observations for forecasting.")

    ts = tmp.set_index(date_col)[value_col].resample(freq).sum()
    if len(ts) < 6:
        raise ValueError(f"Resampling at '{freq}' produced only {len(ts)} periods; need >= 6.")

    # Holdout last min(3, len//4) periods for error metric
    holdout_n = min(3, max(1, len(ts) // 5))
    train_ts = ts.iloc[:-holdout_n]
    test_ts = ts.iloc[-holdout_n:]

    def _fit_forecast(series: pd.Series, steps: int) -> np.ndarray:
        if len(series) >= 24:
            seasonal_periods = 12 if freq.startswith("M") else 4
            model = ExponentialSmoothing(
                series, trend="add", seasonal="add", seasonal_periods=seasonal_periods
            ).fit(optimized=True)
        elif len(series) >= 4:
            model = ExponentialSmoothing(series, trend="add", seasonal=None).fit(optimized=True)
        else:
            return np.repeat(series.mean(), steps)
        return np.asarray(model.forecast(steps))

    val_pred = _fit_forecast(train_ts, holdout_n)
    holdout_rmse = float(np.sqrt(mean_squared_error(test_ts.values, val_pred)))
    holdout_mae = float(mean_absolute_error(test_ts.values, val_pred))

    future_vals = _fit_forecast(ts, horizon)
    last_date = ts.index[-1]
    future_idx = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]

    hist_df = pd.DataFrame({"Period": ts.index, "Value": ts.values, "Type": "Historical"})
    fc_df = pd.DataFrame({"Period": future_idx, "Value": future_vals, "Type": "Forecast"})
    combined = pd.concat([hist_df, fc_df], ignore_index=True)

    return MLResult(
        task="forecasting",
        model_name="Holt-Winters Exponential Smoothing",
        metrics={
            "periods_observed": len(ts),
            "forecast_horizon": horizon,
            "holdout_rmse": round(holdout_rmse, 4),
            "holdout_mae": round(holdout_mae, 4),
        },
        predictions_df=combined,
        limitations=[
            "Assumes historical trend/seasonality patterns continue; external shocks are not modeled.",
        ],
    )
