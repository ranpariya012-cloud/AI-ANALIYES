# DATAMIND AI — System Architecture

## 1. Design Principles
- **Privacy-First & Local-First**: All ingestion, profiling, cleaning, statistics, machine learning, SQL querying, and BI rendering execute locally in Python (Pandas, Polars, DuckDB, SciPy, Statsmodels, Scikit-learn). Zero external API calls are required.
- **Immutability of Original Data**: Uploaded datasets are stored in an immutable `original` snapshot per dataset. All cleaning and transformation steps operate on a working copy with full undo/reset and audit logging.
- **Statistical Rigor**: Hypothesis tests are recommended based on variable types, sample size, normality (Shapiro-Wilk), and variance homogeneity (Levene). Outputs always include hypotheses, assumptions, test statistic, degrees of freedom, p-value, confidence interval, effect size, interpretation, and limitations.
- **Security by Design**: Strict file extension/size validation, path traversal prevention, CSV/Excel formula injection sanitization, AST-validated calculated column expressions (no `eval`/`exec`), and read-only SQL guardrails blocking DDL/DML/PRAGMA/COPY.

## 2. High-Level Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit UI Layer (app.py + datamind/ui/pages)"] --> State["Session-Isolated State & Project Workspace"]
    State --> Core["Core Security & Audit Log"]

    UI --> Ingest["Ingestion Layer (CSV, Excel, JSON, Parquet, SQLite, PostgreSQL/MySQL)"]
    Ingest --> Core

    State --> Profile["Profiling Engine (Polars/Pandas)"]
    State --> Quality["Data Quality & Reversible Cleaner"]
    State --> Transform["Transformation Pipeline & DuckDB SQL Lab"]

    State --> EDA["EDA Analyzer"]
    State --> Stats["Statistical Testing Engine (SciPy / Statsmodels)"]
    State --> ML["ML & Forecasting Studio (Scikit-learn)"]

    Profile --> Insights["AI Insight Generator (Local Deterministic + Optional LLM)"]
    EDA --> Insights
    Stats --> Insights
    ML --> Insights

    State --> Viz["BI Dashboard Studio (Plotly + Cross-Filtering)"]
    Insights --> Report["Report Studio (HTML, PDF, Excel, CSV)"]
    Viz --> Report
    Stats --> Report
    ML --> Report
```

## 3. Module Responsibilities

| Layer | Package | Key Responsibilities |
| :--- | :--- | :--- |
| **Config & Logging** | `datamind.config`, `datamind.logging_config` | Pydantic settings, deterministic seed (`42`), structured logging, audit events |
| **Core & Security** | `datamind.core.security`, `datamind.core.project` | Upload validation, SQL read-only guard, formula-injection guard, project persistence |
| **Ingestion** | `datamind.ingestion.loader`, `db_connector` | Multi-format file parsing (Polars/Pandas/OpenPyXL/PyArrow), SQLAlchemy read-only DB connectors |
| **Profiling & Quality** | `datamind.profiling`, `datamind.quality` | Semantic type inference, quality scoring, preview-before-apply reversible cleaning |
| **EDA & Statistics** | `datamind.eda`, `datamind.statistics` | Descriptive stats, correlations, smart test recommender, parametric & nonparametric tests, power, FDR |
| **Machine Learning** | `datamind.ml` | Leakage-safe `Pipeline` + `ColumnTransformer`, CV, regression, classification, clustering, PCA, forecasting, anomaly detection |
| **AI Insights** | `datamind.insights` | Grounded statistical-to-NL narrative generation, Q&A over computed facts, optional Ollama/OpenAI-compatible endpoint |
| **SQL & Transform** | `datamind.sql_lab`, `datamind.transform` | DuckDB read-only SQL over session DataFrames, AST-safe calculated columns, joins, pivots, reusable pipelines |
| **Visualization & Reporting** | `datamind.visualization`, `datamind.reporting` | Auto-BI dashboard generator, interactive Plotly charts, HTML/PDF/Excel/CSV export |
| **UI** | `datamind.ui` | Session-isolated state, dark/light CSS theme, 9 cohesive workspace pages |
