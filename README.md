# DATAMIND AI

**Production-Grade, Local-First, Free-to-Use AI Data Analytics, Statistics & Business Intelligence Platform**

DATAMIND AI enables analysts, data scientists, engineers, and business teams to upload unfamiliar datasets or connect read-only databases, automatically profile and clean data reversibly, run assumption-checked statistical hypothesis tests, train leakage-safe ML models, query via read-only DuckDB SQL, build interactive BI dashboards, and export executive reports — **100% locally with zero paid API keys or subscriptions**.

---

## Key Capabilities

1. **Multi-Format Ingestion & Read-Only DB Connectors**: CSV, TSV, Excel (`.xlsx`/`.xls` with sheet picker), JSON, Parquet, SQLite, plus PostgreSQL/MySQL/SQLite read-only SQLAlchemy connectors.
2. **Data Quality & Profiling**: Semantic type detection, quality scoring (0–100), validation rules, **preview-before-apply** reversible cleaning, undo stack, immutable original snapshots, and audit trail.
3. **Exploratory Data Analysis (EDA)**: Extended descriptive stats, multi-method outlier detection (IQR, Z-score, MAD), Pearson/Spearman/Kendall correlations, covariance, frequency tables, group-by, cross-tabulation, and time trends.
4. **Statistical Testing Lab**: Smart test recommender + Student/Welch t-tests, paired t, Mann-Whitney U, Wilcoxon, One-Way ANOVA, Kruskal-Wallis, MANOVA, Chi-Square, Fisher's Exact, Shapiro-Wilk, Levene, OLS regression diagnostics (Durbin-Watson, Jarque-Bera, Breusch-Pagan, VIF), power analysis, and FDR/Bonferroni correction.
5. **ML & Forecasting Studio**: Leakage-safe Scikit-learn pipelines (`ColumnTransformer` + CV) for Regression, Classification, K-Means/DBSCAN Clustering, PCA, Isolation Forest Anomaly Detection, and Holt-Winters Time-Series Forecasting.
6. **AI Insights & Q&A**: Built-in deterministic statistical-to-NL insight engine (zero fabrication) + optional local Ollama or OpenAI-compatible endpoint integration.
7. **BI Dashboard Studio**: Auto-generated KPIs & Plotly charts, interactive slicers, custom chart builder, dashboard versioning, and HTML/PNG export.
8. **SQL Lab & Transformations**: Read-only DuckDB SQL over loaded datasets, AST-validated calculated columns, joins, append, pivot/unpivot.
9. **Report Center**: Executive HTML, PDF, multi-sheet Excel, and formula-sanitized CSV exports.

---

## Installation (Windows, macOS, Linux)

Requires **Python 3.12+**.

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python sample_data\generate_samples.py
streamlit run app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python sample_data/generate_samples.py
streamlit run app.py
```

---

## Running Automated Tests

```bash
pytest -v
```

---

## Optional Local LLM Setup (Free & Private)
By default, `DATAMIND_LLM_PROVIDER=none` uses the built-in deterministic local insight engine. To enable natural-language Q&A via a local LLM (e.g., [Ollama](https://ollama.com/)):
1. Install Ollama and pull a model (e.g. `ollama pull llama3.2`).
2. Set in `.env`:
   ```env
   DATAMIND_LLM_PROVIDER=ollama
   DATAMIND_LLM_BASE_URL=http://localhost:11434/v1
   DATAMIND_LLM_MODEL=llama3.2
   ```
**Hardware Note:** Running local 3B–8B LLMs typically requires 8–16 GB RAM (or a 6–8 GB VRAM GPU). Core analytics, statistics, ML, and local insights run smoothly on standard laptops (4+ GB RAM).

---

## Documentation
- [System Architecture](docs/ARCHITECTURE.md)
- [Database & Workspace Schema](docs/DATABASE_SCHEMA.md)
- [Troubleshooting & Deployment Guide](docs/TROUBLESHOOTING.md)
