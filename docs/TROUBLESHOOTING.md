# Troubleshooting & Deployment Guide

## Common Issues & Fixes

### 1. `ModuleNotFoundError` when running `streamlit run app.py`
Ensure your virtual environment is activated:
- Windows: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

### 2. PostgreSQL or MySQL connection driver missing
`SQLAlchemy` is installed by default, but external database drivers are optional:
- PostgreSQL: `pip install psycopg2-binary`
- MySQL: `pip install pymysql`

### 3. PNG Chart Export fails in BI Dashboard Studio
Plotly static image export uses `kaleido`. On some headless Linux/Windows environments, Kaleido requires Chrome/Chromium. Interactive **HTML Dashboard** and **HTML/PDF Report** exports work without Chrome.

### 4. Large File Performance (>100 MB)
- Prefer **Parquet** or **CSV** (ingested via Polars) over `.xlsx` for large datasets.
- Adjust `DATAMIND_MAX_UPLOAD_MB` in `.env` and `maxUploadSize` in `.streamlit/config.toml`.

---

## Deployment Options (Self-Hosted / Local / Docker)

DATAMIND AI is designed to run locally on your workstation or an internal server:

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

For production multi-user deployments:
- Place behind a reverse proxy (Nginx / Caddy / Traefik) with HTTPS and authentication.
- Note that Streamlit keeps per-browser-tab `st.session_state` isolated, preventing cross-user data leakage in memory.
