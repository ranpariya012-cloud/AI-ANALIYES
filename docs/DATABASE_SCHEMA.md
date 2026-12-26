# DATAMIND AI — Database & Workspace Schema

DATAMIND AI supports two persistence layers:
1. **In-Memory Analytical Engine (DuckDB + Polars/Pandas)** for zero-copy/fast analytical queries during a session.
2. **Project Workspace Storage (JSON + Parquet snapshots)** under `workspaces/<project_id>/` for saving/loading projects, datasets, audit logs, dashboards, and saved SQL queries.

## 1. Project Workspace Directory Layout

```text
workspaces/
└── <project_id>/
    ├── project.json            # Project metadata, settings, saved queries, dashboard specs
    ├── audit_log.jsonl         # Append-only audit trail of all cleaning & transform actions
    ├── datasets/
    │   ├── <dataset_id>_original.parquet   # Immutable original uploaded snapshot
    │   └── <dataset_id>_working.parquet    # Current cleaned/transformed dataset
    └── pipelines/
        └── <dataset_id>_pipeline.json      # Reversible cleaning & transformation steps
```

## 2. Project Metadata Schema (`project.json`)

```json
{
  "project_id": "proj_20261226_abc123",
  "name": "Retail Analytics Demo",
  "created_at": "2026-12-26T10:00:00Z",
  "updated_at": "2026-12-26T10:30:00Z",
  "active_dataset": "retail_sales",
  "datasets": {
    "retail_sales": {
      "dataset_id": "ds_retail_sales",
      "source_type": "csv",
      "row_count": 1200,
      "col_count": 11,
      "cleaning_steps": [],
      "transform_steps": []
    }
  },
  "saved_queries": [
    {
      "name": "Top Regions by Revenue",
      "sql": "SELECT region, SUM(revenue) AS total_revenue FROM retail_sales GROUP BY region ORDER BY total_revenue DESC"
    }
  ],
  "dashboards": [
    {
      "dashboard_id": "dash_default",
      "title": "Executive Overview",
      "kpis": [],
      "charts": []
    }
  ]
}
```

## 3. External Database Connections
- Supported engines via SQLAlchemy: **SQLite** (`sqlite:///...`), **PostgreSQL** (`postgresql+psycopg2://...`), **MySQL** (`mysql+pymysql://...`).
- All external queries pass through `validate_read_only_sql()` before execution, blocking `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `GRANT`, `REVOKE`, `ATTACH`, `COPY`, `PRAGMA`, and multi-statement `;` injection.
