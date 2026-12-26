"""Tests for SQL Lab, transformations, AI insights, BI export, and reporting."""

import pandas as pd

from datamind.insights.generator import answer_question_over_data, generate_local_insights
from datamind.profiling.profiler import profile_dataset
from datamind.reporting.exporter import (
    export_csv_bytes,
    export_excel_bytes,
    export_html_report,
    export_pdf_report,
)
from datamind.sql_lab.executor import execute_sql_over_datasets
from datamind.transform.pipeline import add_calculated_column, pivot_dataset, unpivot_dataset
from datamind.visualization.charts import auto_generate_dashboard_spec, build_chart, export_dashboard_html
from sample_data.generate_samples import generate_retail_sales


def test_sql_transform_insights_and_exports():
    df = generate_retail_sales(n=120)

    # SQL Lab
    res, ms = execute_sql_over_datasets({"retail_sales": df}, "SELECT region, COUNT(*) AS cnt FROM retail_sales GROUP BY region")
    assert len(res) >= 4
    assert ms >= 0

    # Calculated column
    df2 = add_calculated_column(df, "margin", "profit / revenue")
    assert "margin" in df2.columns

    # Pivot & Unpivot
    pt = pivot_dataset(df, "region", "category", "revenue", aggfunc="sum")
    assert "region" in pt.columns
    melted = unpivot_dataset(pt, id_vars=["region"], value_vars=[c for c in pt.columns if c != "region"])
    assert "Variable" in melted.columns

    # Insights & Q&A
    prof = profile_dataset(df)
    ins = generate_local_insights(df, prof, target_col="revenue")
    assert "rows" in ins.executive_summary
    ans = answer_question_over_data("How many rows and missing values?", df, prof)
    assert "rows" in ans.lower()

    # BI Dashboard & Reports
    spec = auto_generate_dashboard_spec(df, prof)
    figs = [build_chart(df, ch["chart_type"], x=ch.get("x"), y=ch.get("y"), title=ch["title"]) for ch in spec["charts"][:2]]
    html_dash = export_dashboard_html(spec["title"], spec["kpis"], figs)
    assert b"<html" in html_dash

    assert b"order_id" in export_csv_bytes(df)
    assert len(export_excel_bytes(df, prof, insight_report=ins)) > 1000
    assert b"Executive Analytics Report" in export_html_report("retail_sales", prof, ins, figures=figs)
    pdf_bytes = export_pdf_report("retail_sales", prof, ins)
    assert pdf_bytes.startswith(b"%PDF")
