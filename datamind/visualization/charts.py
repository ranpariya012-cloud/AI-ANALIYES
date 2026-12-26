"""Interactive Plotly charts, auto-BI dashboard generation, and HTML/PNG export."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from datamind.config import settings
from datamind.profiling.profiler import DatasetProfile, profile_dataset

PALETTE = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#06B6D4", "#EC4899"]


def _downsample(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) > settings.max_plot_points:
        return df.sample(n=settings.max_plot_points, random_state=settings.random_seed)
    return df


def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x: str | None = None,
    y: str | None = None,
    color: str | None = None,
    title: str = "",
    agg: str = "sum",
    theme_mode: str = "dark",
) -> go.Figure:
    """Create a styled Plotly figure from a DataFrame and chart specification."""
    template = "plotly_dark" if theme_mode == "dark" else "plotly_white"
    plot_df = _downsample(df)

    if chart_type == "Bar" and x and y:
        grouped = plot_df.groupby(x, dropna=False)[y].agg(agg).reset_index().sort_values(y, ascending=False).head(25)
        fig = px.bar(grouped, x=x, y=y, color=color if color and color in grouped.columns else None, title=title, template=template, color_discrete_sequence=PALETTE)
    elif chart_type == "Line" and x and y:
        tmp = plot_df.sort_values(x)
        fig = px.line(tmp, x=x, y=y, color=color, title=title, template=template, color_discrete_sequence=PALETTE)
    elif chart_type == "Area" and x and y:
        tmp = plot_df.sort_values(x)
        fig = px.area(tmp, x=x, y=y, color=color, title=title, template=template, color_discrete_sequence=PALETTE)
    elif chart_type == "Scatter" and x and y:
        fig = px.scatter(plot_df, x=x, y=y, color=color, title=title, template=template, color_discrete_sequence=PALETTE, opacity=0.75)
    elif chart_type == "Histogram" and x:
        fig = px.histogram(plot_df, x=x, color=color, nbins=30, title=title, template=template, color_discrete_sequence=PALETTE)
    elif chart_type == "Box" and y:
        fig = px.box(plot_df, x=x, y=y, color=color, title=title, template=template, color_discrete_sequence=PALETTE)
    elif chart_type == "Violin" and y:
        fig = px.violin(plot_df, x=x, y=y, color=color, box=True, title=title, template=template, color_discrete_sequence=PALETTE)
    elif chart_type == "Pie" and x:
        if y and pd.api.types.is_numeric_dtype(plot_df[y]):
            grouped = plot_df.groupby(x, dropna=False)[y].sum().reset_index().sort_values(y, ascending=False).head(10)
            fig = px.pie(grouped, names=x, values=y, hole=0.45, title=title, template=template, color_discrete_sequence=PALETTE)
        else:
            vc = plot_df[x].fillna("<Missing>").astype(str).value_counts().head(10).reset_index()
            vc.columns = [x, "Count"]
            fig = px.pie(vc, names=x, values="Count", hole=0.45, title=title, template=template, color_discrete_sequence=PALETTE)
    elif chart_type == "Heatmap":
        num_df = df.select_dtypes(include=[np.number])
        corr = num_df.corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=title or "Correlation Heatmap", template=template)
    else:
        fig = go.Figure()
        fig.update_layout(title=title or "Select valid columns to render chart", template=template)

    fig.update_layout(
        margin=dict(l=24, r=24, t=48, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def auto_generate_dashboard_spec(
    df: pd.DataFrame,
    profile: DatasetProfile | None = None,
    title: str = "Executive BI Dashboard",
) -> dict[str, Any]:
    """Automatically design KPI cards and charts tailored to the dataset schema."""
    prof = profile or profile_dataset(df)
    num_cols = [c.name for c in prof.columns if c.semantic_type in ("numeric_continuous", "numeric_discrete")]
    cat_cols = [c.name for c in prof.columns if c.semantic_type in ("categorical", "boolean") and 2 <= c.unique_count <= 20]
    dt_cols = [c.name for c in prof.columns if c.semantic_type == "datetime"]

    kpis = [
        {"label": "Total Records", "value": f"{len(df):,}", "sub": f"{df.shape[1]} columns"},
        {"label": "Quality Score", "value": f"{prof.quality_score}/100", "sub": f"{prof.total_missing_pct:.1f}% missing"},
    ]
    for col in num_cols[:2]:
        s = df[col].dropna()
        if not s.empty:
            kpis.append(
                {
                    "label": f"Total {col}",
                    "value": f"{s.sum():,.2f}" if abs(s.sum()) < 1e9 else f"{s.sum():.2e}",
                    "sub": f"Avg: {s.mean():,.2f}",
                }
            )

    charts: list[dict[str, Any]] = []
    if dt_cols and num_cols:
        charts.append(
            {"chart_type": "Line", "x": dt_cols[0], "y": num_cols[0], "title": f"{num_cols[0]} Over Time ({dt_cols[0]})", "agg": "sum"}
        )
    if cat_cols and num_cols:
        charts.append(
            {"chart_type": "Bar", "x": cat_cols[0], "y": num_cols[0], "title": f"{num_cols[0]} by {cat_cols[0]}", "agg": "sum"}
        )
        charts.append(
            {"chart_type": "Box", "x": cat_cols[0], "y": num_cols[0], "title": f"{num_cols[0]} Distribution by {cat_cols[0]}", "agg": "mean"}
        )
    if num_cols:
        charts.append(
            {"chart_type": "Histogram", "x": num_cols[0], "y": None, "title": f"Distribution of {num_cols[0]}", "agg": "count"}
        )
    if len(num_cols) >= 2:
        charts.append(
            {
                "chart_type": "Scatter",
                "x": num_cols[0],
                "y": num_cols[1],
                "color": cat_cols[0] if cat_cols else None,
                "title": f"{num_cols[1]} vs {num_cols[0]}",
                "agg": "none",
            }
        )
    if cat_cols:
        charts.append(
            {
                "chart_type": "Pie",
                "x": cat_cols[0],
                "y": num_cols[0] if num_cols else None,
                "title": f"Share by {cat_cols[0]}",
                "agg": "sum",
            }
        )

    return {"title": title, "kpis": kpis[:4], "charts": charts[:6]}


def export_dashboard_html(title: str, kpis: list[dict[str, Any]], figures: list[go.Figure]) -> bytes:
    """Export an interactive standalone HTML dashboard."""
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{k["label"]}</div>'
        f'<div class="kpi-val">{k["value"]}</div>'
        f'<div class="kpi-sub">{k.get("sub", "")}</div></div>'
        for k in kpis
    )
    chart_divs = "".join(
        f'<div class="card">{fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)}</div>'
        for i, fig in enumerate(figures)
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{title} — DATAMIND AI</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
  h1 {{ margin-bottom: 16px; font-size: 24px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }}
  .kpi-label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; }}
  .kpi-val {{ font-size: 26px; font-weight: 700; margin: 6px 0; color: #60a5fa; }}
  .kpi-sub {{ font-size: 12px; color: #cbd5e1; }}
  .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 12px; }}
</style>
</head>
<body>
  <h1>{title}</h1>
  <div class="kpi-grid">{kpi_html}</div>
  <div class="chart-grid">{chart_divs}</div>
</body>
</html>"""
    return html.encode("utf-8")


def export_figure_png(fig: go.Figure) -> bytes:
    """Render a Plotly figure to PNG bytes using Kaleido."""
    return fig.to_image(format="png", width=1100, height=620, scale=2)
