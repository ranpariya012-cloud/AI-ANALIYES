"""Report Studio exporter for CSV, Excel, HTML, and PDF with formula-injection protection."""

from __future__ import annotations

import html
import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fpdf import FPDF

from datamind.core.security import sanitize_dataframe_for_export
from datamind.insights.generator import InsightReport
from datamind.profiling.profiler import DatasetProfile
from datamind.statistics.engine import StatisticalTestResult


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export DataFrame to UTF-8 CSV bytes with formula-injection neutralization."""
    safe_df = sanitize_dataframe_for_export(df)
    return safe_df.to_csv(index=False).encode("utf-8")


def export_excel_bytes(
    df: pd.DataFrame,
    profile: DatasetProfile | None = None,
    stat_results: list[StatisticalTestResult] | None = None,
    insight_report: InsightReport | None = None,
) -> bytes:
    """Export multi-sheet Excel workbook with data, profile, statistics, and insights."""
    buf = io.BytesIO()
    safe_df = sanitize_dataframe_for_export(df)

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        safe_df.to_excel(writer, sheet_name="Cleaned_Data", index=False)

        if profile is not None:
            prof_df = sanitize_dataframe_for_export(profile.to_summary_dataframe())
            prof_df.to_excel(writer, sheet_name="Data_Profile", index=False)

        if stat_results:
            rows = [
                {
                    "Test": r.test_name,
                    "Statistic": f"{r.statistic_name}={r.statistic:.4f}",
                    "df": r.degrees_of_freedom,
                    "p_value": r.p_value,
                    "Reject_H0": r.reject_null,
                    "Effect_Size": f"{r.effect_size_name}: {r.effect_size:.4f}" if r.effect_size is not None else "",
                    "Interpretation": r.interpretation,
                }
                for r in stat_results
            ]
            sanitize_dataframe_for_export(pd.DataFrame(rows)).to_excel(writer, sheet_name="Statistical_Tests", index=False)

        if insight_report is not None:
            ins_rows = [{"Section": "Executive Summary", "Content": insight_report.executive_summary}]
            for f in insight_report.key_findings:
                ins_rows.append({"Section": "Key Finding", "Content": f})
            for s in insight_report.segment_comparisons:
                ins_rows.append({"Section": "Segment Comparison", "Content": s})
            for r in insight_report.anomalies_and_risks:
                ins_rows.append({"Section": "Risk / Anomaly", "Content": r})
            for rec in insight_report.recommendations:
                ins_rows.append({"Section": "Recommendation", "Content": rec})
            sanitize_dataframe_for_export(pd.DataFrame(ins_rows)).to_excel(writer, sheet_name="AI_Insights", index=False)

    return buf.getvalue()


def export_html_report(
    dataset_name: str,
    profile: DatasetProfile,
    insight_report: InsightReport,
    stat_results: list[StatisticalTestResult] | None = None,
    ml_summaries: list[dict[str, Any]] | None = None,
    figures: list[Any] | None = None,
) -> bytes:
    """Generate a polished standalone HTML analytics report."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    prof_html = profile.to_summary_dataframe().to_html(index=False, classes="tbl", border=0)

    findings_li = "".join(f"<li>{html.escape(x)}</li>" for x in insight_report.key_findings)
    recs_li = "".join(f"<li>{html.escape(x)}</li>" for x in insight_report.recommendations)
    risks_li = "".join(f"<li>{html.escape(x)}</li>" for x in insight_report.anomalies_and_risks)

    stats_section = ""
    if stat_results:
        cards = ""
        for r in stat_results:
            cards += (
                f"<div class='stat-card'><h4>{html.escape(r.test_name)}</h4>"
                f"<p><b>H0:</b> {html.escape(r.null_hypothesis)}</p>"
                f"<p><b>Result:</b> {html.escape(r.statistic_name)} = {r.statistic:.4f}, p = {r.p_value:.4g} "
                f"({'Reject H0' if r.reject_null else 'Fail to reject H0'})</p>"
                f"<p><b>Interpretation:</b> {html.escape(r.interpretation)}</p></div>"
            )
        stats_section = f"<h2>Statistical Hypothesis Tests</h2>{cards}"

    ml_section = ""
    if ml_summaries:
        ml_cards = "".join(
            f"<div class='stat-card'><h4>{html.escape(str(m.get('model_name', 'Model')))} ({html.escape(str(m.get('task', '')))})</h4>"
            f"<p>{html.escape(str(m.get('metrics', {})))}</p></div>"
            for m in ml_summaries
        )
        ml_section = f"<h2>Machine Learning & Modeling</h2>{ml_cards}"

    charts_section = ""
    if figures:
        charts_section = "<h2>Key Visualizations</h2>" + "".join(
            fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
            for i, fig in enumerate(figures)
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>DATAMIND AI Report — {html.escape(dataset_name)}</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; color: #0f172a; background: #f8fafc; max-width: 1120px; margin: 0 auto; padding: 32px; line-height: 1.55; }}
  h1, h2 {{ color: #1e3a8a; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .meta {{ color: #475569; font-size: 13px; margin-bottom: 24px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; color: #64748b; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: #2563eb; }}
  .tbl {{ width: 100%; border-collapse: collapse; font-size: 12px; background: #fff; margin: 16px 0; }}
  .tbl th, .tbl td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  .tbl th {{ background: #f1f5f9; }}
  .stat-card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px; margin-bottom: 12px; }}
  .note {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px; font-size: 13px; margin-top: 24px; }}
</style>
</head>
<body>
  <h1>DATAMIND AI — Executive Analytics Report</h1>
  <div class="meta">Dataset: <b>{html.escape(dataset_name)}</b> | Generated: {now}</div>
  <div class="kpi-row">
    <div class="kpi"><div class="lbl">Rows</div><div class="val">{profile.row_count:,}</div></div>
    <div class="kpi"><div class="lbl">Columns</div><div class="val">{profile.col_count}</div></div>
    <div class="kpi"><div class="lbl">Quality Score</div><div class="val">{profile.quality_score}/100</div></div>
    <div class="kpi"><div class="lbl">Missing Cells</div><div class="val">{profile.total_missing_pct:.2f}%</div></div>
  </div>
  <h2>Executive Summary</h2>
  <p>{html.escape(insight_report.executive_summary)}</p>
  <h2>Key Findings</h2><ul>{findings_li}</ul>
  <h2>Risks & Anomalies</h2><ul>{risks_li}</ul>
  <h2>Recommendations</h2><ul>{recs_li}</ul>
  <h2>Data Profile & Quality</h2>{prof_html}
  {stats_section}
  {ml_section}
  {charts_section}
  <div class="note"><b>Methodology & Limitations:</b> {html.escape(insight_report.methodology_note)}</div>
</body>
</html>"""
    return doc.encode("utf-8")


def _pdf_safe(text: str) -> str:
    """Replace non-latin1 symbols so built-in FPDF Helvetica renders cleanly."""
    repl = {
        "η²": "eta^2",
        "ε²": "eps^2",
        "χ²": "chi^2",
        "ρ": "rho",
        "≥": ">=",
        "≤": "<=",
        "≠": "!=",
        "—": "-",
        "–": "-",
        "’": "'",
        "“": '"',
        "”": '"',
    }
    for k, v in repl.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_pdf_report(
    dataset_name: str,
    profile: DatasetProfile,
    insight_report: InsightReport,
    stat_results: list[StatisticalTestResult] | None = None,
    ml_summaries: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate a clean multi-section PDF report using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, _pdf_safe(f"DATAMIND AI Report: {dataset_name}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        7,
        _pdf_safe(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Quality Score: {profile.quality_score}/100"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    def _section(title: str, lines: list[str]) -> None:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, _pdf_safe(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for line in lines:
            pdf.multi_cell(0, 6, _pdf_safe(line))
            pdf.ln(1)
        pdf.ln(3)

    _section("1. Executive Summary", [insight_report.executive_summary])
    _section("2. Key Findings", [f"- {x}" for x in insight_report.key_findings])
    _section("3. Risks & Anomalies", [f"- {x}" for x in insight_report.anomalies_and_risks])
    _section("4. Actionable Recommendations", [f"- {x}" for x in insight_report.recommendations])

    if stat_results:
        stat_lines = [
            f"- {r.test_name}: {r.statistic_name}={r.statistic:.4f}, p={r.p_value:.4g} -> {r.interpretation}"
            for r in stat_results
        ]
        _section("5. Statistical Test Results", stat_lines)

    if ml_summaries:
        ml_lines = [f"- {m.get('model_name')} ({m.get('task')}): {m.get('metrics')}" for m in ml_summaries]
        _section("6. Machine Learning Summary", ml_lines)

    _section("Methodology & Limitations", [insight_report.methodology_note])

    return bytes(pdf.output())
