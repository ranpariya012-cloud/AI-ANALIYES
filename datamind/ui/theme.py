"""Modern BI theme styling (Dark & Light modes) and reusable KPI card components."""

from __future__ import annotations

import streamlit as st


def inject_theme_css(mode: str = "dark") -> None:
    """Inject clean, responsive CSS for dark or light BI workspace."""
    if mode == "light":
        bg = "#F8FAFC"
        card_bg = "#FFFFFF"
        border = "#E2E8F0"
        text = "#0F172A"
        muted = "#64748B"
        accent = "#2563EB"
    else:
        bg = "#0F172A"
        card_bg = "#1E293B"
        border = "#334155"
        text = "#F8FAFC"
        muted = "#94A3B8"
        accent = "#60A5FA"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        .dm-kpi-card {{
            background: {card_bg};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 10px;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
        }}
        .dm-kpi-label {{
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {muted};
            margin-bottom: 4px;
        }}
        .dm-kpi-value {{
            font-size: 26px;
            font-weight: 700;
            color: {accent};
            line-height: 1.2;
        }}
        .dm-kpi-sub {{
            font-size: 12px;
            color: {muted};
            margin-top: 4px;
        }}
        .dm-badge-pass {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            color: #10B981;
        }}
        .dm-badge-warn {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            background: rgba(245, 158, 11, 0.16);
            color: #F59E0B;
        }}
        .dm-section-header {{
            font-size: 18px;
            font-weight: 700;
            margin: 12px 0 8px 0;
            padding-bottom: 6px;
            border-bottom: 1px solid {border};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    """Render a styled KPI card."""
    st.markdown(
        f"""
        <div class="dm-kpi-card">
            <div class="dm-kpi-label">{label}</div>
            <div class="dm-kpi-value">{value}</div>
            <div class="dm-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
