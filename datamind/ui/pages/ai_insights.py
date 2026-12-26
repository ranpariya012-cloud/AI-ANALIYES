"""AI Insights & Grounded Natural-Language Q&A."""

from __future__ import annotations

import streamlit as st

from datamind.config import settings
from datamind.insights.generator import answer_question_over_data, generate_local_insights
from datamind.profiling.profiler import profile_dataset
from datamind.ui.state import get_workspace


def render() -> None:
    st.title("AI Insights & Data Q&A")
    mode_label = "Local Deterministic Engine (Zero API Keys)" if settings.llm_provider == "none" else f"Hybrid ({settings.llm_provider})"
    st.caption(f"Active Mode: **{mode_label}** — all findings are strictly grounded in computed statistics.")

    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        st.warning("Load a dataset in Upload & Workspace first.")
        return

    df = entry.working_df
    prof = profile_dataset(df)
    num_cols = df.select_dtypes(include="number").columns.tolist()

    target = st.selectbox("Optional Target / Focus Metric", ["None"] + num_cols)
    report = generate_local_insights(df, prof, target_col=None if target == "None" else target)

    st.subheader("Executive Summary")
    st.info(report.executive_summary)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Key Findings")
        for f in report.key_findings:
            st.markdown(f"- {f}")
        st.subheader("Segment Comparisons")
        for s in report.segment_comparisons:
            st.markdown(f"- {s}")
    with c2:
        st.subheader("Risks & Anomalies")
        for r in report.anomalies_and_risks:
            st.markdown(f"- {r}")
        st.subheader("Actionable Recommendations")
        for rec in report.recommendations:
            st.markdown(f"- {rec}")

    if report.key_drivers:
        st.subheader(f"Top Numeric Drivers for `{target}` (Spearman Association)")
        st.dataframe(report.key_drivers, use_container_width=True)

    st.caption(report.methodology_note)
    st.markdown("---")
    st.subheader("Ask a Question About Your Data")
    q = st.text_input("Example: 'What are the missing values?', 'How many rows?', 'Correlation between revenue and profit'")
    if st.button("Ask DATAMIND AI", type="primary") and q:
        ans = answer_question_over_data(q, df, prof)
        st.session_state["qa_history"].append((q, ans))

    for prev_q, prev_a in reversed(st.session_state.get("qa_history", [])[-5:]):
        st.markdown(f"**Q:** {prev_q}")
        st.markdown(prev_a)
        st.markdown("---")
