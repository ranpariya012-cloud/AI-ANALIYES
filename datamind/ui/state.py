"""Per-session isolated state management to prevent cross-user data leakage."""

from __future__ import annotations

import streamlit as st

from datamind.core.project import ProjectWorkspace
from datamind.profiling.profiler import DatasetProfile, profile_dataset
from datamind.statistics.engine import StatisticalTestResult


def init_session_state() -> None:
    """Initialize isolated session-level state keys."""
    if "workspace" not in st.session_state:
        st.session_state["workspace"] = ProjectWorkspace(name="My Analytics Project")
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "dark"
    if "stat_history" not in st.session_state:
        st.session_state["stat_history"] = []
    if "ml_history" not in st.session_state:
        st.session_state["ml_history"] = []
    if "custom_dashboard" not in st.session_state:
        st.session_state["custom_dashboard"] = None
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []


def get_workspace() -> ProjectWorkspace:
    init_session_state()
    return st.session_state["workspace"]


def set_workspace(ws: ProjectWorkspace) -> None:
    st.session_state["workspace"] = ws
    st.session_state["stat_history"] = []
    st.session_state["ml_history"] = []
    st.session_state["custom_dashboard"] = None


def get_theme_mode() -> str:
    init_session_state()
    return st.session_state["theme_mode"]


def get_active_profile() -> DatasetProfile | None:
    ws = get_workspace()
    entry = ws.get_active_dataset()
    if entry is None:
        return None
    return profile_dataset(entry.working_df)


def add_stat_result(res: StatisticalTestResult) -> None:
    init_session_state()
    st.session_state["stat_history"].append(res)


def add_ml_summary(task: str, model_name: str, metrics: dict) -> None:
    init_session_state()
    st.session_state["ml_history"].append({"task": task, "model_name": model_name, "metrics": metrics})
