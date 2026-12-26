"""Project workspace, immutable dataset snapshots, undo history, and persistence."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from datamind.config import settings
from datamind.core.security import sanitize_filename
from datamind.logging_config import AuditEvent, ensure_dir, get_logger

logger = get_logger(__name__)


@dataclass
class DatasetEntry:
    """Holds immutable original data alongside reversible working data."""

    name: str
    original_df: pd.DataFrame
    working_df: pd.DataFrame
    source_type: str = "upload"
    source_detail: str = ""
    history: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    cleaning_steps: list[dict[str, Any]] = field(default_factory=list)
    transform_steps: list[dict[str, Any]] = field(default_factory=list)

    def push_version(self, label: str, new_df: pd.DataFrame, max_history: int = 15) -> None:
        """Save current working_df to undo stack and update working_df."""
        self.history.append((label, self.working_df.copy()))
        if len(self.history) > max_history:
            self.history.pop(0)
        self.working_df = new_df.copy()

    def undo(self) -> str | None:
        """Revert working_df to the previous snapshot."""
        if not self.history:
            return None
        label, prev_df = self.history.pop()
        self.working_df = prev_df
        return label

    def reset_to_original(self) -> None:
        """Restore working_df from the immutable original_df."""
        self.history.append(("Before reset to original", self.working_df.copy()))
        self.working_df = self.original_df.copy()
        self.cleaning_steps.clear()
        self.transform_steps.clear()


class ProjectWorkspace:
    """Manages datasets, saved queries, dashboards, and audit trail for a project."""

    def __init__(self, name: str = "Default Project", project_id: str | None = None) -> None:
        self.project_id: str = project_id or f"proj_{uuid.uuid4().hex[:10]}"
        self.name: str = name
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.updated_at: str = self.created_at
        self.datasets: dict[str, DatasetEntry] = {}
        self.active_dataset_name: str | None = None
        self.saved_queries: list[dict[str, str]] = []
        self.dashboards: list[dict[str, Any]] = []
        self.audit_log: list[AuditEvent] = []

    def add_dataset(
        self,
        name: str,
        df: pd.DataFrame,
        source_type: str = "upload",
        source_detail: str = "",
    ) -> DatasetEntry:
        """Register a new dataset with an immutable original snapshot."""
        clean_name = sanitize_filename(name)
        entry = DatasetEntry(
            name=clean_name,
            original_df=df.copy(),
            working_df=df.copy(),
            source_type=source_type,
            source_detail=source_detail,
        )
        self.datasets[clean_name] = entry
        self.active_dataset_name = clean_name
        self.log_event(
            action="dataset_loaded",
            dataset_name=clean_name,
            details={"rows": len(df), "cols": len(df.columns), "source": source_type},
        )
        return entry

    def get_active_dataset(self) -> DatasetEntry | None:
        """Return the currently active DatasetEntry or None."""
        if self.active_dataset_name and self.active_dataset_name in self.datasets:
            return self.datasets[self.active_dataset_name]
        return None

    def log_event(self, action: str, dataset_name: str, details: dict[str, Any] | None = None) -> None:
        """Append an audit event and update timestamp."""
        self.updated_at = datetime.now(timezone.utc).isoformat()
        self.audit_log.append(
            AuditEvent(action=action, dataset_name=dataset_name, details=details or {})
        )

    def save_to_disk(self, base_dir: Path | None = None) -> Path:
        """Persist project metadata, datasets (Parquet), and audit log to disk."""
        root = ensure_dir((base_dir or settings.workspace_dir) / self.project_id)
        ds_dir = ensure_dir(root / "datasets")

        ds_meta: dict[str, Any] = {}
        for name, entry in self.datasets.items():
            safe = sanitize_filename(name)
            orig_path = ds_dir / f"{safe}_original.parquet"
            work_path = ds_dir / f"{safe}_working.parquet"
            entry.original_df.to_parquet(orig_path, index=False)
            entry.working_df.to_parquet(work_path, index=False)
            ds_meta[name] = {
                "source_type": entry.source_type,
                "source_detail": entry.source_detail,
                "row_count": len(entry.working_df),
                "col_count": len(entry.working_df.columns),
                "cleaning_steps": entry.cleaning_steps,
                "transform_steps": entry.transform_steps,
            }

        meta = {
            "project_id": self.project_id,
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "active_dataset_name": self.active_dataset_name,
            "datasets": ds_meta,
            "saved_queries": self.saved_queries,
            "dashboards": self.dashboards,
        }
        (root / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        with (root / "audit_log.jsonl").open("w", encoding="utf-8") as fh:
            for ev in self.audit_log:
                fh.write(ev.model_dump_json() + "\n")

        logger.info("Saved project %s to %s", self.project_id, root)
        return root

    @classmethod
    def load_from_disk(cls, project_dir: Path) -> "ProjectWorkspace":
        """Restore a ProjectWorkspace from disk."""
        meta_path = project_dir / "project.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing project.json in {project_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ws = cls(name=meta["name"], project_id=meta["project_id"])
        ws.created_at = meta.get("created_at", ws.created_at)
        ws.updated_at = meta.get("updated_at", ws.updated_at)
        ws.active_dataset_name = meta.get("active_dataset_name")
        ws.saved_queries = meta.get("saved_queries", [])
        ws.dashboards = meta.get("dashboards", [])

        ds_dir = project_dir / "datasets"
        for name, ds_info in meta.get("datasets", {}).items():
            safe = sanitize_filename(name)
            orig_df = pd.read_parquet(ds_dir / f"{safe}_original.parquet")
            work_df = pd.read_parquet(ds_dir / f"{safe}_working.parquet")
            ws.datasets[name] = DatasetEntry(
                name=name,
                original_df=orig_df,
                working_df=work_df,
                source_type=ds_info.get("source_type", "upload"),
                source_detail=ds_info.get("source_detail", ""),
                cleaning_steps=ds_info.get("cleaning_steps", []),
                transform_steps=ds_info.get("transform_steps", []),
            )

        audit_path = project_dir / "audit_log.jsonl"
        if audit_path.exists():
            for line in audit_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    ws.audit_log.append(AuditEvent.model_validate_json(line))

        return ws
