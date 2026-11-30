"""Persist per-run assessment reports as Markdown on a Unity Catalog volume."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from databricks.sdk import WorkspaceClient

from model_risk_agent.config import ProjectConfig
from model_risk_agent.model_doc_store import ModelDocStore


@dataclass(frozen=True)
class PersistedAssessment:
    """Result of writing one assessment report to the volume."""

    run_id: str
    model_name: str
    decision: str | None
    markdown_path: str
    assessments_dir: str
    deck_path: str | None


class AssessmentStore:
    """Persist assessment report Markdown on a UC volume (audit artifact).

    Layout mirrors ``ModelDocStore`` decks::

        {volume_root}/assessments/{safe_model}_{run_id}.md

    Files may include a short YAML front matter (run_id, model_name, decision,
    created_at, deck_path) so the artifact is self-describing without Lakebase.
    """

    def __init__(self, config: ProjectConfig, *, volume_root: str | None = None) -> None:
        self.config = config
        self.volume_root = volume_root or (f"/Volumes/{config.catalog}/{config.schema}/{config.model_doc_volume}")

    @property
    def assessments_dir(self) -> Path:
        """Directory that holds per-run assessment Markdown files."""
        return Path(self.volume_root) / "assessments"

    @staticmethod
    def _use_files_api() -> bool:
        """Databricks Apps often lack a local /Volumes FUSE mount; use the Files API there."""
        return bool(os.getenv("DATABRICKS_APP_NAME"))

    def artifact_path(self, model_name: str, run_id: str) -> Path:
        """Build ``.../assessments/{safe_model}_{run_id}.md``."""
        ModelDocStore._validate_run_id(run_id)
        safe_model = ModelDocStore._safe_model_name(model_name)
        return self.assessments_dir / f"{safe_model}_{run_id}.md"

    def persist(
        self,
        run_id: str,
        report: str,
        *,
        model_name: str,
        decision: str | None = None,
        deck_path: str | None = None,
        created_at: datetime | None = None,
    ) -> PersistedAssessment:
        """Write an assessment report Markdown and return the volume path.

        Args:
            run_id: Assessment id (same as the deck artifact).
            report: Full assessment report Markdown body.
            model_name: Display or safe model name used in the path.
            decision: Parsed decision label when known.
            deck_path: Optional path to the input deck on the same volume.
            created_at: Timestamp for front matter; defaults to UTC now.

        Returns:
            Metadata for the written assessment file.

        """
        text = (report or "").strip()
        if not text:
            raise ValueError("assessment report Markdown is required")
        if not (model_name or "").strip():
            raise ValueError("model_name is required")
        if text.startswith("/Volumes/") or text.startswith("dbfs:"):
            raise ValueError("report looks like a path; pass report Markdown content")

        safe_model = ModelDocStore._safe_model_name(model_name)
        md_path = self.artifact_path(model_name, run_id)
        stamped = created_at or datetime.now(UTC)
        body = self._with_front_matter(
            report=text,
            run_id=run_id,
            model_name=safe_model,
            decision=decision,
            deck_path=deck_path,
            created_at=stamped,
        )

        if self._use_files_api():
            workspace = WorkspaceClient()
            workspace.files.upload(str(md_path), BytesIO(body.encode("utf-8")), overwrite=True)
        else:
            self.assessments_dir.mkdir(parents=True, exist_ok=True)
            md_path.write_text(body, encoding="utf-8")

        return PersistedAssessment(
            run_id=run_id,
            model_name=safe_model,
            decision=decision,
            markdown_path=str(md_path),
            assessments_dir=str(self.assessments_dir),
            deck_path=deck_path,
        )

    def read_markdown(self, model_name: str, run_id: str) -> str:
        """Read a previously persisted assessment report (including front matter)."""
        path = self.artifact_path(model_name, run_id)
        if self._use_files_api():
            workspace = WorkspaceClient()
            try:
                return workspace.files.download(str(path)).contents.read().decode("utf-8")
            except Exception as exc:  # noqa: BLE001 - map SDK miss to FileNotFoundError
                raise FileNotFoundError(f"No assessment report at {path}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"No assessment report at {path}")
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _with_front_matter(
        *,
        report: str,
        run_id: str,
        model_name: str,
        decision: str | None,
        deck_path: str | None,
        created_at: datetime,
    ) -> str:
        """Prefix the report with a small YAML front matter block."""
        if report.lstrip().startswith("---"):
            return report
        lines = [
            "---",
            f"run_id: {run_id}",
            f"model_name: {model_name}",
            f"decision: {decision or ''}",
            f"created_at: {created_at.astimezone(UTC).isoformat()}",
            f"deck_path: {deck_path or ''}",
            "---",
            "",
            report,
        ]
        return "\n".join(lines)
