"""Lakebase index of assessment runs (metadata + volume paths)."""

from __future__ import annotations

import os
import urllib.parse
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import psycopg
from databricks.sdk import WorkspaceClient
from loguru import logger


@dataclass(frozen=True)
class AssessmentRecord:
    """One indexed assessment row (volume paths + query fields)."""

    run_id: str
    model_name: str
    decision: str | None
    report_path: str
    deck_path: str | None
    session_id: str | None
    git_sha: str | None
    deployment_name: str | None
    created_at: datetime | None


class AssessmentIndex:
    """Queryable Lakebase index for assessment artifacts on the UC volume.

    Stores metadata and paths only; report Markdown lives in ``AssessmentStore``.
    Connection pattern matches ``LakebaseMemory``.
    """

    def __init__(
        self,
        project_id: str,
        *,
        workspace: WorkspaceClient | None = None,
        table_name: str = "mra_assessments",
    ) -> None:
        """Create an index helper for one Lakebase project.

        Args:
            project_id: Lakebase project id from project config.
            workspace: Optional workspace client; created if omitted.
            table_name: Postgres table that stores assessment rows.

        """
        self.project_id = project_id
        self.workspace = workspace or WorkspaceClient()
        self.table_name = table_name

    def _conn_string(self) -> str:
        w = self.workspace
        pg = w.postgres
        project_name = f"projects/{self.project_id}"
        branch = next(iter(pg.list_branches(parent=project_name)))
        endpoint = next(iter(pg.list_endpoints(parent=branch.name)))
        host = endpoint.status.hosts.host
        cred = pg.generate_database_credential(endpoint=endpoint.name)
        user = urllib.parse.quote_plus(os.environ.get("DATABRICKS_CLIENT_ID") or w.current_user.me().user_name)
        return f"postgresql://{user}:{cred.token}@{host}:5432/databricks_postgres?sslmode=require"

    def connection(self) -> psycopg.Connection:
        """Open a Lakebase connection with a short-lived credential."""
        return psycopg.connect(self._conn_string())

    def ensure_schema(self) -> None:
        """Create the assessments table and lookup index if missing."""
        with self.connection() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    run_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    decision TEXT,
                    report_path TEXT NOT NULL,
                    deck_path TEXT,
                    session_id TEXT,
                    git_sha TEXT,
                    deployment_name TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self.table_name}_model_created
                ON {self.table_name}(model_name, created_at DESC)
                """
            )
        logger.info("assessment index table ready table={}", self.table_name)

    def save(
        self,
        *,
        run_id: str,
        model_name: str,
        report_path: str,
        decision: str | None = None,
        deck_path: str | None = None,
        session_id: str | None = None,
        git_sha: str | None = None,
        deployment_name: str | None = None,
        created_at: datetime | None = None,
    ) -> AssessmentRecord:
        """Insert or replace one assessment row.

        Args:
            run_id: Assessment id (primary key).
            model_name: Safe/display model name used for latest lookups.
            report_path: UC volume path to the assessment Markdown.
            decision: Parsed decision label when known.
            deck_path: Optional path to the input deck Markdown.
            session_id: Optional Lakebase chat session id.
            git_sha: Optional deploy provenance.
            deployment_name: Optional App/serving name.
            created_at: Optional timestamp; DB default when omitted.

        Returns:
            The saved record (``created_at`` reloaded from the row).

        """
        if not (run_id or "").strip():
            raise ValueError("run_id is required")
        if not (model_name or "").strip():
            raise ValueError("model_name is required")
        if not (report_path or "").strip():
            raise ValueError("report_path is required")

        with self.connection() as conn:
            conn.execute(
                f"""
                INSERT INTO {self.table_name} (
                    run_id, model_name, decision, report_path, deck_path,
                    session_id, git_sha, deployment_name, created_at
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, COALESCE(%s, CURRENT_TIMESTAMP)
                )
                ON CONFLICT (run_id) DO UPDATE SET
                    model_name = EXCLUDED.model_name,
                    decision = EXCLUDED.decision,
                    report_path = EXCLUDED.report_path,
                    deck_path = EXCLUDED.deck_path,
                    session_id = EXCLUDED.session_id,
                    git_sha = EXCLUDED.git_sha,
                    deployment_name = EXCLUDED.deployment_name,
                    created_at = EXCLUDED.created_at
                """,
                (
                    run_id,
                    model_name,
                    decision,
                    report_path,
                    deck_path,
                    session_id,
                    git_sha,
                    deployment_name,
                    created_at,
                ),
            )
            row = conn.execute(
                f"""
                SELECT run_id, model_name, decision, report_path, deck_path,
                       session_id, git_sha, deployment_name, created_at
                FROM {self.table_name}
                WHERE run_id = %s
                """,
                (run_id,),
            ).fetchone()

        record = self._row_to_record(row)
        logger.info(
            "assessment index save run_id={} model_name={} decision={}",
            record.run_id,
            record.model_name,
            record.decision,
        )
        return record

    def get(self, run_id: str) -> AssessmentRecord | None:
        """Load one assessment by run id, or ``None`` if missing."""
        if not (run_id or "").strip():
            raise ValueError("run_id is required")
        with self.connection() as conn:
            row = conn.execute(
                f"""
                SELECT run_id, model_name, decision, report_path, deck_path,
                       session_id, git_sha, deployment_name, created_at
                FROM {self.table_name}
                WHERE run_id = %s
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def latest(
        self,
        model_name: str,
        *,
        since: date | datetime | None = None,
    ) -> AssessmentRecord | None:
        """Return the newest assessment for a model, optionally on/after ``since``.

        Args:
            model_name: Model name as stored in the index (safe name from volume).
            since: When set, only rows with ``created_at >= since`` (date → start of day UTC).

        Returns:
            Latest matching row, or ``None``.

        """
        if not (model_name or "").strip():
            raise ValueError("model_name is required")

        lower: datetime | date | None = since
        sql = f"""
            SELECT run_id, model_name, decision, report_path, deck_path,
                   session_id, git_sha, deployment_name, created_at
            FROM {self.table_name}
            WHERE model_name = %s
        """
        params: list[Any] = [model_name]
        if lower is not None:
            sql += " AND created_at >= %s"
            params.append(lower)
        sql += " ORDER BY created_at DESC LIMIT 1"

        with self.connection() as conn:
            row = conn.execute(sql, params).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    @staticmethod
    def _row_to_record(row: tuple[Any, ...] | None) -> AssessmentRecord:
        if row is None:
            raise ValueError("expected assessment row")
        (
            run_id,
            model_name,
            decision,
            report_path,
            deck_path,
            session_id,
            git_sha,
            deployment_name,
            created_at,
        ) = row
        return AssessmentRecord(
            run_id=run_id,
            model_name=model_name,
            decision=decision,
            report_path=report_path,
            deck_path=deck_path,
            session_id=session_id,
            git_sha=git_sha,
            deployment_name=deployment_name,
            created_at=created_at,
        )
