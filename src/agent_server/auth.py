"""Set agent credentials before importing MLflow or initializing agent clients."""

from __future__ import annotations

import os

from databricks.sdk import WorkspaceClient

from model_risk_agent.config import ProjectConfig


def setup_auth(cfg: ProjectConfig) -> None:
    """Read SPN credentials from UC secrets and configure the agent environment.

    The App starts as its managed service principal. That identity only needs
    READ SECRET on these two UC secrets. After this runs, SDK and MLflow clients
    authenticate as the existing agent SPN (the one in the secrets).
    """
    workspace = WorkspaceClient()

    os.environ["DATABRICKS_CLIENT_ID"] = workspace.secrets_uc.get_secret(
        full_name=f"{cfg.catalog}.{cfg.schema}.databricks_client_id",
        include_value=True,
    ).effective_value
    os.environ["DATABRICKS_CLIENT_SECRET"] = workspace.secrets_uc.get_secret(
        full_name=f"{cfg.catalog}.{cfg.schema}.databricks_client_secret",
        include_value=True,
    ).effective_value
    os.environ["DATABRICKS_HOST"] = workspace.config.host
