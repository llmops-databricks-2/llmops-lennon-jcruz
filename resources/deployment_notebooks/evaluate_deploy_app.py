# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Evaluate the agent, grant App secret access, start, invoke, and stop the App."""
# COMMAND ----------
# MAGIC %md
# MAGIC # Evaluate + deploy App (CD gate)
# MAGIC
# MAGIC Lecture-shaped smoke for CD: run offline eval, grant the App-managed SPN
# MAGIC secret access, start/deploy the App, OAuth-invoke once, then **stop** so
# MAGIC course compute does not keep running.

# COMMAND ----------

import os
from io import BytesIO
from pathlib import Path

import mlflow
import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from databricks.sdk.service.apps import AppDeployment, ComputeState, EnvVar
from loguru import logger
from openai import OpenAI

from model_risk_agent.app_permissions import grant_app_secret_access
from model_risk_agent.config import load_config
from model_risk_agent.evaluation import evaluate_agent

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("source_code_path", "")
dbutils.widgets.text("cases_path", "../../eval/cases.yaml")
dbutils.widgets.text("max_tool_rounds", "3")
dbutils.widgets.text("model_deck_fixture", "../../fixtures/model_deck.md")

env = dbutils.widgets.get("env")
source_code_path = dbutils.widgets.get("source_code_path")
cases_path = dbutils.widgets.get("cases_path")
max_tool_rounds = int(dbutils.widgets.get("max_tool_rounds"))
model_deck_fixture = dbutils.widgets.get("model_deck_fixture")

cfg = load_config("../../project_config.yml", env=env)
app_name = f"agent-mra-lennon-jcruz-{env}"
model_doc_path = f"/Volumes/{cfg.catalog}/{cfg.schema}/{cfg.model_doc_volume}/tests/model_deck.md"


def _ensure_model_deck(workspace: WorkspaceClient, dest_path: str, fixture_path: str) -> None:
    """Upload the smoke model deck to the UC volume when missing."""
    try:
        workspace.files.download(dest_path)
        logger.info("model deck already on volume: {}", dest_path)
        return
    except Exception:  # noqa: BLE001 - missing object / path → seed from fixture
        logger.info("model deck missing; seeding from {}", fixture_path)

    source = Path(fixture_path)
    if not source.is_file():
        raise FileNotFoundError(f"model deck fixture not found: {source.resolve()}")
    workspace.files.upload(dest_path, BytesIO(source.read_bytes()), overwrite=True)
    logger.info("seeded model deck to {}", dest_path)


# COMMAND ----------
# Evaluate before starting the App (same gate as lecture5).
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
mlflow.set_experiment(cfg.experiment_path)
results = evaluate_agent(cfg, cases_path=cases_path, max_tool_rounds=max_tool_rounds)
logger.info("Evaluation metrics: {}", getattr(results, "metrics", None))

# COMMAND ----------
# Bundle deploy already created the App + its managed SPN.
w = WorkspaceClient()
app = w.apps.get(name=app_name)
principal = app.service_principal_client_id
if not principal:
    raise RuntimeError("App SPN is missing; deploy bundle resources before running this job")
grant_app_secret_access(w, cfg.catalog, cfg.schema, principal)
logger.info("Granted App secret access to principal={}", principal)

# COMMAND ----------

try:
    # deploy_and_wait needs running compute; start stopped compute first.
    if app.compute_status and app.compute_status.state == ComputeState.STOPPED:
        w.apps.start_and_wait(name=app_name)
    app = w.apps.get(name=app_name)
    if app.pending_deployment:
        w.apps.wait_get_deployment_app_succeeded(app_name=app_name, deployment_id=app.pending_deployment.deployment_id)
    w.apps.deploy_and_wait(
        app_name=app_name,
        app_deployment=AppDeployment(
            source_code_path=source_code_path,
            command=["uv", "run", "start-server"],
            env_vars=[EnvVar(name="ENV", value=env)],
        ),
    )
    app = w.apps.get(name=app_name)

    # OAuth token exchange (same pattern as notebooks/app-invoke-test.py).
    notebook_token = w.config.authenticate()["Authorization"].removeprefix("Bearer ")
    token_response = requests.post(
        f"{w.config.host.rstrip('/')}/oidc/v1/token",
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token": notebook_token,
            "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "scope": "all-apis",
            "audience": app.oauth2_app_client_id,
        },
        timeout=30,
    )
    token_response.raise_for_status()
    oauth_token = token_response.json()["access_token"]
    logger.info("App OAuth token valid for {} seconds", token_response.json().get("expires_in"))

    _ensure_model_deck(w, model_doc_path, model_deck_fixture)
    md = w.files.download(model_doc_path).contents.read().decode()
    client = OpenAI(api_key=oauth_token, base_url=app.url).with_options(timeout=900)
    response = client.responses.with_raw_response.create(
        model=f"apps/{app_name}",
        input=[
            {
                "role": "user",
                "content": "Assess this retail PD model briefly for SR 11-7 risks.",
            }
        ],
        extra_body={
            "custom_inputs": {
                "markdown": md,
                "model_name": "Give Me Some Credit retail PD",
                "max_tool_rounds": max_tool_rounds,
            }
        },
    )
    print(f"HTTP status: {response.status_code}")
    if response.status_code != 200:
        raise RuntimeError(f"Expected HTTP 200, got {response.status_code}")
    print(response.parse().output_text)
finally:
    # Stop to avoid ongoing course compute cost.
    app = w.apps.get(name=app_name)
    if app.compute_status and app.compute_status.state != ComputeState.STOPPED:
        w.apps.stop_and_wait(name=app_name)
        logger.info("Stopped App: {}", app_name)
