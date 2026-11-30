# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Run assess once, then prove volume + Lakebase assessment retrieval."""
# COMMAND ----------
# MAGIC %md
# MAGIC # Assessment persist smoke
# MAGIC
# MAGIC Runs ``assess()``, then checks:
# MAGIC 1. Report Markdown on the UC volume (`AssessmentStore`)
# MAGIC 2. Lakebase index row by ``run_id`` (`AssessmentIndex.get`)
# MAGIC 3. Latest row for the model (`AssessmentIndex.latest`)

# COMMAND ----------

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from databricks.sdk.runtime import dbutils
from loguru import logger

from model_risk_agent.agent import assess
from model_risk_agent.assessment_index import AssessmentIndex
from model_risk_agent.assessment_store import AssessmentStore
from model_risk_agent.config import load_config
from model_risk_agent.model_doc_store import ModelDocStore

dbutils.widgets.text("env", "dev")
dbutils.widgets.text(
    "model_doc_path",
    "/Volumes/llmops_dev/lennon_jcruz/mra_model_docs/tests/model_deck.md",
)
dbutils.widgets.text("model_name", "Give Me Some Credit retail PD")
dbutils.widgets.text("max_tool_rounds", "3")

env = dbutils.widgets.get("env")
model_doc_path = dbutils.widgets.get("model_doc_path")
model_name = dbutils.widgets.get("model_name")
max_tool_rounds = int(dbutils.widgets.get("max_tool_rounds"))

cfg = load_config("../../project_config.yml", env=env)
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
safe_model = ModelDocStore._safe_model_name(model_name)
logger.info(
    "config loaded schema={} lakebase={} deck={} model={}",
    cfg.full_schema_name,
    cfg.lakebase_project_id,
    model_doc_path,
    safe_model,
)

# COMMAND ----------

markdown = Path(model_doc_path).read_text(encoding="utf-8")
session_id = f"job-assess-persist-{uuid4().hex[:10]}"
started = datetime.now(UTC)

result = assess(
    cfg,
    markdown,
    model_name=model_name,
    max_tool_rounds=max_tool_rounds,
    session_id=session_id,
)

logger.info("decision={}", result.decision)
logger.info("run_id={}", result.run_id)
logger.info("deck_path={}", result.markdown_path)
logger.info("report_path={}", result.report_path)
logger.info("report_chars={}", len(result.report or ""))

if not result.report_path:
    raise RuntimeError("assess() did not return report_path")

# COMMAND ----------

store = AssessmentStore(cfg)
from_volume = store.read_markdown(safe_model, result.run_id)
if result.run_id not in from_volume:
    raise RuntimeError("volume report missing run_id front matter")
if "decision:" not in from_volume.split("---", 2)[1]:
    raise RuntimeError("volume report missing decision front matter")
logger.info("volume_ok path={} chars={}", result.report_path, len(from_volume))

index = AssessmentIndex(cfg.lakebase_project_id)
index.ensure_schema()

by_id = index.get(result.run_id)
if by_id is None:
    raise RuntimeError(f"index missing run_id={result.run_id}")
if by_id.report_path != result.report_path:
    raise RuntimeError(f"index report_path mismatch: {by_id.report_path} != {result.report_path}")
logger.info(
    "get_ok run_id={} decision={} created_at={}",
    by_id.run_id,
    by_id.decision,
    by_id.created_at,
)

latest = index.latest(safe_model, since=started.date())
if latest is None:
    raise RuntimeError(f"latest missing for model={safe_model}")
if latest.run_id != result.run_id:
    raise RuntimeError(f"latest run_id mismatch: {latest.run_id} != {result.run_id}")
logger.info(
    "latest_ok model={} run_id={} decision={}",
    latest.model_name,
    latest.run_id,
    latest.decision,
)

dbutils.notebook.exit(
    f"ok run_id={result.run_id} decision={result.decision} report_path={result.report_path}"
)
