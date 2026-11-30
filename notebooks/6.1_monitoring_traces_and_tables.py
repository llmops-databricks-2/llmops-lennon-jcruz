# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Evaluate production App traces and write scorer feedback onto the originals."""
# COMMAND ----------
# MAGIC %md
# MAGIC # Evaluate production traces in Unity Catalog
# MAGIC
# MAGIC Lecture 6.1 adapted for the Model Risk Analyst App. Selects successful App
# MAGIC traces missing code-check feedback, scores a sample with LLM Guidelines,
# MAGIC then runs deterministic code scorers on the full batch. MLflow writes
# MAGIC feedback onto the **original** traces. This notebook does **not** call the App.

# COMMAND ----------

import os

import mlflow
from databricks.sdk.runtime import dbutils
from loguru import logger
from pyspark.sql import SparkSession

from model_risk_agent.config import load_config
from model_risk_agent.evaluation import (
    decision_label_check,
    decision_policy_guideline,
    report_sections_guideline,
    report_structure_check,
)

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("llm_sample_rate", "0.1")

env = dbutils.widgets.get("env")
llm_sample_rate = float(dbutils.widgets.get("llm_sample_rate"))
if not 0 <= llm_sample_rate <= 1:
    raise ValueError("llm_sample_rate must be between 0 and 1")

cfg = load_config("../project_config.yml", env=env)
app_name = f"agent-mra-lennon-jcruz-{env}"

os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(cfg.experiment_path)

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------
# MAGIC %md
# MAGIC ## Evaluate existing traces
# MAGIC
# MAGIC Select successful App traces (root spans) tagged with our
# MAGIC `deployment_name` that are missing valid `decision_label_check` feedback.
# MAGIC A stable trace-ID hash picks the LLM sample. Evaluate Guidelines on the
# MAGIC sample first, then code scorers on the full batch.

# COMMAND ----------

spans = f"`{cfg.catalog}`.`{cfg.schema}`.`llmops_otel_spans`"
annotations = f"`{cfg.catalog}`.`{cfg.schema}`.`llmops_otel_annotations`"
# Gate on the cheap code scorer name (same pattern as lecture word_count_check).
code_scorer_name = decision_label_check.name

candidates = spark.sql(
    f"""
    SELECT root.trace_id,
           pmod(xxhash64(root.trace_id), 10000) < :sample_threshold AS llm_sample
    FROM {spans} root
    WHERE root.parent_span_id IS NULL
      AND root.status.code IN ('OK', 'STATUS_CODE_OK')
      AND EXISTS (
          SELECT 1 FROM {annotations} tag
          WHERE tag.target_type = 'TRACE' AND tag.target_id = root.trace_id
            AND tag.annotation_type = 'TAG' AND tag.name = 'deployment_name'
            AND try_cast(tag.value AS STRING) = :app_name AND tag.deleted_at IS NULL
      )
      AND NOT EXISTS (
          SELECT 1 FROM {annotations} feedback
          WHERE feedback.target_type = 'TRACE' AND feedback.target_id = root.trace_id
            AND feedback.annotation_type = 'FEEDBACK' AND feedback.name = :scorer_name
            AND feedback.deleted_at IS NULL AND feedback.value IS NOT NULL
            AND coalesce(try_cast(feedback.metadata:['mlflow.valid'] AS BOOLEAN), true)
      )
    ORDER BY root.time ASC, root.trace_id ASC
    """,
    args={
        "app_name": app_name,
        "scorer_name": code_scorer_name,
        "sample_threshold": int(llm_sample_rate * 10000),
    },
).collect()

# UC tables store bare hex IDs; get_trace needs the experiment location prefix.
trace_location = f"{cfg.catalog}.{cfg.schema}.llmops"


def _qualify_trace_id(trace_id: str) -> str:
    """Qualify a UC span trace_id for ``mlflow.get_trace``."""
    if str(trace_id).startswith("trace:"):
        return str(trace_id)
    return f"trace:/{trace_location}/{trace_id}"


if candidates:
    traces = []
    kept_rows = []
    for row in candidates:
        qualified = _qualify_trace_id(row.trace_id)
        trace = mlflow.get_trace(qualified)
        if trace is None:
            logger.warning("skip missing trace_id={} qualified={}", row.trace_id, qualified)
            continue
        traces.append(trace)
        kept_rows.append(row)
    if not traces:
        raise RuntimeError("Could not load any selected traces")
    sampled_traces = [
        trace for row, trace in zip(kept_rows, traces, strict=True) if row.llm_sample
    ]
    logger.info(
        "candidates={} llm_sample={} app={} gate_scorer={}",
        len(traces),
        len(sampled_traces),
        app_name,
        code_scorer_name,
    )
    if sampled_traces:
        # Tier 2: LLM judges on a sample (cost control).
        result = mlflow.genai.evaluate(
            data=sampled_traces,
            scorers=[decision_policy_guideline, report_sections_guideline],
        )
        logger.info("LLM evaluation metrics: {}", result.metrics)
    # Tier 1: code checks on every selected trace.
    result = mlflow.genai.evaluate(
        data=traces,
        scorers=[decision_label_check, report_structure_check],
    )
    logger.info("Code evaluation metrics: {}", result.metrics)
else:
    logger.info(
        "No App traces awaiting {} feedback for app={}",
        code_scorer_name,
        app_name,
    )
