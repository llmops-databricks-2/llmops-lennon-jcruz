# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Create the live UC monitoring view over App traces and scorer feedback."""
# COMMAND ----------
# MAGIC %md
# MAGIC # Create the live monitoring view
# MAGIC
# MAGIC Lecture 6.2 adapted for the Model Risk Analyst App. Run after UC trace
# MAGIC tables exist and (ideally) after notebook 6.1 has written feedback.
# MAGIC Creating the view does **not** evaluate traces or call the App.

# COMMAND ----------

from databricks.sdk.runtime import dbutils
from loguru import logger
from pyspark.sql import SparkSession

from model_risk_agent.config import load_config

dbutils.widgets.text("env", "dev")
env = dbutils.widgets.get("env")

cfg = load_config("../project_config.yml", env=env)
app_name = f"agent-mra-lennon-jcruz-{env}"
spans = f"`{cfg.catalog}`.`{cfg.schema}`.`llmops_otel_spans`"
annotations = f"`{cfg.catalog}`.`{cfg.schema}`.`llmops_otel_annotations`"
view_name = f"`{cfg.catalog}`.`{cfg.schema}`.`mra_agent_monitoring_live`"

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------
# MAGIC %md
# MAGIC ## Live monitoring view
# MAGIC
# MAGIC One row per App trace (`deployment_name` = this App). Joins aggregated span
# MAGIC metrics to the latest non-deleted feedback for MRA scorers. `NULL` means no
# MAGIC assessment yet; scores are 1 for true/yes/Pass and 0 for false/no/Fail.
# MAGIC
# MAGIC LLM call counts use `gateway_chat` spans (this agent’s chat instrumentation).

# COMMAND ----------

spark.sql(
    f"""
    CREATE OR REPLACE VIEW {view_name} AS
    WITH app_traces AS (
        SELECT DISTINCT target_id AS trace_id
        FROM {annotations}
        WHERE target_type = 'TRACE' AND annotation_type = 'TAG'
          AND name = 'deployment_name'
          AND try_cast(value AS STRING) = '{app_name}'
          AND deleted_at IS NULL
    ),
    model_tags AS (
        SELECT trace_id, model_name FROM (
            SELECT target_id AS trace_id,
                   try_cast(value AS STRING) AS model_name,
                   ROW_NUMBER() OVER (
                       PARTITION BY target_id
                       ORDER BY updated_at DESC NULLS LAST, created_at DESC, annotation_id DESC
                   ) AS rn
            FROM {annotations}
            WHERE target_type = 'TRACE' AND annotation_type = 'TAG'
              AND name = 'model_name'
              AND deleted_at IS NULL
        ) WHERE rn = 1
    ),
    decision_tags AS (
        SELECT trace_id, decision FROM (
            SELECT target_id AS trace_id,
                   try_cast(value AS STRING) AS decision,
                   ROW_NUMBER() OVER (
                       PARTITION BY target_id
                       ORDER BY updated_at DESC NULLS LAST, created_at DESC, annotation_id DESC
                   ) AS rn
            FROM {annotations}
            WHERE target_type = 'TRACE' AND annotation_type = 'TAG'
              AND name = 'decision'
              AND deleted_at IS NULL
        ) WHERE rn = 1
    ),
    span_metrics AS (
        SELECT s.trace_id,
            MIN(s.time) AS request_time,
            (MAX(s.end_time_unix_nano) - MIN(s.start_time_unix_nano)) / 1000000000.0
                AS latency_seconds,
            COUNT(*) AS span_count,
            NULLIF(SUM(CASE WHEN s.name = 'gateway_chat' THEN 1 ELSE 0 END), 0)
                AS llm_call_count,
            SUM(CASE WHEN s.name = 'execute_tool' THEN 1 ELSE 0 END) AS tool_call_count,
            MAX(CASE WHEN s.status.code IN ('ERROR', 'STATUS_CODE_ERROR') THEN 1 ELSE 0 END)
                AS has_error,
            FIRST(s.service_name, true) AS service_name
        FROM {spans} s
        INNER JOIN app_traces a ON s.trace_id = a.trace_id
        GROUP BY s.trace_id
    ),
    ranked_feedback AS (
        SELECT target_id AS trace_id, name, try_cast(value AS STRING) AS score,
            ROW_NUMBER() OVER (
                PARTITION BY target_id, name
                ORDER BY updated_at DESC NULLS LAST, created_at DESC, annotation_id DESC
            ) AS rn
        FROM {annotations}
        WHERE target_type = 'TRACE' AND annotation_type = 'FEEDBACK'
          AND name IN (
              'decision_label_check',
              'report_structure_check',
              'decision_policy',
              'report_sections'
          )
          AND deleted_at IS NULL
          AND coalesce(try_cast(metadata:['mlflow.valid'] AS BOOLEAN), true)
    ),
    scores AS (
        SELECT trace_id,
            MAX(CASE WHEN name = 'decision_label_check' THEN
                CASE lower(score) WHEN 'true' THEN 1 WHEN 'pass' THEN 1 WHEN 'yes' THEN 1
                    WHEN 'false' THEN 0 WHEN 'fail' THEN 0 WHEN 'no' THEN 0 END END)
                AS decision_label_check,
            MAX(CASE WHEN name = 'report_structure_check' THEN
                CASE lower(score) WHEN 'true' THEN 1 WHEN 'pass' THEN 1 WHEN 'yes' THEN 1
                    WHEN 'false' THEN 0 WHEN 'fail' THEN 0 WHEN 'no' THEN 0 END END)
                AS report_structure_check,
            MAX(CASE WHEN name = 'decision_policy' THEN
                CASE lower(score) WHEN 'true' THEN 1 WHEN 'pass' THEN 1 WHEN 'yes' THEN 1
                    WHEN 'false' THEN 0 WHEN 'fail' THEN 0 WHEN 'no' THEN 0 END END)
                AS decision_policy,
            MAX(CASE WHEN name = 'report_sections' THEN
                CASE lower(score) WHEN 'true' THEN 1 WHEN 'pass' THEN 1 WHEN 'yes' THEN 1
                    WHEN 'false' THEN 0 WHEN 'fail' THEN 0 WHEN 'no' THEN 0 END END)
                AS report_sections
        FROM ranked_feedback
        WHERE rn = 1
        GROUP BY trace_id
    )
    SELECT
        s.*,
        m.model_name,
        d.decision AS tagged_decision,
        f.decision_label_check,
        f.report_structure_check,
        f.decision_policy,
        f.report_sections
    FROM span_metrics s
    LEFT JOIN scores f ON s.trace_id = f.trace_id
    LEFT JOIN model_tags m ON s.trace_id = m.trace_id
    LEFT JOIN decision_tags d ON s.trace_id = d.trace_id
    """
)
logger.info("Created live monitoring view: {} (app={})", view_name, app_name)
display(
    spark.sql(f"SELECT * FROM {view_name} ORDER BY request_time DESC LIMIT 20")
)
