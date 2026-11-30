# Databricks notebook source
# ruff: noqa: ERA001
# Databricks MAGIC comments are executable notebook cells.
"""Generate App traces for monitoring by invoking the deployed MRA App."""
# COMMAND ----------
# MAGIC %md
# MAGIC # Generate App traces for monitoring
# MAGIC
# MAGIC Send example model-risk questions to the deployed App across one or more
# MAGIC model decks. Each request creates a production MLflow trace when tracing
# MAGIC is enabled. Run deliberately: App calls consume model and compute.
# MAGIC **Start the App first; stop it when done.**
# MAGIC
# MAGIC Decks on the model-doc volume (`tests/`):
# MAGIC - `model_deck.md` — Give Me Some Credit retail PD (credit risk)
# MAGIC - `inkling_2_mini_model_card.md` — Hugging Face Inkling 2 Mini (multimodal LLM)

# COMMAND ----------

from uuid import uuid4

import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils
from openai import OpenAI

from model_risk_agent.config import load_config

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("request_count", "5")
dbutils.widgets.text("max_tool_rounds", "3")

env = dbutils.widgets.get("env")
request_count = int(dbutils.widgets.get("request_count"))
max_tool_rounds = int(dbutils.widgets.get("max_tool_rounds"))

cfg = load_config("../project_config.yml", env=env)
app_name = f"agent-mra-lennon-jcruz-{env}"
volume_tests = f"/Volumes/{cfg.catalog}/{cfg.schema}/{cfg.model_doc_volume}/tests"

# Use cases: credit PD (baseline) + a non-credit foundation model card.
cases = [
    {
        "model_name": "Give Me Some Credit retail PD",
        "doc_path": f"{volume_tests}/model_deck.md",
        "questions": [
            "Assess this retail PD model briefly for SR 11-7 risks.",
            "Focus on conceptual soundness: what documentation gaps matter most?",
            "What monitoring and outcomes-analysis gaps should a reviewer flag?",
            "Summarize data quality and sample-representativeness concerns.",
            "Which SR 11-7 findings support a challenge or deny recommendation?",
        ],
    },
    {
        "model_name": "Inkling 2 Mini",
        "doc_path": f"{volume_tests}/inkling_2_mini_model_card.md",
        "questions": [
            (
                "This is a multimodal foundation model (not a credit scorecard). "
                "Assess the model card for model-risk gaps a bank reviewer might still care about "
                "(intended use, limitations, evaluation evidence, safety)."
            ),
            (
                "How well does this documentation support conceptual soundness and "
                "independent review for an LLM used inside a regulated firm?"
            ),
            (
                "What monitoring, incident response, and acceptable-use controls would you "
                "require before allowing developers to call this model in production?"
            ),
            (
                "Identify out-of-scope uses and documentation gaps that would support "
                "challenge or deny under a conservative model-risk policy."
            ),
            (
                "Give a short decision (approve/challenge/deny) for deploying Inkling 2 Mini "
                "as a general developer API, with the top three risks."
            ),
        ],
    },
]

w = WorkspaceClient()
app = w.apps.get(name=app_name)
if not app.url or not app.oauth2_app_client_id:
    raise ValueError("Deploy and start the App before running this notebook")

for case in cases:
    case["markdown"] = w.files.download(case["doc_path"]).contents.read().decode()
    print(f"loaded {case['model_name']}: path={case['doc_path']} chars={len(case['markdown'])}")

print("app:", app.name, app.url)
print("compute:", app.compute_status.state if app.compute_status else None)

# COMMAND ----------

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
client = OpenAI(
    api_key=token_response.json()["access_token"],
    base_url=app.url,
).with_options(timeout=900)

# COMMAND ----------

# Round-robin across cases so a small request_count still hits both decks.
invocations: list[dict] = []
max_q = max(len(case["questions"]) for case in cases)
for q_i in range(max_q):
    for case in cases:
        if q_i < len(case["questions"]):
            invocations.append(
                {
                    "model_name": case["model_name"],
                    "markdown": case["markdown"],
                    "question": case["questions"][q_i],
                }
            )

if not 1 <= request_count <= len(invocations):
    raise ValueError(f"request_count must be between 1 and {len(invocations)}")

selected = invocations[:request_count]
print(f"running {len(selected)} invoke(s); mix={[s['model_name'] for s in selected]}")

for index, item in enumerate(selected, start=1):
    response = client.responses.create(
        model=f"apps/{app_name}",
        input=[{"role": "user", "content": item["question"]}],
        extra_body={
            "custom_inputs": {
                "markdown": item["markdown"],
                "model_name": item["model_name"],
                "max_tool_rounds": max_tool_rounds,
                # No session_id: avoids Lakebase memory owner errors for smoke traffic.
                "run_id": f"monitoring-{uuid4().hex}",
            }
        },
    )
    print(f"[{index}/{request_count}] model={item['model_name']} response_id={response.id}")
    preview = (response.output_text or "")[:240].replace("\n", " ")
    print(f"  preview: {preview}...")
