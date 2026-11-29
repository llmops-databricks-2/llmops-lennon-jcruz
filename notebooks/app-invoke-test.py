# Databricks notebook source
# MAGIC %pip install openai

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import requests
from databricks.sdk import WorkspaceClient
from openai import OpenAI
APP = "agent-mra-lennon-jcruz-dev"
DECK = "/Volumes/llmops_dev/lennon_jcruz/mra_model_docs/tests/model_deck.md"
w = WorkspaceClient()  # notebook identity — no profile=
app = w.apps.get(APP)
md = w.files.download(DECK).contents.read().decode()
print("caller:", w.current_user.me().user_name)
print("app:", app.name, app.url)
print("compute:", app.compute_status.state if app.compute_status else None)

# COMMAND ----------

# OAuth token exchange (lecture 5.1)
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
print("exchange_http:", token_response.status_code)
token_response.raise_for_status()
oauth_token = token_response.json()["access_token"]
print("expires_in:", token_response.json().get("expires_in"))

# COMMAND ----------

# invoke (no session_id)
client = OpenAI(api_key=oauth_token, base_url=app.url).with_options(timeout=900)
raw = client.responses.with_raw_response.create(
    model=f"apps/{APP}",
    input=[{"role": "user", "content": "Assess this retail PD model briefly for SR 11-7 risks."}],
    extra_body={
        "custom_inputs": {
            "markdown": md,
            "model_name": "Give Me Some Credit retail PD",
            "max_tool_rounds": 3,
        }
    },
)
print("HTTP", raw.status_code)
print(raw.parse().output_text[:3000])

# COMMAND ----------


