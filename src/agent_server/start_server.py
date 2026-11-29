"""Start the MLflow AgentServer used by the Model Risk Analyst Databricks App."""

# Initialize credentials before importing MLflow;
from mlflow.genai.agent_server import AgentServer, setup_mlflow_git_based_version_tracking

import agent_server.agent  # noqa: F401 - configures credentials and registers handlers
from agent_server.http_metrics import configure_http_metrics

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)
app = agent_server.app
metrics_provider = configure_http_metrics(app)
setup_mlflow_git_based_version_tracking()


def main() -> None:
    """Run the AgentServer process for Databricks Apps."""
    agent_server.run(app_import_string="agent_server.start_server:app")
