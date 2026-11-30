"""MLflow AgentServer handlers for the Model Risk Analyst Databricks App."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from uuid import uuid4

# Initialize credentials before importing MLflow;
from agent_server.auth import setup_auth
from model_risk_agent.config import ProjectConfig

cfg = ProjectConfig.from_yaml("project_config.yml", env=os.getenv("ENV", "dev"))
setup_auth(cfg)
os.environ.setdefault("MLFLOW_TRACING_SQL_WAREHOUSE_ID", cfg.warehouse_id)

import mlflow
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from model_risk_agent.agent import assess

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(cfg.experiment_path)


def _item_text(item: object) -> str:
    """Pull plain text from a Responses input item."""
    content = getattr(item, "content", None)
    if content is None and isinstance(item, dict):
        content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            text = getattr(part, "text", None)
            if text is None and isinstance(part, dict):
                text = part.get("text") or part.get("content")
            if text:
                parts.append(str(text))
        return "\n".join(parts)
    return str(content or "")


def _request_question(request: ResponsesAgentRequest) -> str:
    """Join user input text into one question string."""
    chunks = [_item_text(item).strip() for item in request.input]
    return "\n".join(chunk for chunk in chunks if chunk)


def _resolve_markdown(custom: dict[str, object]) -> str:
    """Load model-doc Markdown from custom inputs or a volume path."""
    markdown = custom.get("markdown")
    if isinstance(markdown, str) and markdown.strip():
        return markdown

    path = custom.get("model_doc_path") or os.getenv("MRA_MODEL_DOC_PATH")
    if path:
        return Path(path).read_text(encoding="utf-8")

    raise ValueError(
        "Provide custom_inputs.markdown or custom_inputs.model_doc_path "
        "(or set MRA_MODEL_DOC_PATH) for a model-risk assessment."
    )


def _run_assessment(request: ResponsesAgentRequest) -> str:
    """Map a Responses request onto ``assess`` and return the report text."""
    custom = dict(request.custom_inputs or {})
    question = _request_question(request) or custom.get("question")
    model_name = str(custom.get("model_name") or "Give Me Some Credit retail PD")
    run_id = custom.get("run_id")
    # Only use Lakebase memory when the caller asks for a session.
    session_id = custom.get("session_id")
    markdown = _resolve_markdown(custom)

    result = assess(
        cfg,
        markdown,
        model_name=model_name,
        run_id=run_id,
        question=question,
        session_id=session_id,
        max_tool_rounds=int(custom.get("max_tool_rounds") or 5),
    )
    return result.report or ""


def _text_output_item(text: str) -> dict[str, object]:
    """Build a Responses output message item."""
    return {
        "type": "message",
        "id": f"msg_{uuid4().hex}",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


@invoke()
def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle non-streaming Responses API requests."""
    report = _run_assessment(request)
    return ResponsesAgentResponse(
        output=[_text_output_item(report)],
        custom_outputs=request.custom_inputs,
    )


@stream()
def stream_handler(
    request: ResponsesAgentRequest,
) -> Generator[ResponsesAgentStreamEvent, None, None]:
    """Stream a single completed output item from ``assess``."""
    report = _run_assessment(request)
    yield ResponsesAgentStreamEvent(
        type="response.output_item.done",
        item=_text_output_item(report),
    )
