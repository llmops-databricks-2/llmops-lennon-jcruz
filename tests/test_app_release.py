"""Unit checks for the CD release gate: order, stop-on-exit, and workflow wiring."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from databricks.sdk.service.apps import ComputeState

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "failure",
    [None, "evaluation", "grants", "invocation", "status", "deployment"],
)
def test_release_orders_deployment_and_stops_app(
    failure: str | None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Eval → grant → deploy → invoke; always stop unless deploy never started."""
    workspace, client = MagicMock(), MagicMock()
    client.with_options.return_value = client
    workspace.apps.get.return_value.compute_status.state = (
        ComputeState.STOPPED if failure == "deployment" else ComputeState.ACTIVE
    )
    workspace.apps.get.return_value.url = "https://example.databricksapps.com"
    workspace.apps.get.return_value.service_principal_client_id = "app-spn"
    workspace.apps.get.return_value.oauth2_app_client_id = "oauth-client"
    workspace.config.authenticate.return_value = {"Authorization": "Bearer runtime-token"}
    workspace.config.host = "https://example.cloud.databricks.com"
    deck = MagicMock()
    deck.contents.read.return_value = b"# model deck"
    workspace.files.download.return_value = deck

    raw_response = client.responses.with_raw_response.create.return_value
    raw_response.status_code = 202 if failure == "status" else 200
    raw_response.parse.return_value.output_text = "SR 11-7 assessment."
    if failure == "invocation":
        client.responses.with_raw_response.create.side_effect = RuntimeError("invocation failed")

    cfg = SimpleNamespace(
        catalog="catalog",
        schema="schema",
        model_doc_volume="mra_model_docs",
        experiment_path="/llmops/test",
        warehouse_id="warehouse",
    )
    dbutils = MagicMock()
    dbutils.widgets.get.side_effect = {
        "env": "acc",
        "source_code_path": "/Workspace/test/files",
        "cases_path": "../../eval/cases.yaml",
        "max_tool_rounds": "3",
        "model_deck_fixture": "../../fixtures/model_deck.md",
    }.__getitem__

    # Avoid importing databricks.sdk.runtime (it tries live workspace auth).
    runtime = ModuleType("databricks.sdk.runtime")
    runtime.dbutils = dbutils

    with (
        patch.dict(sys.modules, {"databricks.sdk.runtime": runtime}),
        patch("databricks.sdk.WorkspaceClient", return_value=workspace),
        patch("requests.post") as token_exchange,
        patch("openai.OpenAI", return_value=client),
        patch("model_risk_agent.config.load_config", return_value=cfg),
        patch("mlflow.set_experiment"),
        patch("model_risk_agent.evaluation.evaluate_agent") as evaluate,
        patch("model_risk_agent.app_permissions.grant_app_secret_access") as grant,
    ):
        token_exchange.return_value.json.return_value = {
            "access_token": "test-oauth-token",
            "expires_in": 3600,
        }
        if failure == "deployment":
            workspace.apps.deploy_and_wait.side_effect = RuntimeError("deployment failed")
        if failure == "evaluation":
            evaluate.side_effect = RuntimeError("evaluation failed")
        if failure == "grants":
            grant.side_effect = RuntimeError("grants failed")

        script = ROOT / "resources/deployment_notebooks/evaluate_deploy_app.py"
        if failure:
            with pytest.raises(
                RuntimeError,
                match="Expected HTTP 200" if failure == "status" else f"{failure} failed",
            ):
                runpy.run_path(str(script))
        else:
            runpy.run_path(str(script))

    if failure is None:
        output = capsys.readouterr().out
        assert "HTTP status: 200" in output
        assert "SR 11-7 assessment." in output

    evaluate.assert_called_once_with(cfg, cases_path="../../eval/cases.yaml", max_tool_rounds=3)
    if failure == "evaluation":
        grant.assert_not_called()
    else:
        grant.assert_called_once_with(workspace, "catalog", "schema", "app-spn")

    if failure in ("evaluation", "grants"):
        workspace.apps.deploy_and_wait.assert_not_called()
        return

    workspace.apps.deploy_and_wait.assert_called_once()
    deployment = workspace.apps.deploy_and_wait.call_args.kwargs["app_deployment"]
    assert deployment.command == ["uv", "run", "start-server"]
    assert {item.name: item.value for item in deployment.env_vars} == {"ENV": "acc"}

    if failure == "deployment":
        workspace.apps.stop_and_wait.assert_not_called()
    else:
        workspace.apps.stop_and_wait.assert_called_once_with(name="agent-mra-lennon-jcruz-acc")


def test_production_waits_for_acceptance_and_target_selects_environment() -> None:
    """Lock acc→prd CD wiring and the evaluate_deploy_app notebook path."""
    cd = yaml.safe_load((ROOT / ".github/workflows/cd.yml").read_text())
    assert set(cd["jobs"]) == {"acc", "prd"}
    assert cd["jobs"]["prd"]["needs"] == "acc"
    for target in ("acc", "prd"):
        assert cd["jobs"][target]["uses"] == "./.github/workflows/deploy-environment.yml"
        assert cd["jobs"][target]["with"]["target"] == target

    deploy = yaml.safe_load((ROOT / ".github/workflows/deploy-environment.yml").read_text())["jobs"]["deploy"]
    assert deploy["environment"] == "${{ inputs.target }}"
    assert "bundle run evaluate_deploy_app" in deploy["steps"][-1]["run"]

    job = yaml.safe_load((ROOT / "resources/evaluate_deploy_app.yml").read_text())["resources"]["jobs"][
        "evaluate_deploy_app"
    ]
    assert len(job["tasks"]) == 1
    assert job["tasks"][0]["notebook_task"]["notebook_path"] == "deployment_notebooks/evaluate_deploy_app.py"
