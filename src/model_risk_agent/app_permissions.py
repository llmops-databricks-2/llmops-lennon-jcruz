"""Bootstrap permissions for a generated Databricks App identity."""

from __future__ import annotations

from urllib.parse import quote

from databricks.sdk import WorkspaceClient


def grant_app_secret_access(
    workspace: WorkspaceClient,
    catalog: str,
    schema: str,
    principal: str,
) -> None:
    """Grant parent usage and read access to the two SPN credential secrets.

    The App-managed principal only needs these grants to bootstrap into the
    existing agent SPN via ``setup_auth``. Runtime data/trace permissions belong
    on that agent SPN, not on the App-managed identity.
    """
    grants = [
        ("catalog", catalog, "USE_CATALOG"),
        ("schema", f"{catalog}.{schema}", "USE_SCHEMA"),
        ("secret", f"{catalog}.{schema}.databricks_client_id", "READ_SECRET"),
        ("secret", f"{catalog}.{schema}.databricks_client_secret", "READ_SECRET"),
    ]
    for securable_type, full_name, privilege in grants:
        # READ_SECRET is not yet in the SDK Privilege enum; use the Permissions API.
        # SQL secret grants are unavailable on the course compute.
        workspace.api_client.do(
            "PATCH",
            f"/api/2.1/unity-catalog/permissions/{securable_type}/{quote(full_name, safe='')}",
            body={"changes": [{"principal": principal, "add": [privilege]}]},
        )
