"""Configure remote MCP servers for the DataAgent Supervisor."""

import os

from databricks.sdk import WorkspaceClient
from databricks_langchain import DatabricksMCPServer


def build_mcp_servers() -> list[DatabricksMCPServer]:
    """Build authenticated connections to remote MCP servers."""

    weather_app_name = os.getenv("WEATHER_MCP_APP")

    if not weather_app_name:
        raise RuntimeError("WEATHER_MCP_APP environment variable is not configured.")

    # Use a local Databricks profile when configured.
    # In deployed Databricks Apps, use the app's default authentication.
    profile = os.getenv("DATABRICKS_CONFIG_PROFILE")

    if profile:
        workspace_client = WorkspaceClient(profile=profile)
    else:
        workspace_client = WorkspaceClient()

    # Resolve the deployed Weather MCP app.
    weather_app = workspace_client.apps.get(name=weather_app_name)

    if not weather_app.url:
        raise RuntimeError(
            f"Weather MCP app '{weather_app_name}' does not have an available URL."
        )

    # Connect to the Weather MCP endpoint.
    weather_mcp_url = f"{weather_app.url.rstrip('/')}/mcp"

    return [
        DatabricksMCPServer(
            name="weather",
            url=weather_mcp_url,
            workspace_client=workspace_client,
            timeout=120.0,
        )
    ]
