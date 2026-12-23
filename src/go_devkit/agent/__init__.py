"""AI Agent integrations (MCP server and cross-agent skill/plugin installer)."""

from go_devkit.agent.installer import install_agent_skills
from go_devkit.agent.mcp_server import (
    create_mcp_server,
    default_mcp_config,
    inspect_local_dataset,
    resolve_confined_path,
    run_mcp_stdio,
)

__all__ = [
    "create_mcp_server",
    "default_mcp_config",
    "inspect_local_dataset",
    "install_agent_skills",
    "resolve_confined_path",
    "run_mcp_stdio",
]
