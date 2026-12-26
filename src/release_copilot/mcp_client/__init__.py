"""The agents as MCP clients (story M2): the same tools, called on the M1 servers instead of in process.

    async with open_tools(settings, box) as tools:      # settings.mcp.tools_transport: direct | mcp
        graph = build_supervisor(box, tools=tools, ...)

- ``adapter.py``: ``McpTool``, one MCP tool as a LangChain tool, so the workers can't tell the difference: the
  same name, description and argument schema, and the same ``(content, ToolArtifact)`` result.
- ``source.py``: ``McpTools``, the connected servers and their tools (the role of langchain-mcp-adapters'
  ``MultiServerMCPClient``), and ``open_tools``, the ``tools_transport`` switch.
- ``loopback.py``: the servers in process over the run's own ``Toolbox``, for the evals and tests: the whole MCP
  stack (HTTP, auth, schemas, ``_meta``) with no network.
"""

from release_copilot.mcp_client.adapter import McpTool, RemoteEvidence
from release_copilot.mcp_client.source import McpTools, open_tools

__all__ = ["McpTool", "McpTools", "RemoteEvidence", "open_tools"]
