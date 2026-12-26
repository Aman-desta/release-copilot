"""The connected MCP servers and their tools, and the ``tools_transport`` switch.

``McpTools`` does what langchain-mcp-adapters' ``MultiServerMCPClient`` does (one session per server, every tool
listed and wrapped as a LangChain tool), written here because that library pins ``mcp<2`` and this project is on
the 2.x SDK (D100). It is also where the copilot's own rules live: access by server, per-agent filtering
(``ToolSource``), our artifacts, and least privilege (only the servers asked for are connected).

    async with McpTools.connect(settings) as tools:          # devops-evidence only: the workers only read
        worker_tools = tools.tools(domains={"jira"})

**Sessions are long-lived.** One ``mcp.Client`` per server for the whole run, not one per tool call: a session
costs a discovery round trip (or the legacy initialize handshake), and the listing is fetched once. The servers
are stateless per request (2026 protocol), so a long session holds no server memory.
"""

from collections.abc import AsyncIterator, Collection, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Self

import httpx2
from langchain_core.tools import BaseTool
from mcp import Client
from mcp.client.oauth import BearerAuth
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import MCP_DEFAULT_SSE_READ_TIMEOUT
from mcp.types import Tool

from release_copilot.config import Settings
from release_copilot.mcp_client.adapter import McpTool
from release_copilot.mcp_servers.servers import ServerName, resource_url
from release_copilot.tools.base import Access
from release_copilot.tools.toolbox import Toolbox, ToolSource, filter_tools

ACCESS: dict[ServerName, Access] = {"devops-evidence": "read", "itsm": "write"}
AGENT_SERVERS: tuple[ServerName, ...] = ("devops-evidence",)  # the workers only read (D21): no itsm token needed
Endpoint = tuple[str, httpx2.AsyncClient]  # the server's URL, and an HTTP client that already authenticates


class McpTools:
    """The tools of the connected servers, filtered like the ``Toolbox``'s (a ``ToolSource``)."""

    def __init__(self, tools: list[BaseTool]) -> None:
        names = [t.name for t in tools]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:  # two servers serving one name: which one a worker gets would be an accident
            raise ValueError(f"duplicate MCP tool names: {duplicates}")
        self._tools = tools

    def all_tools(self) -> list[BaseTool]:
        return list(self._tools)

    def tools(self, *, domains: Collection[str] | None = None, access: Collection[Access] = ("read",)) -> list[BaseTool]:
        return filter_tools(self._tools, domains=domains, access=access)

    @classmethod
    @asynccontextmanager
    async def connect(
        cls, settings: Settings, *, servers: Collection[ServerName] = AGENT_SERVERS, endpoints: Mapping[ServerName, Endpoint] | None = None,
    ) -> AsyncIterator[Self]:
        """One session per server in ``servers``, open until the block ends. ``endpoints`` replaces a server's URL
        and HTTP client (``loopback.py``, tests); otherwise ``resource_url`` with ``mcp.client_token``."""
        async with AsyncExitStack() as stack:
            tools: list[BaseTool] = []
            for name in servers:
                url, http = (endpoints or {}).get(name) or (resource_url(name, settings), None)
                if http is None:
                    http = await stack.enter_async_context(http_client(settings))
                client = await stack.enter_async_context(Client(streamable_http_client(url, http_client=http)))
                tools += [mcp_tool(t, client, name, settings) for t in await list_all(client)]
            yield cls(tools)


def http_client(settings: Settings) -> httpx2.AsyncClient:
    """The HTTP client for one server: the bearer token on every request, and the call timeout."""
    mcp = settings.mcp
    if mcp.client_token is None:
        raise ValueError("mcp.client_token is not set: the MCP servers refuse every request without a token")
    # Plain http only outside production, and BearerAuth refuses it anyway unless the host is a loopback address.
    auth = BearerAuth(mcp.client_token.get_secret_value(), allow_insecure_http=settings.env != "prod")
    timeout = httpx2.Timeout(mcp.timeout_seconds, read=max(mcp.timeout_seconds, MCP_DEFAULT_SSE_READ_TIMEOUT))
    return httpx2.AsyncClient(auth=auth, timeout=timeout)


async def list_all(client: Client) -> list[Tool]:
    """Every tool the server lists, page by page."""
    tools: list[Tool] = []
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools += page.tools
        cursor = page.next_cursor
        if cursor is None:
            return tools


def mcp_tool(tool: Tool, client: Client, server: ServerName, settings: Settings) -> McpTool:
    return McpTool(
        name=tool.name,
        description=tool.description or "",
        args_schema=tool.input_schema,
        client=client,
        server=server,
        timeout_seconds=settings.mcp.timeout_seconds,
        metadata={"access": ACCESS[server], "domain": tool.name.split("_", 1)[0], "server": server},
        tags=[f"access:{ACCESS[server]}", f"domain:{tool.name.split('_', 1)[0]}", "transport:mcp"],
    )


@asynccontextmanager
async def open_tools(
    settings: Settings, box: Toolbox, *, loopback: bool = False, servers: Collection[ServerName] = AGENT_SERVERS,
) -> AsyncIterator[ToolSource]:
    """The agents' tools as ``settings.mcp.tools_transport`` says: ``box`` itself (direct), or the same tools over
    MCP. ``loopback``: serve them in process over ``box`` (the evals), instead of calling the configured servers."""
    if settings.mcp.tools_transport == "direct":
        yield box
        return
    if not loopback:
        async with McpTools.connect(settings, servers=servers) as remote:
            yield remote
        return
    from release_copilot.mcp_client.loopback import serve_in_process

    async with serve_in_process(box, settings, servers=servers) as endpoints, McpTools.connect(settings, servers=servers, endpoints=endpoints) as local:
        yield local
