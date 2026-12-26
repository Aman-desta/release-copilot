"""The MCP servers in process, over the run's own ``Toolbox``: the evals' ``mcp`` mode, and the tests'.

Everything MCP does runs: the Starlette app, the bearer middleware with a real ``StaticTokenVerifier``, the
session manager, schema validation, ``_meta``. Only the socket is missing: the client's ``httpx2.ASGITransport``
calls the app directly.

**Each request runs in a fresh contextvars context** (``isolated``). In process, a server would otherwise inherit
the caller's contextvars (the 2026 protocol handles a request inside the HTTP request's own task), so the run's
correlation id and mock scenario would reach it *without* ``_meta``, and a client that forgot to send them would
still pass. A real network boundary carries nothing implicitly; neither does this one.
"""

import asyncio
import contextvars
from collections.abc import AsyncIterator, Collection
from contextlib import AsyncExitStack, asynccontextmanager

import httpx2
from mcp.client.oauth import BearerAuth
from starlette.types import ASGIApp, Receive, Scope, Send

from release_copilot.config import McpClient, Settings
from release_copilot.mcp_servers.auth import StaticTokenVerifier, hash_token, new_token
from release_copilot.mcp_servers.servers import SCOPES, ServerName, build_server
from release_copilot.tools.toolbox import Toolbox

LOOPBACK_CLIENT = "loopback"
_BASE = {"devops-evidence": "http://127.0.0.1:8101", "itsm": "http://127.0.0.1:8102"}


def isolated(app: ASGIApp) -> ASGIApp:
    """``app``, run in an empty contextvars context for every request (see the module docstring)."""

    async def run(scope: Scope, receive: Receive, send: Send) -> None:
        await asyncio.create_task(app(scope, receive, send), context=contextvars.Context())  # type: ignore[arg-type]

    return run


@asynccontextmanager
async def serve_in_process(
    box: Toolbox, settings: Settings, *, servers: Collection[ServerName],
) -> AsyncIterator[dict[ServerName, tuple[str, httpx2.AsyncClient]]]:
    """Each server in ``servers`` built over ``box``, and an endpoint (URL, authenticated client) for it.

    The token is made here and lives only as long as the block: it is the only one these servers accept."""
    token = new_token()
    verifier = StaticTokenVerifier([
        McpClient(client_id=LOOPBACK_CLIENT, token_sha256=hash_token(token), scopes=tuple(SCOPES[s] for s in servers)),
    ])
    endpoints: dict[ServerName, tuple[str, httpx2.AsyncClient]] = {}
    async with AsyncExitStack() as stack:
        for name in servers:
            server = build_server(name, box, settings, verifier=verifier)
            app = isolated(server.streamable_http_app())
            await stack.enter_async_context(server.session_manager.run())
            http = await stack.enter_async_context(
                httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url=_BASE[name], auth=BearerAuth(token)),
            )
            endpoints[name] = (f"{_BASE[name]}/mcp", http)
        yield endpoints
