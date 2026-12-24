"""Run an MCP server, or issue a client token.

    uv run python -m release_copilot.mcp_servers token new copilot --scope evidence:read --scope itsm:write --days 90
    uv run python -m release_copilot.mcp_servers serve devops-evidence      # http://127.0.0.1:8101/mcp
    uv run python -m release_copilot.mcp_servers serve itsm                 # http://127.0.0.1:8102/mcp

Then look at it with the MCP Inspector (Transport: Streamable HTTP, header ``Authorization: Bearer <token>``):

    npx @modelcontextprotocol/inspector

The mock services must be running for tool calls (``uv run --directory ../release-copilot-mocks python -m
release_copilot_mocks``); listing tools, resources and prompts needs only the server.
"""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta

from release_copilot.config import SettingsError, get_settings
from release_copilot.guard.injection import injection_classifier
from release_copilot.mcp_servers.auth import hash_token, new_token
from release_copilot.mcp_servers.servers import (
    SCOPES,
    SERVERS,
    ServerName,
    build_server,
    resource_url,
)
from release_copilot.tools.toolbox import Toolbox


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m release_copilot.mcp_servers", description="The copilot's MCP servers.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="run one server over streamable HTTP")
    serve.add_argument("server", choices=SERVERS)
    serve.add_argument("--port", type=int, default=None, help="default: mcp.evidence_port / mcp.itsm_port")
    token = commands.add_parser("token", help="client tokens")
    token_commands = token.add_subparsers(dest="token_command", required=True)
    new = token_commands.add_parser("new", help="issue a token: prints it once, and the settings entry to add")
    new.add_argument("client_id")
    new.add_argument("--scope", action="append", choices=sorted(set(SCOPES.values())), required=True)
    new.add_argument("--days", type=int, default=90, help="expiry in days; 0 = never (default 90)")
    return parser


def token_new(client_id: str, scopes: list[str], days: int, *, now: datetime | None = None) -> tuple[str, dict[str, object]]:
    """A fresh token and the ``mcp.clients`` entry that accepts it (the hash, never the token)."""
    token = new_token()
    entry: dict[str, object] = {"client_id": client_id, "token_sha256": hash_token(token), "scopes": sorted(set(scopes))}
    if days > 0:
        expires = (now or datetime.now(UTC)) + timedelta(days=days)
        entry["expires_at"] = expires.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return token, entry


async def serve(name: ServerName, port: int | None) -> None:
    import uvicorn

    settings = get_settings()
    if not settings.mcp.clients:
        sys.exit("error: no mcp.clients configured, so every request would get 401. Issue a token with `token new`.")
    url = resource_url(name, settings)
    if settings.env == "prod" and not url.startswith("https://"):
        sys.exit("error: in production the MCP servers must be reached over https (set mcp.evidence_url / mcp.itsm_url)")
    async with Toolbox.from_settings(settings, classifier=injection_classifier(settings.guard)) as box:
        server = build_server(name, box, settings)
        app = server.streamable_http_app(host=settings.mcp.host)
        default_port = settings.mcp.evidence_port if name == "devops-evidence" else settings.mcp.itsm_port
        config = uvicorn.Config(app, host=settings.mcp.host, port=port or default_port, log_level="info")
        print(f"{name}: {url} (scope {SCOPES[name]})", flush=True)
        await uvicorn.Server(config).serve()


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "token":
        token, entry = token_new(args.client_id, args.scope, args.days)
        print("Token (shown once; give it to the client, store it as a secret):")
        print(f"  {token}")
        print("Add this entry to RELEASE_COPILOT_MCP__CLIENTS (a JSON list) on the server:")
        print(f"  {json.dumps(entry)}")
        return
    try:
        asyncio.run(serve(args.server, args.port))
    except SettingsError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
