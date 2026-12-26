# MCP servers

> **In one sentence:** the copilot's tools, served over the Model Context Protocol so any MCP host (another agent,
> an IDE, the MCP Inspector) can use them, with the same safety as inside the copilot, plus bearer tokens.

## Why it exists

The tools ([tools](tools.md)) are LangChain objects: only our LangGraph agents can call them. MCP is the open standard
for serving tools, resources and prompts to any LLM host. M1 serves the same tools that way; M2 makes our own agents
use them through MCP too (see "The agents as MCP clients" below).

## The two servers

| Server | URL (local) | Token scope | Tools | Resources | Prompts |
|---|---|---|---|---|---|
| `devops-evidence` | `http://127.0.0.1:8101/mcp` | `evidence:read` | the 10 read tools | release template, change policy | `release_notes` |
| `itsm` | `http://127.0.0.1:8102/mcp` | `itsm:write` | `jira_add_comment` | change policy | none |

Change requests, approvals and slot swaps are still not tools anywhere (D21, D95).

## Simple flow of one tool call

1. The host sends `POST /mcp` with `Authorization: Bearer <token>`.
2. The SDK's bearer middleware asks `StaticTokenVerifier.verify_token` who the token is. Unknown or expired: **401**
   with a challenge pointing at `/.well-known/oauth-protected-resource/mcp`. Known but without the server's scope:
   **403**.
3. The SDK validates the arguments against the tool's schema. Unknown arguments are refused, and inputs are never
   echoed in the error.
4. The bridge (`mcp_tool`) adds the idempotency key for writes (from `_meta`, prefixed with the client id) and the
   correlation id. Then it runs **the same LangChain tool** the agents use, with sanitizing, the action gate, the
   budget and error mapping.
5. `to_call_result` turns the `ToolMessage` into an MCP result:
   - `content` is what the model reads (budgeted, spotlighted);
   - `structuredContent` is the full sanitized view plus evidence ids, checked against `outputSchema`;
   - a failure the model can act on comes back as `isError: true`.

`_meta["release-copilot/mock-scenario"]` (M2) picks the mocks' scenario, for evals; a server built for production
(`env=prod`) ignores it.

## What MCP adds on top of a tool

| MCP feature | Where it comes from |
|---|---|
| `inputSchema` | the tool's argument model, still strict; minus `idempotency_key` |
| `outputSchema` | `{data: <the tool's View>, evidence, truncated}` (`make_tool(view=...)`) |
| annotations | `access` and `destructive` metadata: reads are `readOnlyHint`, `jira_add_comment` is non-destructive and idempotent |
| resources | the P3 knowledge files, read from `mcp.knowledge_dir` |
| prompt | `release_notes`: the writer's rules for a host that gathers evidence itself, plus the template embedded |

Annotations are **hints** for the host (e.g. "ask the user before a destructive call"); the action gate is still what
stops a bad write.

## Writes and idempotency keys

The model must never choose the key (D22). MCP has no hidden arguments, so the key travels in request metadata:

```json
{"method": "tools/call", "params": {"name": "jira_add_comment",
  "arguments": {"key": "PAY-102", "text": "Released in 2.4.0."},
  "_meta": {"release-copilot/idempotency-key": "run-7:call-3"}}}
```

Without it the call is refused (`MissingIdempotencyKey`). The same key from the same client is safe to retry.
The same key from another client counts as a different write.

## Running it

```bash
uv run python -m release_copilot.mcp_servers token new copilot --scope evidence:read --scope itsm:write
# put the printed JSON entry in RELEASE_COPILOT_MCP__CLIENTS='[...]', keep the token as a secret
uv run python -m release_copilot.mcp_servers serve devops-evidence
npx @modelcontextprotocol/inspector    # Streamable HTTP, http://127.0.0.1:8101/mcp, header Authorization: Bearer <token>
```

Tool calls need the mock services running; listing doesn't.

## What happens when something goes wrong

| Situation | What the client gets |
|---|---|
| no token, wrong token, expired token | HTTP 401 with `WWW-Authenticate: Bearer resource_metadata=...` |
| valid token, wrong server | HTTP 403 `insufficient_scope` |
| bad or unknown argument | a tool result with `isError`, naming the field, not echoing the value |
| vendor 404 / outage / odd response | a tool result with `isError` and T5's error JSON (`error_type`, `retryable`) |
| a bug in a tool | a tool result with `isError`: "Error executing tool X" (the details stay in the server log) |
| a knowledge file is missing | a resource error naming the resource, not the path |

## The agents as MCP clients (M2)

`RELEASE_COPILOT_MCP__TOOLS_TRANSPORT=mcp` (plus `RELEASE_COPILOT_MCP__CLIENT_TOKEN`, a token from `token new` with
`evidence:read`) makes the evidence workers call their tools on `devops-evidence` instead of in process. Everything else
in a run (collection, change request, approvals, deployment) still uses the clients directly: those steps are code,
not tools (D105).

1. `open_tools(settings, box)` returns the `Toolbox` (`direct`) or connects `McpTools` (`mcp`): one `mcp.Client`
   session per server for the whole run, every tool listed once and wrapped as an `McpTool`. Only `devops-evidence`
   is connected: the workers only read (D104).
2. A worker gets its tools with the same `worker_tools(spec, source)`: same names, same filter.
3. On a call, `request_meta` () moves the graph's idempotency key out of the arguments into `_meta`, and adds
   the run's correlation id and mock scenario: contextvars don't cross a process, `_meta` does (D103).
4. `from_call_result` () turns the result back into what the direct tool returns: the same content, and an
   artifact whose `objects` are `RemoteEvidence` references (D102). A tool's own error is a failed artifact (a gap);
   a refused call (unknown tool, bad arguments, missing key) has no artifact (not a gap), exactly as in direct mode (D101).

| Situation (client side) | What the worker gets |
|---|---|
| the server doesn't answer (down, timeout) | a failed, retryable `McpUnavailable` artifact: a gap, the run goes on |
| the token is refused | `AuthorizationRequiredError` at connect, before any work |
| a write without the graph's key | `ValueError` before anything is sent (a bug, like a missing `run_id`) |

Evals: `uv run python -m release_copilot.evals run --tools mcp ...` serves the tools in process over each run's own
clients (`mcp_client/loopback.py`: real app, real auth, each request in an empty contextvars context). The acceptance
test runs all six scenarios both ways and requires the same decisions (D106).

## Main connections

- Wraps [tools](tools.md) (the `Toolbox`) and so [integrations](integrations.md) and [guard](guard.md).
- Settings: `mcp` in [application entry points](application-entrypoints.md) (`McpSettings`, `McpClient`).
- Serves the [knowledge](knowledge.md) files as resources.
- [Agents](agents.md): `build_supervisor(box, tools=...)` hands the workers the MCP tools (M2).
- [Evals](evals.md): `--tools mcp`, and `EvalConfig.tools_transport` in the report.

## Key files

- [`servers.py`](../src/release_copilot/mcp_servers/servers.py): the two servers, resources, the prompt
- [`bridge.py`](../src/release_copilot/mcp_servers/bridge.py): LangChain tool to MCP tool, annotations, `to_call_result`
- [`auth.py`](../src/release_copilot/mcp_servers/auth.py): token hashing, `StaticTokenVerifier`
- [`__main__.py`](../src/release_copilot/mcp_servers/__main__.py): `serve` and `token new`
- [`tests/test_mcp_servers.py`](../tests/test_mcp_servers.py): contract tests through a real MCP client session
- [`mcp_client/adapter.py`](../src/release_copilot/mcp_client/adapter.py): `McpTool`, `request_meta`, `from_call_result`, `RemoteEvidence` (M2)
- [`mcp_client/source.py`](../src/release_copilot/mcp_client/source.py): `McpTools`, `open_tools` (M2)
- [`mcp_client/loopback.py`](../src/release_copilot/mcp_client/loopback.py): the servers in process, for evals and tests (M2)
- [`tests/test_mcp_client.py`](../tests/test_mcp_client.py): the M2 spec, parity with the direct tools, the acceptance (M2)
