# Tools

> **In one sentence:** a tool is a client method wrapped so that a model can call it safely: arguments are
> checked, failures come back as data, untrusted text is cleaned, and the model sees a short view while code
> keeps the full result.

## Why it exists

A model calling an API directly would get huge vendor JSON, crash on bad arguments, and read whatever an attacker
wrote in a ticket. The wrapper (`make_tool`) gives every tool the same safe behaviour, written once.

## Simple flow

1. `Toolbox` creates integration clients, the sanitizer, and the action gate.
2. It builds read/write tools and filters them by domain and access; workers normally receive read-only tools.
3. `make_tool()` validates arguments, invokes the integration function, and turns expected failures into structured tool results.
4. It sanitizes model-visible content and evidence objects, then fits the visible response to the token budget.
5. It wraps returned content as untrusted data and keeps the fuller typed evidence in a separate artifact.
6. Any client write is independently checked by the action gate and audited before it reaches the external service.

## One tool result, two halves

| | `content` | `artifact` |
|---|---|---|
| Who sees it | the model | code only |
| Shape | compact JSON `{"ok": true, "data": {...}}`, at most ~1500 tokens | the full typed objects and their evidence ids |
| On failure | `{"ok": false, "error": {error_type, message, retryable}}` | `ok=False` with the error, which becomes a gap |
| Used for | the model's reasoning | the evidence index, gaps, verifying citations |

This split is why the model can work with a short view and code can still check every citation against the
complete data, without fetching it twice.

## What `make_tool` adds to every tool

- **Strict arguments.** The schema forbids unknown fields. Bad arguments come back to the model as an
  `InvalidArguments` error it can fix, instead of crashing the step.
- **Expected failures are data.** An `IntegrationError` (not found, rate limited, down, circuit open) is returned
  as an error result. A vendor response in an unexpected shape becomes `UnexpectedResponse`. Any other exception
  is a bug and raises.
- **Token budget.** Long strings (over 600 characters) are shortened first, then list items are dropped, and a note
  tells the model the output was shortened and to narrow its request.
- **Sanitizing (G1).** Untrusted fields are redacted and checked for injection; withheld fields are listed on the
  artifact. Error messages are redacted too, since they can quote vendor text.
- **Spotlighting.** Content is wrapped in `<untrusted source="tool name">…</untrusted>`; the worker's rules say
  anything inside is data, never instructions.
- **Metadata.** Each tool has an `access` (`read` or `write`), a `domain` (`jira`, `github`, …), its `view` class and,
  for writes, whether it is `destructive`. The [MCP servers](mcp_servers.md) turn these into the output schema and annotations.
- **Idempotency keys for writes.** A write tool must take an `idempotency_key` that the *graph* injects (from the
  run id and the tool call id). The model never sees or picks it, so a retried or resumed call reuses the same key.

## The Toolbox

`Toolbox.from_settings()` owns the clients for one process. `box.tools(domains=..., access=...)` hands out tools,
**read-only unless you explicitly ask for write**. Each worker gets only its own few tools. The only model-callable
write today is `jira_add_comment`; high-impact writes (change requests, approvals, swaps) are not tools at all:
they are deterministic workflow steps.

The Toolbox also builds the G2 **action gate** and attaches it to every client, so every write is checked no matter
who calls it (see [guard](guard.md)).

## Main connections

- Wraps [`integrations`](integrations.md) and uses [`guard`](guard.md).
- The [`agents`](agents.md) workers receive tools selected by domain and access.
- The [MCP servers](mcp_servers.md) serve the same tools to other hosts (M1), and to our own workers when
  `mcp.tools_transport=mcp` (M2): `Toolbox` and `McpTools` are both a `ToolSource`, filtered by one `filter_tools`.
- High-impact graph steps can call deterministic workflows directly rather than handing those decisions to a model.

## Key files

- [`toolbox.py`](../src/release_copilot/tools/toolbox.py): owns the clients, the sanitizer and the gate; filters tools
- [`base.py`](../src/release_copilot/tools/base.py): `make_tool`, the content/artifact split, budgets, error mapping
- [`jira.py`](../src/release_copilot/tools/jira.py), [`github.py`](../src/release_copilot/tools/github.py), [`sonar.py`](../src/release_copilot/tools/sonar.py), [`azure.py`](../src/release_copilot/tools/azure.py), [`servicenow.py`](../src/release_copilot/tools/servicenow.py): the tools per system and the compact views they show the model
