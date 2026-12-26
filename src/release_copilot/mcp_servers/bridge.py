"""The bridge: a T5 LangChain tool served as an MCP tool, with the same behaviour on both sides.

MCP adds nothing to what a tool *does*. Each MCP call runs the very same ``StructuredTool`` the agents use, so
argument checks, sanitizing (G1), the action gate (G2), token budgets and error mapping are written once. What the
bridge adds is the MCP surface:

- **inputSchema** is the tool's argument model, still strict (``additionalProperties: false``; the SDK would
  otherwise drop unknown arguments silently). ``idempotency_key`` is *not* in it (see below).
- **outputSchema** is ``{data: <the tool's View>, evidence: [{id, url}], truncated}`` (``ToolOutput``). The SDK
  checks every successful result against it on the server, before it is sent.
- **annotations** come from the tool's metadata (``annotations_for``): hints for the host, not security.
- **the result** has two channels, like T5's content and artifact (``to_call_result``, ): ``content`` is
  the budgeted, spotlighted text the model reads; ``structuredContent`` is the full sanitized view for code.
  A failure the model can act on (a 404, rate limiting) is a *result* with ``isError: true``, not a protocol error.

**The idempotency key travels in ``_meta``, not in the arguments.** In LangGraph the graph injects it and the model
never sees it (D22). MCP has no injected arguments: anything in ``inputSchema`` is shown to the model, which could
then reuse a key and have a different comment silently skipped as "already posted". So the key is request metadata,
the MCP equivalent of an HTTP ``Idempotency-Key`` header: ``_meta["release-copilot/idempotency-key"]``. A write
without it is refused (``MissingIdempotencyKey``). The server prefixes it with the caller's ``client_id``, so two
clients can't collide on the same key.

An optional ``_meta["release-copilot/correlation-id"]`` becomes the correlation id of every outbound call (T1's
``X-Correlation-ID``), so an MCP call can be followed into the mocks' and vendors' logs.

``_meta["release-copilot/mock-scenario"]`` (M2) is the eval's mock scenario (``X-Mock-Scenario``), so the O2 harness
can run against these servers too. It is honoured only when the server was built with ``allow_scenario`` (never in
production, like ``agents.run``); otherwise it is ignored.
"""

import inspect
from collections.abc import Mapping
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.tools.base import Tool
from mcp.server.mcpserver.utilities.func_metadata import (
    ArgModelBase,
    UntitledJsonSchema,
)
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, ConfigDict, create_model

from release_copilot.integrations.context import correlation, mock_scenario
from release_copilot.tools.base import IDEMPOTENCY_ARG, ToolArtifact, View, tool_error

IDEMPOTENCY_META = "release-copilot/idempotency-key"
CORRELATION_META = "release-copilot/correlation-id"
SCENARIO_META = "release-copilot/mock-scenario"
IN_PROCESS_CLIENT = "in-process"  # the client id when there is no HTTP request (tests, an in-process Client)


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    url: str | None = None


class ToolOutput(BaseModel):
    """Base of every tool's structured output; ``output_model`` adds ``data`` typed as the tool's View."""

    model_config = ConfigDict(extra="forbid")

    evidence: list[EvidenceRef]
    truncated: bool  # True when the *content* was shortened for the budget; structured data is always whole


def output_model(view: type[View]) -> type[ToolOutput]:
    """``{data: view, evidence, truncated}``: the class the SDK publishes as ``outputSchema`` and validates against."""
    return create_model(f"{view.__name__}Output", __base__=ToolOutput, data=(view, ...))


def annotations_for(tool: BaseTool) -> ToolAnnotations:
    """MCP tool annotations from T5 metadata. They are *hints* to the host (e.g. ask before a destructive call);
    a server must never rely on them for safety: that is still the action gate's job (G2).

    - read: ``readOnlyHint=True`` (``destructiveHint`` and ``idempotentHint`` only mean something for writes);
    - write: ``readOnlyHint=False``, ``destructiveHint`` from ``make_tool(destructive=...)`` (True unless the tool
      only adds), ``idempotentHint=True`` (every write takes an idempotency key: same key, no second effect);
    - always ``openWorldHint=True``: every tool talks to an outside system.
    """
    meta = tool.metadata or {}
    title = tool.name.replace("_", " ").capitalize()
    if meta.get("access") == "write":
        return ToolAnnotations(
            title=title, read_only_hint=False, destructive_hint=bool(meta.get("destructive", True)),
            idempotent_hint=True, open_world_hint=True,
        )
    return ToolAnnotations(title=title, read_only_hint=True, open_world_hint=True)


def to_call_result(message: ToolMessage) -> CallToolResult:
    """Turn the ``ToolMessage`` a T5 tool returned into an MCP ``CallToolResult``. The contract is in
    tests/test_mcp_servers.py (the ``result_`` tests).

    The message carries the two halves of T5's result: ``message.content`` (a str: the budgeted, spotlighted JSON
    the model reads) and ``message.artifact`` (a ``ToolArtifact``, or None when LangChain itself answered, e.g.
    arguments it rejected; ``message.status`` is then "error").

    1. **Success** (``artifact.ok``): ``content`` = one ``TextContent`` with ``message.content`` as is;
       ``structured_content`` = ``{"data": artifact.view, "evidence": [{"id": ..., "url": ...}, ...],
       "truncated": artifact.truncated}`` (evidence in the artifact's order, ``url`` may be None);
       ``is_error=False``.
    2. **A failure the model can act on** (``artifact.ok`` is False: not found, rate limited, unexpected shape):
       ``is_error=True``, ``content`` = one ``TextContent`` with ``message.content`` (the spotlighted error JSON, so
       the model can read ``retryable`` and react), and **no** ``structured_content``: an error result is not
       checked against ``outputSchema``, and half a view would mislead code.
    3. **No artifact** (LangChain's own error message): like 2, ``is_error=True`` with ``message.content``.

    Never raise for 1–3: those are tool results. A programming error elsewhere still raises, and the SDK turns it
    into a generic "Error executing tool" without the details.
    """
    artifact = _artifact(message)
    is_success = artifact is not None and artifact.ok
    structured_content = None

    if is_success:
        assert artifact is not None
        structured_content = {
            "data": artifact.view,
            "evidence": [{"id": item.id, "url": item.url} for item in artifact.evidence],
            "truncated": artifact.truncated,
        }

    return CallToolResult(
        content=[TextContent(type="text", text=str(message.content))],
        structured_content=structured_content,
        is_error=not is_success,
    )


def _artifact(message: ToolMessage) -> ToolArtifact | None:
    return message.artifact if isinstance(message.artifact, ToolArtifact) else None


def idempotency_key(meta: Mapping[str, Any] | None, client_id: str) -> str | None:
    """The key a write runs with: the caller's ``_meta`` key, prefixed with who called (None if absent or blank)."""
    raw = (meta or {}).get(IDEMPOTENCY_META)
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 200:
        return None
    return f"mcp:{client_id}:{raw}"


def caller_id() -> str:
    """The authenticated client's id (the bearer middleware put its ``AccessToken`` in a contextvar)."""
    token = get_access_token()
    return token.client_id if token is not None else IN_PROCESS_CLIENT


def _strict(arg_model: type[ArgModelBase]) -> type[ArgModelBase]:
    """The SDK's generated argument model, but refusing unknown arguments the way ``ToolArgs`` does."""

    class Strict(arg_model):  # type: ignore[valid-type, misc]
        model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, arbitrary_types_allowed=True)

    Strict.__name__ = arg_model.__name__
    return Strict


def _text_meta(meta: Mapping[str, Any] | None, key: str) -> str | None:
    value = (meta or {}).get(key)
    return value if isinstance(value, str) and value else None


def mcp_tool(tool: BaseTool, *, allow_scenario: bool = False) -> Tool:
    """Serve one T5 tool over MCP (see the module docstring). Refuses a tool built without ``view=``.
    ``allow_scenario``: honour ``_meta[SCENARIO_META]`` (evals against the mocks; never in production)."""
    meta = tool.metadata or {}
    view = meta.get("view")
    if not (isinstance(view, type) and issubclass(view, View)):
        raise TypeError(f"tool {tool.name!r} has no view class: build it with make_tool(view=...) to serve it over MCP")
    args_schema = tool.args_schema
    if not (isinstance(args_schema, type) and issubclass(args_schema, BaseModel)):
        raise TypeError(f"tool {tool.name!r} has no Pydantic argument schema")
    is_write = meta.get("access") == "write"
    output = output_model(view)

    async def call(ctx: Context, **arguments: Any) -> CallToolResult:
        request_meta = ctx.request_context.meta
        if is_write:
            key = idempotency_key(request_meta, caller_id())
            if key is None:
                text = tool_error("MissingIdempotencyKey", f"send _meta[{IDEMPOTENCY_META!r}]: the same key for a retry of the same write")
                return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)
            arguments = {**arguments, IDEMPOTENCY_ARG: key}
        scenario = _text_meta(request_meta, SCENARIO_META) if allow_scenario else None
        with correlation(_text_meta(request_meta, CORRELATION_META)) as cid, mock_scenario(scenario):
            message = await tool.ainvoke({"type": "tool_call", "name": tool.name, "args": arguments, "id": f"mcp:{cid}"})
        return to_call_result(message)

    # The SDK builds inputSchema and the argument model from the function's signature: give it the tool's fields
    # (constraints and descriptions included), minus the idempotency key, which comes from _meta.
    parameters = [inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context)]
    for name, field in args_schema.model_fields.items():
        if name == IDEMPOTENCY_ARG:
            continue
        default = inspect.Parameter.empty if field.is_required() else field.default
        parameters.append(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=Annotated[field.annotation, field], default=default))
    call.__signature__ = inspect.Signature(parameters, return_annotation=output)  # type: ignore[attr-defined]
    call.__annotations__ = {"ctx": Context}  # the SDK finds the context parameter through type hints

    served = Tool.from_function(
        call, name=tool.name, description=tool.description, annotations=annotations_for(tool), structured_output=True,
    )
    strict = _strict(served.fn_metadata.arg_model)
    served.fn_metadata.arg_model = strict  # read live by the SDK on every call
    schema = strict.model_json_schema(by_alias=True, schema_generator=UntitledJsonSchema)
    schema.pop("title", None)
    served.parameters = schema
    return served
