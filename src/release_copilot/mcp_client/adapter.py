"""One MCP tool as a LangChain tool: the client half of M1's bridge, so a worker can't tell the transports apart.

The bridge (``mcp_servers/bridge.py``) turns a T5 tool's ``ToolMessage`` into a ``CallToolResult``; this module
turns it back. What a worker sees must be the same in both modes, because its whole loop depends on it:

- the **name, description and argument schema** are the server's (``inputSchema`` is the tool's own strict model,
  minus the idempotency key), so the model is offered the same tool;
- the **content** is the server's text as is: the same budgeted, spotlighted JSON the direct tool returns;
- the **artifact** is rebuilt from ``structuredContent``. A worker reads it for its evidence index (A2) and its
  gaps (``report.tool_gaps``): a failed artifact is a gap, a call with *no* artifact (refused before it reached
  the tool: invalid arguments, an unknown tool) is not. Keeping that line where the direct tools draw it is
  what makes ``direct`` and ``mcp`` decide the same (the story's acceptance).

**What does not cross the wire.** The direct artifact holds the full domain objects (``Issue``, ``Commit``...); MCP
carries only ``{data, evidence, truncated}``. The objects stay on the server, on purpose: they are the internal
model, not the published contract. So a rebuilt artifact's ``objects`` are ``RemoteEvidence`` references (id and
URL), enough for the worker's index (which ids were collected, which citations are unverified). The findings
the supervisor keeps are evidence *ids* anyway (``TaskReport``); the full evidence the documents cite comes from
the deterministic collection step, which is not a tool call and stays direct.

**The request metadata** (``request_meta``, ) is set by the host, never by the model: the idempotency key
the graph injected (D22) moves out of the arguments into ``_meta``, and the run's correlation id and mock scenario
(contextvars, which don't cross a process boundary) go with it.
"""

import json
import logging
from collections.abc import Callable, Mapping
from typing import Any, Literal

import httpx2
from langchain_core.tools import BaseTool, ToolException
from langchain_core.tools.base import ToolExceptionHandlerOutput
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel, ConfigDict

from release_copilot.guard.spotlight import spotlight, unwrap
from release_copilot.integrations.context import get_correlation_id, get_scenario
from release_copilot.mcp_servers.bridge import (
    CORRELATION_META,
    IDEMPOTENCY_META,
    SCENARIO_META,
)
from release_copilot.tools.base import (
    IDEMPOTENCY_ARG,
    Evidence,
    ToolArtifact,
    _dump,
    count_tokens,
    is_write_tool,
)

log = logging.getLogger(__name__)


class RemoteEvidence(BaseModel):
    """A citable item known only by reference: what an MCP result says a tool returned (its id and URL).

    ``iter_evidence`` yields any model with an ``evidence_id``, so the evidence index takes these like domain
    objects. Two references to the same id are equal, or one is a projection of the other (no URL), never a
    conflict: the index can't see conflicting *content* over MCP (a limitation, see the design doc)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    url: str | None = None

    @property
    def evidence_id(self) -> str:
        return self.id


def request_meta(arguments: Mapping[str, Any], *, write: bool) -> tuple[dict[str, Any], dict[str, str]]:
    """Split a tool call's arguments into what the model chose and the ``_meta`` the host sends. The contract is in
    tests/test_mcp_client.py (the ``meta_`` tests).

    Returns ``(arguments, meta)``:

    1. **A write tool** (``write=True``): the graph injected ``arguments[IDEMPOTENCY_ARG]`` (D22). Remove it from
       the arguments (the server's ``inputSchema`` refuses unknown arguments) and send it as
       ``meta[IDEMPOTENCY_META]``. A write without a usable key (missing, not a str, or blank) is a configuration
       bug, like the custom worker without a ``run_id``: raise ``ValueError``, so nothing is sent.
    2. **A read tool**: the arguments go as they are, ``IDEMPOTENCY_ARG`` included if the model sent one (it isn't
       special for a read; the server refuses it as an unknown argument, and the model sees why).
    3. **Always**, from the run's context (``release_copilot.integrations.context``): the correlation id
       (``get_correlation_id()``) as ``meta[CORRELATION_META]`` and the mock scenario (``get_scenario()``) as
       ``meta[SCENARIO_META]``, each only when set. Contextvars don't cross a process boundary: ``_meta`` is
       how they reach the server.
    4. Never modify ``arguments`` (it is the model's tool call, already in the graph state): return a new dict.
    """
    clean = dict(arguments)
    meta: dict[str, str] = {}

    if write:
        key = clean.pop(IDEMPOTENCY_ARG, None)
        if not isinstance(key, str) or not key.strip():
            raise ValueError("write tool requires a usable idempotency_key")
        meta[IDEMPOTENCY_META] = key

    correlation_id = get_correlation_id()
    if correlation_id:
        meta[CORRELATION_META] = correlation_id

    scenario = get_scenario()
    if scenario:
        meta[SCENARIO_META] = scenario

    return clean, meta


def from_call_result(tool: str, result: CallToolResult) -> tuple[str, ToolArtifact | None]:
    """The ``(content, artifact)`` a direct T5 tool would have returned, from the server's ``CallToolResult``: the
    inverse of the bridge's ``to_call_result``. The contract is in tests/test_mcp_client.py (the ``result_`` tests).

    ``content`` is always the text of the result's ``TextContent`` blocks joined by ``"\\n"`` (the server sends one),
    unchanged: the model must read exactly what it reads in direct mode.

    1. **Success** (``is_error`` False): ``structured_content`` is ``{"data", "evidence", "truncated"}`` (the
       client SDK has already checked it against the tool's ``outputSchema``). The artifact:
       ``ToolArtifact(tool=tool, ok=True, evidence=[Evidence(id, url), ...], objects=[RemoteEvidence(id, url), ...],
       view=data, truncated=truncated, tokens=count_tokens(content))``, evidence and objects in the result's order.
       A success without structured content is a server bug: raise ``ValueError``.
    2. **A failure of the tool** (``is_error`` True, and the content is the tool's own error: a ``spotlight``
       block with ``source=tool`` around ``{"ok": false, "error": {...}}``): ``ToolArtifact(tool=tool, ok=False,
       error=<that error dict>, tokens=count_tokens(content))``. It becomes a gap, as in direct mode.
    3. **Anything else that is an error**: the SDK's own errors (unknown tool, invalid arguments: plain text) and
       the bridge's refusals (``MissingIdempotencyKey``: ``tool_error`` JSON, *not* spotlighted, because the tool
       never ran): ``(content, None)``. No artifact, so not a gap: in direct mode these never reached the tool either.

    Check the shape of 2 strictly (the exact spotlight block for this tool, then JSON, then ``ok`` is False and
    ``error`` is a dict): it is how this module tells "the tool failed" from "the call was refused", and text that
    only *looks* like an error envelope must not become a gap.
    """
    content = "\n".join(
        block.text
        for block in result.content
        if isinstance(block, TextContent)
    )

    if not result.is_error:
        structured = result.structured_content
        if structured is None:
            raise ValueError(f"successful MCP result for {tool} has no structured content")

        evidence_items = structured["evidence"]
        evidence = [Evidence(item["id"], item.get("url")) for item in evidence_items]
        objects = [RemoteEvidence(id=item["id"], url=item.get("url")) for item in evidence_items]

        return content, ToolArtifact(
            tool=tool,
            ok=True,
            evidence=evidence,
            objects=objects,
            view=structured["data"],
            truncated=structured["truncated"],
            tokens=count_tokens(content),
        )

    inner = unwrap(content)
    if text := inner:
        if content != spotlight(text, source=tool):
            return content, None
    else:
        return content, None

    try:
        envelope = json.loads(inner)
    except json.JSONDecodeError:
        return content, None

    if not isinstance(envelope, dict):
        return content, None
    if envelope.get("ok") is not False:
        return content, None

    error = envelope.get("error")
    if not isinstance(error, dict):
        return content, None

    return content, ToolArtifact(
        tool=tool,
        ok=False,
        error=error,
        tokens=count_tokens(content),
    )


def unavailable(tool: str, server: str) -> tuple[str, ToolArtifact]:
    """The result of a call the server never answered (down, timed out, connection lost): a failed artifact, so
    a gap the worker reports, retryable, like an integration that is down in direct mode."""
    error = {
        "error_type": "McpUnavailable",
        "message": f"the {server} MCP server did not answer; this source is unavailable for now",
        "retryable": True,
        "service": server,
    }
    content = spotlight(_dump({"ok": False, "error": error}), source=tool)
    return content, ToolArtifact(tool=tool, ok=False, error=error, tokens=count_tokens(content))


class McpTool(BaseTool):
    """A tool on an MCP server, called through a connected ``mcp.Client``. Built by ``McpTools``.

    ``args_schema`` is the server's ``inputSchema`` (a JSON schema: LangChain passes the arguments through and the
    server validates them). ``metadata`` has the ``access`` and ``domain`` that per-agent filtering reads; access
    comes from *which server* served the tool, not from its annotations (those are hints, M1)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Any  # mcp.Client (connected; McpTools owns its lifetime)
    server: str
    timeout_seconds: float | None = None
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"
    # A refused call (ToolException) becomes a ToolMessage with status="error" and no artifact, like InvalidArguments.
    handle_tool_error: bool | str | Callable[[ToolException], ToolExceptionHandlerOutput] | None = True

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("MCP tools are async only: use ainvoke")

    async def _arun(self, **kwargs: Any) -> tuple[str, ToolArtifact]:
        kwargs.pop("run_manager", None)
        arguments, meta = request_meta(kwargs, write=is_write_tool(self))
        try:
            result = await self.client.call_tool(self.name, arguments, read_timeout_seconds=self.timeout_seconds, meta=meta or None)
        except (MCPError, httpx2.TransportError, TimeoutError, OSError) as exc:
            # The detail stays in the log: an error message can quote the server's URL.
            log.warning("tool %s: %s MCP server did not answer (%s)", self.name, self.server, type(exc).__name__)
            return unavailable(self.name, self.server)
        content, artifact = from_call_result(self.name, result)
        if artifact is None:
            raise ToolException(content)
        return content, artifact
