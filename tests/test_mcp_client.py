"""M2: the agents as MCP clients. The same tools over MCP must look, and decide, exactly like the direct tools.

The servers run in process (``mcp_client/loopback.py``): real HTTP app, real bearer auth, real schemas and
``_meta``, and every request in an empty contextvars context, so nothing reaches the server unless the client sends
it. Nothing listens on a port and nothing leaves the process.

Spec for :
- ``meta_*`` tests: ``adapter.request_meta``;
- ``result_*`` tests: ``adapter.from_call_result``;
- the ``parity_*``, ``context_*`` and ``acceptance_*`` tests call tools end to end, so they need both.
"""

import contextvars
import dataclasses
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import httpx2
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from mcp import Client
from mcp.client.oauth import AuthorizationRequiredError, BearerAuth
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ErrorData, TextContent

from release_copilot.agents.factory import worker_tools
from release_copilot.agents.report import tool_gaps
from release_copilot.agents.workers import WORKERS
from release_copilot.config import SettingsError, get_settings, load_settings
from release_copilot.evidence.index import EvidenceIndex
from release_copilot.guard.spotlight import spotlight
from release_copilot.integrations.context import correlation, mock_scenario
from release_copilot.mcp_client import McpTool, McpTools, RemoteEvidence, open_tools
from release_copilot.mcp_client.adapter import (
    from_call_result,
    request_meta,
    unavailable,
)
from release_copilot.mcp_client.loopback import serve_in_process
from release_copilot.mcp_client.source import http_client
from release_copilot.mcp_servers.bridge import (
    CORRELATION_META,
    IDEMPOTENCY_META,
    SCENARIO_META,
)
from release_copilot.tools.base import (
    IDEMPOTENCY_ARG,
    Evidence,
    ToolArtifact,
    count_tokens,
    tool_error,
)
from release_copilot.tools.toolbox import Toolbox
from tests.integrations_support import Mocks
from tests.test_mcp_servers import (
    BASE,
    CLIENTS,
    READ_TOOLS,
    REPO,
    TOKENS,
    direct,
    read_tool_calls,
)
from tests.test_mcp_servers import server as fake_auth_server

KEY = "run-7:call_abc"


@pytest.fixture
def mcp_env(mock_env):
    mock_env.setenv("RELEASE_COPILOT_MCP__CLIENTS", json.dumps(CLIENTS))
    mock_env.setenv("RELEASE_COPILOT_MCP__KNOWLEDGE_DIR", str(REPO / "knowledge"))
    get_settings.cache_clear()
    return mock_env


@pytest.fixture
def mocks() -> Mocks:
    return Mocks()


@pytest.fixture
async def box(mcp_env, mocks) -> AsyncIterator[Toolbox]:
    async with Toolbox.from_settings(get_settings(), transport=mocks.transport()) as b:
        yield b


def call(name: str, args: dict[str, Any], call_id: str = "call-1") -> dict[str, Any]:
    return {"type": "tool_call", "name": name, "args": args, "id": call_id}


@asynccontextmanager
async def mcp_tools(box: Toolbox, *servers: str, settings=None) -> AsyncIterator[McpTools]:
    s = settings or get_settings()
    names = servers or ("devops-evidence",)
    async with serve_in_process(box, s, servers=names) as endpoints, McpTools.connect(s, servers=names, endpoints=endpoints) as tools:  # type: ignore[arg-type]
        yield tools


def tool_named(source: Any, name: str) -> Any:
    return next(t for t in source.all_tools() if t.name == name)


def ok_result(evidence: list[dict[str, Any]], *, data: Any = None, truncated: bool = False, text: str = "content") -> CallToolResult:
    structured = {"data": data if data is not None else {"key": "PAY-102"}, "evidence": evidence, "truncated": truncated}
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured, is_error=False)


def error_result(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def envelope(error: dict[str, Any]) -> str:
    return json.dumps({"ok": False, "error": error}, separators=(",", ":"))


NOT_FOUND = {"error_type": "NotFoundError", "message": "no such issue", "retryable": False, "service": "jira"}


# ======================================================================== meta_: request_meta ()


def test_meta_a_write_sends_its_key_in_meta_not_in_the_arguments():
    args, meta = request_meta({"key": "PAY-102", "text": "hi", IDEMPOTENCY_ARG: KEY}, write=True)
    assert args == {"key": "PAY-102", "text": "hi"}
    assert meta == {IDEMPOTENCY_META: KEY}


@pytest.mark.parametrize("bad", [None, "", "   ", 42])
def test_meta_a_write_without_a_usable_key_is_a_bug_and_sends_nothing(bad):
    args = {"key": "PAY-102", "text": "hi"} | ({} if bad is None else {IDEMPOTENCY_ARG: bad})
    with pytest.raises(ValueError):
        request_meta(args, write=True)


def test_meta_a_read_goes_as_the_model_sent_it():
    args, meta = request_meta({"key": "PAY-102", IDEMPOTENCY_ARG: "model-made"}, write=False)
    assert args == {"key": "PAY-102", IDEMPOTENCY_ARG: "model-made"}, "not special for a read: the server refuses it"
    assert meta == {}


def test_meta_the_run_context_travels_in_meta():
    with correlation("run-42"), mock_scenario("critical_cve"):
        _, read_meta = request_meta({"key": "PAY-102"}, write=False)
        _, write_meta = request_meta({"key": "PAY-102", IDEMPOTENCY_ARG: KEY}, write=True)
    assert read_meta == {CORRELATION_META: "run-42", SCENARIO_META: "critical_cve"}
    assert write_meta == {IDEMPOTENCY_META: KEY, CORRELATION_META: "run-42", SCENARIO_META: "critical_cve"}


def test_meta_only_what_is_set():
    with correlation("run-42"):
        assert request_meta({}, write=False)[1] == {CORRELATION_META: "run-42"}
    with mock_scenario("critical_cve"):
        assert request_meta({}, write=False)[1] == {SCENARIO_META: "critical_cve"}


def test_meta_never_changes_the_model_s_tool_call():
    original = {"key": "PAY-102", "text": "hi", IDEMPOTENCY_ARG: KEY}
    snapshot = dict(original)
    args, _ = request_meta(original, write=True)
    assert original == snapshot
    args["key"] = "changed"
    assert original["key"] == "PAY-102"
    read_args, _ = request_meta(original, write=False)
    assert read_args is not original


# ======================================================================== result_: from_call_result ()


def test_result_success_rebuilds_the_artifact():
    evidence = [{"id": "jira:PAY-102", "url": "http://jira/PAY-102"}, {"id": "jira:comment:PAY-102:1", "url": None}]
    content, artifact = from_call_result("jira_get_issue", ok_result(evidence, data={"key": "PAY-102", "n": [1, 2]}, text="<the text>"))
    assert content == "<the text>"
    assert isinstance(artifact, ToolArtifact)
    assert (artifact.tool, artifact.ok, artifact.error, artifact.truncated) == ("jira_get_issue", True, None, False)
    assert artifact.evidence == [Evidence("jira:PAY-102", "http://jira/PAY-102"), Evidence("jira:comment:PAY-102:1", None)]
    assert artifact.objects == [RemoteEvidence(id="jira:PAY-102", url="http://jira/PAY-102"), RemoteEvidence(id="jira:comment:PAY-102:1")]
    assert artifact.view == {"key": "PAY-102", "n": [1, 2]}
    assert artifact.tokens == count_tokens("<the text>")


def test_result_success_keeps_the_order_and_the_truncation_flag():
    evidence = [{"id": f"gh:commit:{i}", "url": None} for i in (3, 1, 2)]
    _, artifact = from_call_result("github_compare", ok_result(evidence, truncated=True))
    assert artifact is not None and artifact.truncated is True
    assert [e.id for e in artifact.evidence] == ["gh:commit:3", "gh:commit:1", "gh:commit:2"]
    assert [o.id for o in artifact.objects] == ["gh:commit:3", "gh:commit:1", "gh:commit:2"]


def test_result_success_with_no_evidence():
    _, artifact = from_call_result("azure_slots", ok_result([]))
    assert artifact is not None and artifact.ok and artifact.evidence == [] and artifact.objects == []


def test_result_the_index_takes_a_rebuilt_artifact():
    evidence = [{"id": "jira:PAY-102", "url": "http://jira/PAY-102"}, {"id": "jira:PAY-103", "url": None}]
    _, artifact = from_call_result("jira_release_issues", ok_result(evidence))
    assert artifact is not None
    index = EvidenceIndex.from_artifacts([artifact])
    assert index.ids == ("jira:PAY-102", "jira:PAY-103")
    entry = index.get("jira:PAY-102")
    assert entry is not None and entry.url == "http://jira/PAY-102" and entry.source == "jira"


def test_result_content_is_every_text_block_joined():
    result = ok_result([])
    result.content = [TextContent(type="text", text="one"), TextContent(type="text", text="two")]
    content, artifact = from_call_result("azure_slots", result)
    assert content == "one\ntwo" and artifact is not None and artifact.tokens == count_tokens("one\ntwo")


def test_result_a_success_without_structured_content_is_a_server_bug():
    with pytest.raises(ValueError):
        from_call_result("azure_slots", CallToolResult(content=[TextContent(type="text", text="x")], is_error=False))


def test_result_a_failure_of_the_tool_is_a_failed_artifact():
    text = spotlight(envelope(NOT_FOUND), source="jira_get_issue")
    content, artifact = from_call_result("jira_get_issue", error_result(text))
    assert content == text, "the model reads the same error JSON as in direct mode"
    assert artifact == ToolArtifact(tool="jira_get_issue", ok=False, error=NOT_FOUND, tokens=count_tokens(text))


def test_result_a_retryable_failure_keeps_retryable():
    error = {"error_type": "RateLimited", "message": "slow down", "retryable": True, "service": "github"}
    _, artifact = from_call_result("github_compare", error_result(spotlight(envelope(error), source="github_compare")))
    assert artifact is not None and artifact.error == error and artifact.ok is False


@pytest.mark.parametrize(
    "text",
    [
        "Unknown tool: nope",  # the SDK's own error
        "Error executing tool jira_get_issue: 1 validation error for Strict\nkey\n  Field required",  # invalid arguments
        tool_error("MissingIdempotencyKey", "send _meta"),  # the bridge's refusal: not spotlighted, the tool never ran
        envelope(NOT_FOUND),  # the right JSON, but not inside this tool's spotlight block
    ],
    ids=["unknown-tool", "invalid-arguments", "refusal", "bare-envelope"],
)
def test_result_a_refused_call_has_no_artifact(text):
    content, artifact = from_call_result("jira_get_issue", error_result(text))
    assert (content, artifact) == (text, None)


@pytest.mark.parametrize(
    "text",
    [
        spotlight(envelope(NOT_FOUND), source="github_compare"),  # another tool's block
        spotlight("not json at all", source="jira_get_issue"),
        spotlight(json.dumps({"ok": True, "data": {}}), source="jira_get_issue"),
        spotlight(json.dumps({"ok": True, "error": NOT_FOUND}), source="jira_get_issue"),
        spotlight(json.dumps({"ok": False, "error": "a string"}), source="jira_get_issue"),
        spotlight(json.dumps(["ok", False]), source="jira_get_issue"),
        "prefix " + spotlight(envelope(NOT_FOUND), source="jira_get_issue"),
    ],
    ids=["other-tool", "not-json", "ok-true", "ok-true-with-error", "error-not-a-dict", "not-an-object", "not-exactly-the-block"],
)
def test_result_text_that_only_looks_like_a_tool_failure_is_not_a_gap(text):
    assert from_call_result("jira_get_issue", error_result(text)) == (text, None)


# ======================================================================== listing and filtering (framework)


async def test_the_agents_connect_to_the_evidence_server_only(box):
    async with mcp_tools(box) as tools:
        assert {t.name for t in tools.all_tools()} == READ_TOOLS
        assert tools.tools(access=("read", "write")) == tools.tools(), "least privilege: no itsm session, no write tool"


async def test_access_comes_from_the_server_and_domain_from_the_name(box):
    async with mcp_tools(box, "devops-evidence", "itsm") as tools:
        by_name = {t.name: t for t in tools.all_tools()}
        assert (by_name["jira_add_comment"].metadata or {})["access"] == "write"
        assert {t.name for t in tools.tools()} == READ_TOOLS
        assert [t.name for t in tools.tools(domains={"jira"}, access=("write",))] == ["jira_add_comment"]
        assert {(t.metadata or {})["domain"] for t in tools.tools()} == {"jira", "github", "sonar", "azure", "servicenow"}
        with pytest.raises(ValueError, match="unknown tool domains"):
            tools.tools(domains={"jenkins"})


async def test_the_model_is_offered_the_same_tools(box):
    async with mcp_tools(box) as tools:
        for lc in box.tools():
            remote = tool_named(tools, lc.name)
            assert isinstance(remote, McpTool) and remote.description == lc.description
            sees = lc.tool_call_schema.model_json_schema()
            schema = remote.tool_call_schema
            assert isinstance(schema, dict)
            assert set(schema["properties"]) == set(sees["properties"])
            assert set(schema.get("required", [])) == set(sees.get("required", []))


async def test_per_agent_filtering_is_the_same_over_mcp(box):
    async with mcp_tools(box, "devops-evidence", "itsm") as tools:
        for spec in WORKERS.values():
            assert [t.name for t in worker_tools(spec, tools)] == [t.name for t in worker_tools(spec, box)] == list(spec.tools)
        with pytest.raises(ValueError, match="no read-only tools"):
            worker_tools(dataclasses.replace(WORKERS["jira"], tools=("jira_release_issues", "jira_add_comment")), tools)


def test_two_servers_serving_one_name_is_refused():
    a = McpTool(name="jira_get_issue", description="", args_schema={"type": "object"}, client=None, server="devops-evidence")
    with pytest.raises(ValueError, match="duplicate"):
        McpTools([a, a.model_copy()])


async def test_open_tools_direct_is_the_toolbox_itself(box):
    async with open_tools(get_settings(), box) as tools:
        assert tools is box


async def test_open_tools_mcp_loopback(box):
    settings = get_settings().model_copy(update={"mcp": get_settings().mcp.model_copy(update={"tools_transport": "mcp"})})
    async with open_tools(settings, box, loopback=True) as tools:
        assert isinstance(tools, McpTools) and {t.name for t in tools.tools()} == READ_TOOLS


# ======================================================================== auth and config (framework)


async def test_a_token_the_server_refuses_fails_at_connect_not_in_the_middle_of_a_run(box):
    srv = fake_auth_server("devops-evidence", box)
    app = srv.streamable_http_app()
    async with srv.session_manager.run():
        for token in ("rcmcp_not-a-token", TOKENS["writer"]):  # unknown; and known without evidence:read
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url=BASE, auth=BearerAuth(token)) as http:
                with pytest.raises((AuthorizationRequiredError, MCPError)):
                    async with McpTools.connect(get_settings(), endpoints={"devops-evidence": (f"{BASE}/mcp", http)}):
                        pass


def test_the_http_client_needs_a_token(mcp_env):
    with pytest.raises(ValueError, match="client_token"):
        http_client(get_settings())


def test_mcp_transport_needs_a_client_token(mcp_env):
    mcp_env.setenv("RELEASE_COPILOT_MCP__TOOLS_TRANSPORT", "mcp")
    with pytest.raises(SettingsError):
        load_settings()
    mcp_env.setenv("RELEASE_COPILOT_MCP__CLIENT_TOKEN", TOKENS["copilot"])
    settings = load_settings()
    assert settings.mcp.tools_transport == "mcp" and settings.mcp.client_token is not None
    assert TOKENS["copilot"] not in repr(settings.mcp), "a secret"


# ======================================================================== failures the transport adds (framework)


class DownClient:
    """A session whose server stopped answering."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    async def call_tool(self, *args: Any, **kwargs: Any) -> CallToolResult:
        raise self.exc


@pytest.mark.parametrize("exc", [httpx2.ConnectError("refused"), httpx2.ReadTimeout("slow"), MCPError.from_error_data(ErrorData(code=-32001, message="timed out"))])
async def test_a_server_that_does_not_answer_is_a_retryable_gap(exc):
    tool = McpTool(name="azure_slots", description="", args_schema={"type": "object"}, client=DownClient(exc), server="devops-evidence",
                   metadata={"access": "read", "domain": "azure"})
    message = await tool.ainvoke(call("azure_slots", {}))
    assert isinstance(message.artifact, ToolArtifact) and message.artifact.ok is False
    error = message.artifact.error
    assert error is not None and (error["error_type"], error["retryable"]) == ("McpUnavailable", True)
    ai = AIMessage(content="", tool_calls=[{"name": "azure_slots", "args": {}, "id": "call-1"}])
    [gap] = tool_gaps("deploy", [ai, message])
    assert (gap.kind, gap.source, gap.retryable) == ("unavailable", "azure", True)
    assert message.content == unavailable("azure_slots", "devops-evidence")[0]


# ======================================================================== parity_: same tool, both transports


def comparable(message: ToolMessage) -> dict[str, Any]:
    a = message.artifact
    assert isinstance(a, ToolArtifact)
    return {"content": message.content, "status": message.status, "ok": a.ok, "evidence": a.evidence, "error": a.error,
            "truncated": a.truncated, "view": a.view, "tokens": a.tokens}


async def test_parity_every_read_tool_returns_the_same_message(box):
    calls = await read_tool_calls(box)
    async with mcp_tools(box) as tools:
        for name, args in calls.items():
            here = await direct(box, name, **args)
            there = await tool_named(tools, name).ainvoke(call(name, args, "direct-1"))
            assert comparable(there) == comparable(here), name
            assert there.artifact.ok, name
            assert EvidenceIndex.from_artifacts([there.artifact]).ids == EvidenceIndex.from_artifacts([here.artifact]).ids, name


async def test_parity_a_failing_source_is_the_same_gap(box, mocks):
    mocks.fault("/sonar", 503)
    async with mcp_tools(box) as tools:
        args = {"branch": "release/2.4.0", "compare_to": "release/2.3.1"}
        here = await direct(box, "sonar_quality", **args)
        there = await tool_named(tools, "sonar_quality").ainvoke(call("sonar_quality", args, "direct-1"))
    assert comparable(there) == comparable(here) and here.artifact.ok is False
    ai = AIMessage(content="", tool_calls=[{"name": "sonar_quality", "args": args, "id": "direct-1"}])
    assert tool_gaps("quality", [ai, there]) == tool_gaps("quality", [ai, here])


async def test_parity_a_missing_item_is_the_same_gap(box):
    async with mcp_tools(box) as tools:
        here = await direct(box, "jira_get_issue", key="PAY-999")
        there = await tool_named(tools, "jira_get_issue").ainvoke(call("jira_get_issue", {"key": "PAY-999"}, "direct-1"))
    assert comparable(there) == comparable(here)
    ai = AIMessage(content="", tool_calls=[{"name": "jira_get_issue", "args": {"key": "PAY-999"}, "id": "direct-1"}])
    [gap] = tool_gaps("jira", [ai, there])
    assert gap.kind == "missing"


async def test_parity_invalid_arguments_are_refused_with_no_artifact_in_both(box):
    async with mcp_tools(box) as tools:
        bad = {"key": "PAY-1 OR 1=1"}
        here = await direct(box, "jira_get_issue", **bad)
        there = await tool_named(tools, "jira_get_issue").ainvoke(call("jira_get_issue", bad))
    assert here.artifact is None and there.artifact is None
    assert here.status == there.status == "error"
    assert there.content, "the model is told why"


async def test_parity_a_write_is_posted_once_per_key(box, mocks):
    async with mcp_tools(box, "devops-evidence", "itsm") as tools:
        comment = tool_named(tools, "jira_add_comment")
        args = {"key": "PAY-102", "text": "Release 2.4.0 is in CAB review.", IDEMPOTENCY_ARG: KEY}
        first = await comment.ainvoke(call("jira_add_comment", args))
        again = await comment.ainvoke(call("jira_add_comment", args, "call-2"))  # a replay: the graph's key is the same
        other = await comment.ainvoke(call("jira_add_comment", {**args, IDEMPOTENCY_ARG: "run-7:call_def"}, "call-3"))
    assert all(isinstance(m.artifact, ToolArtifact) and m.artifact.ok for m in (first, again, other))
    posts = [r for r in mocks.calls("/jira") if r["method"] == "POST"]
    assert len(posts) == 2, "same key: posted once; another key: posted again"


async def test_parity_a_write_without_the_graph_s_key_sends_nothing(box, mocks):
    async with mcp_tools(box, "devops-evidence", "itsm") as tools:
        with pytest.raises(ValueError):
            await tool_named(tools, "jira_add_comment").ainvoke(call("jira_add_comment", {"key": "PAY-102", "text": "hi"}))
    assert not [r for r in mocks.calls("/jira") if r["method"] == "POST"]


# ======================================================================== context_: what crosses the boundary


PROBE: contextvars.ContextVar[str | None] = contextvars.ContextVar("probe", default=None)


async def test_context_the_loopback_is_a_process_boundary(mcp_env, mocks):
    """The guard for the context_ tests: in process, the server would inherit the caller's contextvars (the audit
    scope, say) unless the loopback cuts them off, the way a network does."""
    seen: list[str | None] = []

    class Probing(httpx.AsyncBaseTransport):  # runs on the server's side of the call
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            seen.append(PROBE.get())
            return await mocks.transport().handle_async_request(request)

    async with Toolbox.from_settings(get_settings(), transport=Probing()) as b, mcp_tools(b) as tools:
        token = PROBE.set("caller's")
        try:
            await tool_named(tools, "jira_get_issue").ainvoke(call("jira_get_issue", {"key": "PAY-102"}))
        finally:
            PROBE.reset(token)
    assert seen and set(seen) == {None}


async def test_context_a_call_without_meta_runs_in_the_default_scenario(box, mocks):
    """The bridge sets the scenario from _meta alone, so an ambient one never counts, even without the loopback."""
    async with mcp_tools(box) as tools, serve_in_process(box, get_settings(), servers=("devops-evidence",)) as endpoints:
        assert tools  # the sessions work; now a raw call, without the adapter's _meta
        url, http = endpoints["devops-evidence"]
        from mcp.client.streamable_http import streamable_http_client

        async with Client(streamable_http_client(url, http_client=http)) as raw:
            with mock_scenario("critical_cve"):
                await raw.call_tool("jira_get_issue", {"key": "PAY-102"})
    assert mocks.calls("/jira")[-1]["scenario"] == "clean", "the scenario leaked into the server without _meta"


async def test_context_the_mock_scenario_reaches_the_mocks(box, mocks):
    async with mcp_tools(box) as tools:
        with mock_scenario("critical_cve"):
            await tool_named(tools, "jira_get_issue").ainvoke(call("jira_get_issue", {"key": "PAY-102"}))
    assert mocks.calls("/jira")[-1]["scenario"] == "critical_cve"


async def test_context_a_production_server_ignores_the_scenario(box, mocks):
    prod = get_settings().model_copy(update={"env": "prod"})
    async with mcp_tools(box, settings=prod) as tools:
        with mock_scenario("critical_cve"):
            await tool_named(tools, "jira_get_issue").ainvoke(call("jira_get_issue", {"key": "PAY-102"}))
    assert mocks.calls("/jira")[-1]["scenario"] == "clean"


async def test_context_the_correlation_id_reaches_the_vendor(mcp_env, mocks):
    seen: list[tuple[str, str | None]] = []

    class Recording(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            seen.append((request.url.path, request.headers.get("X-Correlation-ID")))
            return await mocks.transport().handle_async_request(request)

    async with Toolbox.from_settings(get_settings(), transport=Recording()) as b, mcp_tools(b) as tools:
        with correlation("run-42"):
            await tool_named(tools, "azure_slots").ainvoke(call("azure_slots", {}))
    api_calls = [cid for path, cid in seen if "/management/" in path]
    assert api_calls and set(api_calls) == {"run-42"}


# ======================================================================== acceptance_: O2's decisions, both ways


async def test_acceptance_the_evals_decide_the_same_over_mcp(mock_env):
    """The story's acceptance: every O2 scenario, direct and over MCP, with the same scripted models. Same scores,
    same outcome, same writes, same tool calls. Not the same cost: over MCP the tool definitions keep the strict
    schema's ``additionalProperties: false`` and ``examples``, a few more tokens (and latency differs, of course)."""
    from tests.test_evals import SCENARIOS, Evaluated

    direct_report = await (await Evaluated(Mocks()).prepare(*SCENARIOS)).run(*SCENARIOS)
    mcp_report = await (await Evaluated(Mocks(), tools="mcp").prepare(*SCENARIOS)).run(*SCENARIOS)
    assert mcp_report.config.tools_transport == "mcp" and direct_report.config.tools_transport == "direct"

    def decisions(run: Any) -> dict[str, Any]:
        o = run.observation
        # Record ids are random, and OAuth token requests are plumbing whose timing interleaves differently.
        writes = [(r.method, re.sub(r"[0-9a-f]{32}", "ID", r.path)) for r in o.requests if r.method != "GET" and "/oauth2/" not in r.path]
        return {"scenario": o.scenario, "decision": o.decision, "tier": o.tier, "blockers": o.blockers, "approvers": o.approvers,
                "outcome": o.outcome, "production": o.production, "error": o.error, "citations": o.citations,
                "tools": o.tools, "writes": writes,
                "scores": {k: v for k, v in run.scores.items() if k not in ("cost_usd", "total_tokens", "latency_s")}}

    assert [decisions(r) for r in mcp_report.runs] == [decisions(r) for r in direct_report.runs]

