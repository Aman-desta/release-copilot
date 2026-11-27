"""Spec for A7: risk-tiered approval routing, with a durable human in the loop.

YOUR PART is ``approvals.flow.wait_for_decision`` (the ``wait_*`` tests, which run it in a real one-node graph with
a checkpointer, and the acceptance tests at the end). Routing, the request step, the cards, ``wake_release`` and
the webhook are framework.

Acceptance (STORIES.md): kill the process while it waits for approval, restart, approve through the admin endpoint
-> the run continues from the checkpoint; a duplicate callback is a no-op; rejection ends the run with the CR in
state New.
"""

import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, TypedDict

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import ValidationError

from release_copilot.agents.assessment import ReleaseAssessment
from release_copilot.agents.run import run_config, run_context
from release_copilot.agents.supervisor import (
    build_supervisor,
    checkpoint_serializer,
    run_supervisor,
)
from release_copilot.approvals import flow as approval_flow
from release_copilot.approvals.flow import request_approvals
from release_copilot.approvals.model import (
    ApprovalRequest,
    ApprovalResult,
    Approver,
    approval_status,
)
from release_copilot.approvals.routing import ApproverNotFound, resolve_approvers
from release_copilot.approvals.webhook import create_app
from release_copilot.changes.flow import ChangeResult
from release_copilot.evidence.model import ReleaseEvidence
from release_copilot.integrations.models import Approval, ChangeRequest
from release_copilot.persistence.durable import WakeResult, wake_release
from release_copilot.risk.model import Factor, RiskAssessment
from release_copilot.risk.policy import SUPPORT_GROUP, ApprovalPolicy, load_policy
from tests.integrations_support import MOCK_BASE, Mocks
from tests.test_change_request import ChangeHarness, draft, risk_of
from tests.test_documents import assessment_for
from tests.test_durable import RELEASE, model_calls, pg  # noqa: F401  (pg: the Postgres fixture)
from tests.test_evidence import IDENTITY, collect, toolbox

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
APPROVALS = "/servicenow/api/now/table/sysapproval_approver"
CAB, APPSEC = "Change Advisory Board", "Application Security"
DANA, MARCUS, INES = "u-dana", "u-marcus", "u-ines"
POLICY = load_policy()


# ------------------------------------------------------------------------------------------------ helpers


class Clock:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


def tables(mocks: Mocks) -> dict[str, list[dict[str, Any]]]:
    return mocks.state.world("clean")["servicenow"]["tables"]


def approval_records(mocks: Mocks) -> list[dict[str, Any]]:
    return tables(mocks)["sysapproval_approver"]


def snow_writes(mocks: Mocks) -> list[dict[str, Any]]:
    return [r for r in mocks.calls("/servicenow") if r["method"] in ("POST", "PATCH", "PUT")]


def cards(mocks: Mocks, title: str) -> list[dict[str, Any]]:
    """Teams cards whose title starts with ``title``: the card's content, as sent."""
    found = []
    for n in mocks.state.notifications:
        card = n["payload"]["attachments"][0]["content"]
        if card["body"][0]["text"].startswith(title):
            found.append(card)
    return found


async def decide(mocks: Mocks, approval_sys_id: str, state: str, comments: str = "") -> dict[str, Any]:
    """The approver decides in ServiceNow (the mock's admin endpoint). Returns the callback event it would send."""
    async with httpx.AsyncClient(transport=mocks.transport(), base_url=MOCK_BASE) as client:
        response = await client.post(f"/_admin/servicenow/approvals/{approval_sys_id}", json={"state": state, "comments": comments})
        response.raise_for_status()
        return response.json()["event"]


_evidence: dict[str, ReleaseEvidence] = {}
_assessment: dict[str, ReleaseAssessment] = {}


async def evidence() -> ReleaseEvidence:
    if "clean" not in _evidence:
        _evidence["clean"] = await collect(Mocks())
    return _evidence["clean"]


async def assessment() -> ReleaseAssessment:
    if "clean" not in _assessment:
        _assessment["clean"] = await assessment_for("clean")
    return _assessment["clean"]


async def a_change(mocks: Mocks, **changes: Any) -> ChangeRequest:
    async with toolbox(mocks) as box:
        return await box.servicenow.create_change(draft(**changes))


async def asked(mocks: Mocks, groups: tuple[str, ...] = (SUPPORT_GROUP,), *, requested_at: datetime = NOW) -> ApprovalResult:
    """A change in ServiceNow with its approvers asked: the state ``approval_wait`` starts from."""
    change = await a_change(mocks)
    async with toolbox(mocks) as box:
        approvers = await resolve_approvers(box.servicenow, groups, await evidence())
        requested = []
        for a in approvers:
            record = await box.servicenow.request_approval(change.sys_id, a.user_sys_id, group_sys_id=a.group_sys_id)
            requested.append(a.model_copy(update={"approval_sys_id": record.sys_id}))
    request = ApprovalRequest(
        change_sys_id=change.sys_id, change_number=change.number, correlation_id=RELEASE, tier="moderate",
        approvers=tuple(requested), requested_at=requested_at, due_at=requested_at + timedelta(hours=24),
    )
    return ApprovalResult(status="waiting", request=request, reason="asked")


def approval_of(result: ApprovalResult, user: str) -> str:
    assert result.request is not None
    sys_id = next(a.approval_sys_id for a in result.request.approvers if a.user_sys_id == user)
    assert sys_id is not None
    return sys_id


class WaitState(TypedDict):
    approval: ApprovalResult


class Waiter:
    """``wait_for_decision`` in a real graph: one node that loops while waiting, a checkpointer, and a new process
    (a freshly built graph) for every invocation, so each wake is also a restart."""

    def __init__(self, mocks: Mocks, clock: Clock | None = None) -> None:
        self.mocks, self.clock = mocks, clock or Clock()
        self.saver = InMemorySaver(serde=checkpoint_serializer())
        self.config = {"configurable": {"thread_id": f"wait-{uuid.uuid4().hex[:6]}"}}

    async def _invoke(self, value: Any) -> dict[str, Any]:
        async with toolbox(self.mocks) as box:
            async def approval_wait(state: WaitState) -> dict:
                return {"approval": await approval_flow.wait_for_decision(box.servicenow, box.notifiers, state["approval"], self.clock())}

            graph = StateGraph(WaitState)
            graph.add_node("approval_wait", approval_wait)
            graph.add_edge(START, "approval_wait")
            graph.add_conditional_edges("approval_wait", lambda s: "approval_wait" if s["approval"].status == "waiting" else END, ["approval_wait", END])
            return await graph.compile(checkpointer=self.saver).ainvoke(value, self.config)  # type: ignore[arg-type]

    async def start(self, approval: ApprovalResult) -> dict[str, Any]:
        return await self._invoke({"approval": approval})

    async def wake(self, **why: Any) -> dict[str, Any]:
        return await self._invoke(Command(resume={"source": "test", **why}))


def waiting(out: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = out.get("__interrupt__") or ()
    return interrupts[0].value if interrupts else None


# ============================================================================================= routing


def test_the_policy_routes_each_tier_to_its_groups():
    routes = POLICY.approvals.routes
    assert routes["moderate"] == (SUPPORT_GROUP,) and routes["high"] == routes["very_high"] == (CAB, APPSEC)
    assert POLICY.approvals.sla_hours == 24


@pytest.mark.parametrize("routes", [
    {"low": ("a",), "moderate": (), "high": ("a",), "very_high": ("a",)},
    {"low": ("a",), "moderate": ("a",), "high": ("a", "a"), "very_high": ("a",)},
    {"low": ("a",), "moderate": ("a",), "high": ("a",)},
])
def test_a_route_with_nobody_or_a_group_twice_is_refused(routes):
    with pytest.raises(ValidationError):
        ApprovalPolicy(routes=routes)


@pytest.mark.parametrize(("tier", "names"), [
    ("low", ["Dana Reyes"]),  # only reached with conditions: a standard change asks nobody
    ("moderate", ["Dana Reyes"]),
    ("high", ["Marcus Bell", "Ines Ferreira"]),
    ("very_high", ["Marcus Bell", "Ines Ferreira"]),
])
async def test_each_tier_is_routed_to_its_managers(mock_env, tier, names):
    async with toolbox(Mocks()) as box:
        approvers = await resolve_approvers(box.servicenow, POLICY.approvals.groups_for(tier), await evidence())
    assert [a.name for a in approvers] == names
    assert all(a.approval_sys_id is None for a in approvers)


async def test_a_manager_of_two_groups_is_asked_once(mock_env):
    ev = await evidence()
    assert ev.service.support_group is not None
    marcus_runs_payments = ev.model_copy(update={"service": ev.service.model_copy(update={
        "support_group": ev.service.support_group.model_copy(update={"manager_sys_id": MARCUS})})})
    async with toolbox(Mocks()) as box:
        approvers = await resolve_approvers(box.servicenow, (SUPPORT_GROUP, CAB, APPSEC), marcus_runs_payments)
    assert [(a.user_sys_id, a.group) for a in approvers] == [(MARCUS, "Payments Engineering"), (INES, APPSEC)]


@pytest.mark.parametrize("group", ["Release Board That Does Not Exist", SUPPORT_GROUP])
async def test_nobody_to_ask_fails_closed(mock_env, group):
    ev = await evidence()
    no_support = ev.model_copy(update={"service": ev.service.model_copy(update={"support_group": None})})
    async with toolbox(Mocks()) as box:
        with pytest.raises(ApproverNotFound):
            await resolve_approvers(box.servicenow, (group,), no_support)


# ===================================================================================== approval_status


def approval(user: str, state: str, change: str = "c1", comments: str = "") -> Approval:
    return Approval(sys_id=f"a-{user}", change_sys_id=change, approver_sys_id=user, state=state, comments=comments)


def request_for(*users: str) -> ApprovalRequest:
    names = {DANA: "Dana Reyes", MARCUS: "Marcus Bell", INES: "Ines Ferreira"}
    return ApprovalRequest(
        change_sys_id="c1", change_number="CHG1", correlation_id=RELEASE, tier="high", requested_at=NOW, due_at=NOW + timedelta(hours=24),
        approvers=tuple(Approver(group="g", group_sys_id="g", user_sys_id=u, name=names[u]) for u in users),
    )


@pytest.mark.parametrize(("records", "outcome", "pending"), [
    ([approval(MARCUS, "requested"), approval(INES, "requested")], "pending", (MARCUS, INES)),
    ([approval(MARCUS, "approved"), approval(INES, "requested")], "pending", (INES,)),  # a partial approval
    ([approval(MARCUS, "approved"), approval(INES, "approved")], "approved", ()),
    ([approval(MARCUS, "approved"), approval(INES, "rejected")], "rejected", ()),  # one "no" is enough
    ([approval(MARCUS, "rejected"), approval(INES, "requested")], "rejected", (INES,)),
    ([approval(MARCUS, "approved")], "pending", (INES,)),  # a missing record is still owed a decision
    ([approval(MARCUS, "approved"), approval(INES, "approved", change="other")], "pending", (INES,)),  # another change's
    ([approval(MARCUS, "approved"), approval(INES, "approved"), approval(DANA, "rejected")], "approved", ()),  # not asked
])
def test_approval_status_rolls_up_the_required_approvers(records, outcome, pending):
    status = approval_status(request_for(MARCUS, INES), records)
    assert (status.outcome, status.pending) == (outcome, pending)


def test_a_rejection_keeps_the_approvers_comments():
    status = approval_status(request_for(MARCUS, INES), [approval(MARCUS, "approved"), approval(INES, "rejected", comments="Pen test first")])
    assert status.rejected == (INES,) and status.approved == (MARCUS,) and status.comments == ("Ines Ferreira: Pen test first",)


@pytest.mark.parametrize("status", ["waiting", "approved", "rejected"])
def test_an_asked_step_cant_exist_without_its_request(status):
    with pytest.raises(ValidationError, match="needs the request"):
        ApprovalResult(status=status)
    assert ApprovalResult(status=status, request=request_for(MARCUS)).request is not None


@pytest.mark.parametrize("status", ["not_required", "blocked", "skipped", "failed"])
def test_a_step_that_asked_nobody_needs_no_request(status):
    assert ApprovalResult(status=status).request is None


# ===================================================================================== the request step


async def request_step(mocks: Mocks, change: ChangeResult, risk: RiskAssessment | None = None, *, now: datetime = NOW) -> ApprovalResult:
    a = await assessment()
    async with toolbox(mocks) as box:
        with run_context(run_config("run-1", "release:" + RELEASE)):
            return await request_approvals(box, a, risk or risk_of(), change, POLICY.approvals, now)


async def test_a_moderate_change_asks_its_engineering_manager_and_sends_a_card(mock_env):
    m = Mocks()
    cr = await a_change(m)
    out = await request_step(m, ChangeResult(status="created", change=cr))
    assert out.status == "waiting" and out.request is not None and out.gaps == ()
    assert [(a.name, a.group) for a in out.request.approvers] == [("Dana Reyes", "Payments Engineering")]
    assert [(r["sysapproval"], r["approver"], r["state"]) for r in approval_records(m)] == [(cr.sys_id, DANA, "requested")]
    assert out.request.approvers[0].approval_sys_id == approval_records(m)[0]["sys_id"]
    assert (out.request.requested_at, out.request.due_at) == (NOW, NOW + timedelta(hours=24))
    [card] = cards(m, "Approval needed")
    assert cr.number in card["body"][0]["text"] and cr.sys_id in card["actions"][0]["url"]
    assert ("Approvers", "Dana Reyes (Payments Engineering)") in [(f["title"], f["value"]) for f in card["body"][2]["facts"]]


async def test_asking_twice_asks_nobody_twice(mock_env):
    m = Mocks()
    change = ChangeResult(status="created", change=await a_change(m))
    first, again = await request_step(m, change), await request_step(m, change)
    assert len(approval_records(m)) == 1
    assert first.request is not None and again.request is not None
    assert first.request.approvers[0].approval_sys_id == again.request.approvers[0].approval_sys_id


async def test_a_standard_change_needs_nobody(mock_env):
    m = Mocks()
    out = await request_step(m, ChangeResult(status="created", change=await a_change(m, type="standard", risk="4")), risk_of("low"))
    assert out.status == "not_required" and approval_records(m) == [] and m.state.notifications == []


@pytest.mark.parametrize(("change", "status"), [
    (ChangeResult(status="skipped", reason="the risk rules block this release"), "blocked"),
    (ChangeResult(status="blocked", reason="CHG0030099 is Canceled"), "blocked"),
    (ChangeResult(status="skipped", reason="no valid release document"), "skipped"),
    (ChangeResult(status="failed", reason="raising the change request failed"), "failed"),
])
async def test_without_a_change_to_approve_nobody_is_asked(mock_env, change, status):
    m = Mocks()
    blocked = risk_of("high", "block", blockers=(Factor(rule_id="blocking-security-alert", reason="r", block=True),))
    out = await request_step(m, change, blocked if "block this" in change.reason else risk_of())
    assert out.status == status and out.request is None
    assert snow_writes(m) == [] and m.state.notifications == []


async def test_a_security_blocker_never_reaches_an_approver(mock_env):
    m = Mocks()
    blocked = risk_of("high", "block", blockers=(Factor(rule_id="blocking-security-alert", reason="r", block=True),))
    out = await request_step(m, ChangeResult(status="locked", change=await a_change(m)), blocked)  # even with a change
    assert out.status == "blocked" and "blocking-security-alert" in out.reason and approval_records(m) == []


async def test_a_card_that_fails_is_a_gap_not_a_failure(mock_env):
    m = Mocks()
    m.fault("/notify/teams", status=500)
    out = await request_step(m, ChangeResult(status="created", change=await a_change(m)))
    assert out.status == "waiting" and len(approval_records(m)) == 1
    assert [(g.section, g.error_type) for g in out.gaps] == [("approval.notify", "UpstreamUnavailableError")]


async def test_an_approval_record_that_cant_be_written_fails_the_step(mock_env):
    m = Mocks()
    cr = await a_change(m)
    m.fault(APPROVALS, 503, method="POST")
    out = await request_step(m, ChangeResult(status="created", change=cr))
    assert out.status == "failed" and out.request is None and m.state.notifications == []
    assert [(g.section, g.retryable) for g in out.gaps] == [("approval", True)]


async def test_a_missing_group_fails_the_step_closed(mock_env):
    m = Mocks()
    tables(m)["sys_user_group"][:] = [g for g in tables(m)["sys_user_group"] if g["name"] != APPSEC]
    out = await request_step(m, ChangeResult(status="created", change=await a_change(m)), risk_of("high"))
    assert out.status == "failed" and [g.error_type for g in out.gaps] == ["ApproverNotFound"] and APPSEC in out.reason
    assert approval_records(m) == [], "nobody is asked when the route can't be completed"


# =================================================================================== wait_for_decision (YOUR PART)


async def test_wait_stops_at_an_interrupt_while_nobody_has_decided(mock_env):
    m = Mocks()
    asked_ = await asked(m)
    out = await Waiter(m).start(asked_)
    payload = waiting(out)
    assert payload is not None, "pending: the node must interrupt()"
    assert payload["kind"] == "approval" and payload["pending"] == ["Dana Reyes"] and payload["approved"] == []
    assert payload["approvals"] == {"Dana Reyes": approval_of(asked_, DANA)}
    assert out["approval"].status == "waiting"


async def test_wait_reads_servicenow_before_it_waits(mock_env):
    """Approved before the node ever ran (a fast approver, or a crash between asking and waiting): no wait at all."""
    m = Mocks()
    asked_ = await asked(m)
    await decide(m, approval_of(asked_, DANA), "approved")
    out = await Waiter(m).start(asked_)
    assert waiting(out) is None
    result: ApprovalResult = out["approval"]
    assert result.status == "approved" and result.decision is not None and result.decision.approved == (DANA,)
    assert result.request == asked_.request and result.reason == asked_.reason  # the rest of the state is kept


async def test_wait_finishes_when_a_wake_finds_the_approval(mock_env):
    m = Mocks()
    asked_ = await asked(m)
    w = Waiter(m)
    await w.start(asked_)
    await decide(m, approval_of(asked_, DANA), "approved")
    out = await w.wake()
    assert waiting(out) is None and out["approval"].status == "approved"


async def test_wait_ends_rejected_with_the_comments_and_the_change_back_in_new(mock_env):
    m = Mocks()
    asked_ = await asked(m)
    w = Waiter(m)
    await w.start(asked_)
    await decide(m, approval_of(asked_, DANA), "rejected", "Not during the freeze")
    out = await w.wake()
    result: ApprovalResult = out["approval"]
    assert waiting(out) is None and result.status == "rejected"
    assert result.decision is not None and result.decision.comments == ("Dana Reyes: Not during the freeze",)
    [change] = [c for c in tables(m)["change_request"] if c["correlation_id"] == RELEASE]
    assert (change["state"], change["approval"]) == ("-5", "rejected")


async def test_wait_keeps_waiting_through_a_partial_approval(mock_env):
    m = Mocks()
    asked_ = await asked(m, (CAB, APPSEC))
    w = Waiter(m)
    await w.start(asked_)
    await decide(m, approval_of(asked_, MARCUS), "approved")
    out = await w.wake()
    payload = waiting(out)
    assert payload is not None and (payload["approved"], payload["pending"]) == (["Marcus Bell"], ["Ines Ferreira"])
    assert out["approval"].status == "waiting" and out["approval"].decision.pending == (INES,)
    await decide(m, approval_of(asked_, INES), "approved")
    out = await w.wake()
    assert waiting(out) is None and out["approval"].status == "approved" and out["approval"].decision.approved == (MARCUS, INES)


async def test_the_wake_value_is_not_the_decision(mock_env):
    """Anyone who reaches the webhook can say "approved". Only ServiceNow's records decide."""
    m = Mocks()
    w = Waiter(m)
    await w.start(await asked(m))
    out = await w.wake(decision="approved", change_approval="approved")
    assert waiting(out) is not None and out["approval"].status == "waiting"


async def test_nothing_is_escalated_before_the_sla(mock_env):
    m = Mocks()
    clock = Clock()
    w = Waiter(m, clock)
    await w.start(await asked(m))
    clock.advance(hours=23, minutes=59)
    out = await w.wake(source="sla")
    assert cards(m, "Approval overdue") == [] and out["approval"].escalated is False


async def test_an_overdue_approval_is_escalated_once_on_a_wake(mock_env):
    m = Mocks()
    clock = Clock()
    w = Waiter(m, clock)
    await w.start(await asked(m))
    clock.advance(hours=24)
    out = await w.wake(source="sla")
    [card] = cards(m, "Approval overdue")
    assert "Dana Reyes" in card["body"][1]["text"]
    assert waiting(out) is not None and out["approval"].escalated is True, "escalated, and waiting again"
    clock.advance(hours=24)
    await w.wake(source="sla")
    assert len(cards(m, "Approval overdue")) == 1, "one escalation per run, however many wakes"


async def test_an_escalation_is_checkpointed_before_the_run_waits(mock_env):
    """Overdue on a pass that has to wait. A card sent before an interrupt() would be sent again on every resume,
    because the node runs again from its first line: the escalation must be its own finished pass."""
    m = Mocks()
    w = Waiter(m, Clock(NOW + timedelta(hours=30)))
    out = await w.start(await asked(m))  # requested at NOW, due at NOW + 24h: already overdue
    assert len(cards(m, "Approval overdue")) == 1 and waiting(out) is not None
    await w.wake()
    await w.wake(source="sla")
    assert len(cards(m, "Approval overdue")) == 1


async def test_a_partial_approval_past_the_sla_names_who_is_left(mock_env):
    m = Mocks()
    clock = Clock()
    asked_ = await asked(m, (CAB, APPSEC))
    w = Waiter(m, clock)
    await w.start(asked_)
    await decide(m, approval_of(asked_, MARCUS), "approved")
    clock.advance(hours=25)
    await w.wake()
    [card] = cards(m, "Approval overdue")
    assert "Ines Ferreira" in card["body"][1]["text"] and "Marcus Bell" not in card["body"][1]["text"]


async def test_a_failed_escalation_card_is_a_gap_and_is_not_resent(mock_env):
    m = Mocks()
    m.fault("/notify/teams", status=500)
    asked_ = await asked(m)
    w = Waiter(m, Clock(NOW + timedelta(hours=30)))
    await w.start(asked_)
    attempts = len(m.calls("/notify/teams"))
    assert attempts >= 1
    await w.wake(source="sla")
    assert len(m.calls("/notify/teams")) == attempts, "escalated once, even though the card didn't arrive"
    await decide(m, approval_of(asked_, DANA), "approved")
    result: ApprovalResult = (await w.wake())["approval"]
    assert result.status == "approved" and result.escalated is True
    assert [(g.section, g.error_type) for g in result.gaps] == [("approval.notify", "UpstreamUnavailableError")]


# ======================================================================================== wake and webhook


async def test_a_wake_must_say_something(mock_env):
    h = ApprovalHarness()
    async with h.graph(await h.scripted()) as graph:
        with pytest.raises(ValueError, match="empty"):
            await wake_release(graph, RELEASE, runs=h.runs, wake={})
        with pytest.raises(ValueError):
            await run_supervisor(graph, IDENTITY, run_id="run-1", thread_id="t", wake={})


class ApprovalHarness(ChangeHarness):
    def __init__(self) -> None:
        super().__init__()
        self.clock = Clock()

    @asynccontextmanager
    async def graph(self, scripted):
        async with toolbox(self.mocks) as box:
            yield build_supervisor(box, scripted.models, checkpointer=self.saver, documents=self.documents, change_policy=POLICY,
                                   change_requests=True, approvals=True, clock=self.clock)

    async def wake(self, scripted, release: str = RELEASE, **why: Any) -> WakeResult:
        async with self.graph(scripted) as graph:  # a new graph: the process that wakes is not the one that waited
            return await wake_release(graph, release, runs=self.runs, audit=self.audit, wake={"source": "test", **why})

    @asynccontextmanager
    async def webhook(self, scripted):
        async with self.graph(scripted) as graph:
            async def waker(release: str, wake: dict[str, Any]) -> WakeResult:
                return await wake_release(graph, release, runs=self.runs, audit=self.audit, wake=wake)

            transport = httpx.ASGITransport(app=create_app(waker))
            async with httpx.AsyncClient(transport=transport, base_url="http://copilot") as client:
                yield client


async def started(h: ApprovalHarness, scripted, run_id: str = "run-1"):
    first = await h.run(scripted, run_id=run_id)
    assert first.record is not None and first.record.status == "waiting", "the run stops to wait for its approver"
    assert first.result is not None and first.result.waiting is not None
    return first


async def test_a_moderate_release_waits_for_its_engineering_manager(mock_env):
    h = ApprovalHarness()
    scripted = await h.scripted()
    first = await started(h, scripted)
    assert first.result is not None and first.result.waiting is not None and first.result.approval is None
    assert first.result.waiting["pending"] == ["Dana Reyes"]
    assert first.record is not None and first.record.outcome["approval"] == "waiting" and first.record.finished_at is None
    [record] = approval_records(h.mocks)
    assert record["approver"] == DANA and len(cards(h.mocks, "Approval needed")) == 1
    events = [(e.tool, e.phase, e.actor) for e in await h.audit.events("run-1") if e.tool == "servicenow.request_approval"]
    assert events == [("servicenow.request_approval", "started", "release-copilot:approval_request"),
                      ("servicenow.request_approval", "succeeded", "release-copilot:approval_request")]
    again = await h.run(scripted)
    assert again.plan.action == "wait" and again.result is None, "running it again doesn't skip or repeat the wait"


async def test_kill_restart_approve_and_the_run_continues_from_its_checkpoint(mock_env):
    """The A7 acceptance: the waiting process is gone; a new one gets the callback and finishes the run."""
    h = ApprovalHarness()
    scripted = await h.scripted()
    first = await started(h, scripted)
    calls, writes = model_calls(scripted), len(snow_writes(h.mocks))
    assert first.result is not None and first.result.waiting is not None
    event = await decide(h.mocks, first.result.waiting["approvals"]["Dana Reyes"], "approved", "Ship it")
    async with h.webhook(scripted) as client:  # a new process
        response = await client.post("/webhooks/servicenow", json=event)
    assert response.status_code == 200 and response.json() | {"reason": ""} == {"result": "resumed", "reason": "", "run_id": "run-1", "status": "succeeded"}
    record = await h.runs.get("run-1")
    assert record is not None and record.status == "succeeded" and record.resumes == 0 and record.outcome["approval"] == "approved"
    assert model_calls(scripted) == calls, "no model call is repeated: only the approval step ran"
    assert len(snow_writes(h.mocks)) == writes, "nothing is written again: the change and the approval record exist once"
    assert len(approval_records(h.mocks)) == 1 and len(cards(h.mocks, "Approval needed")) == 1


async def test_a_duplicate_callback_is_a_no_op(mock_env):
    h = ApprovalHarness()
    scripted = await h.scripted()
    first = await started(h, scripted)
    assert first.result is not None and first.result.waiting is not None
    event = await decide(h.mocks, first.result.waiting["approvals"]["Dana Reyes"], "approved")
    async with h.webhook(scripted) as client:
        assert (await client.post("/webhooks/servicenow", json=event)).json()["result"] == "resumed"
        before = (len(h.mocks.calls("/servicenow")), model_calls(scripted), await h.runs.get("run-1"))
        duplicate = await client.post("/webhooks/servicenow", json=event)
    assert duplicate.status_code == 200 and duplicate.json()["result"] == "not_waiting"
    assert (len(h.mocks.calls("/servicenow")), model_calls(scripted), await h.runs.get("run-1")) == before


async def test_a_rejection_ends_the_run_with_the_change_in_new(mock_env):
    h = ApprovalHarness()
    scripted = await h.scripted()
    first = await started(h, scripted)
    assert first.result is not None and first.result.waiting is not None
    event = await decide(h.mocks, first.result.waiting["approvals"]["Dana Reyes"], "rejected", "Rollback plan is thin")
    woke = await h.wake(scripted, **event)
    assert woke.action == "resumed" and woke.record is not None and woke.record.status == "succeeded"
    assert woke.result is not None and woke.result.approval is not None and woke.result.approval.status == "rejected"
    assert woke.record.outcome["approval"] == "rejected"
    [change] = [c for c in tables(h.mocks)["change_request"] if c["correlation_id"] == RELEASE]
    assert (change["state"], change["approval"]) == ("-5", "rejected")


async def test_a_forged_callback_cannot_approve(mock_env):
    h = ApprovalHarness()
    scripted = await h.scripted()
    await started(h, scripted)
    forged = {"event": "approval.decided", "correlation_id": RELEASE, "decision": "approved", "change_approval": "approved"}
    async with h.webhook(scripted) as client:
        body = (await client.post("/webhooks/servicenow", json=forged)).json()
    assert (body["result"], body["status"]) == ("resumed", "waiting"), "it woke, read ServiceNow, and waits again"


async def test_the_sla_timer_escalates_once(mock_env):
    h = ApprovalHarness()
    scripted = await h.scripted()
    await started(h, scripted)
    h.clock.advance(hours=25)
    first = await h.wake(scripted, source="sla")
    assert first.action == "resumed" and first.record is not None and first.record.status == "waiting"
    assert len(cards(h.mocks, "Approval overdue")) == 1
    second = await h.wake(scripted, source="sla")
    assert second.action == "resumed" and len(cards(h.mocks, "Approval overdue")) == 1


async def test_a_callback_while_the_run_is_busy_asks_to_be_retried(mock_env):
    h = ApprovalHarness()
    scripted = await h.scripted()
    await started(h, scripted)
    async with h.webhook(scripted) as client, h.runs.lock(RELEASE):
        response = await client.post("/webhooks/servicenow", json={"event": "approval.decided", "correlation_id": RELEASE})
    assert response.status_code == 409 and response.headers["retry-after"] == "5"


@pytest.mark.parametrize(("body", "result"), [
    ({"event": "approval.decided", "correlation_id": "orders-api@9.9.9"}, "unknown"),
    ({"event": "change.updated", "correlation_id": RELEASE}, "ignored"),
    ({"event": "approval.decided"}, "ignored"),
])
async def test_callbacks_that_match_no_waiting_run_change_nothing(mock_env, body, result):
    h = ApprovalHarness()
    scripted = await h.scripted()
    async with h.webhook(scripted) as client:
        response = await client.post("/webhooks/servicenow", json=body)
    assert response.status_code == 200 and response.json()["result"] == result
    assert h.mocks.calls("/servicenow") == []


async def test_a_callback_for_a_finished_run_changes_nothing(mock_env):
    h = ApprovalHarness()
    scripted = await h.scripted()
    first = await started(h, scripted)
    assert first.result is not None and first.result.waiting is not None
    event = await decide(h.mocks, first.result.waiting["approvals"]["Dana Reyes"], "approved")
    assert (await h.wake(scripted, **event)).action == "resumed"
    later = await h.wake(scripted, source="sla")
    assert later.action == "not_waiting" and "finished" in later.reason


# ============================================================================================= Postgres

DB_URL = os.environ.get("RELEASE_COPILOT_TEST_DATABASE_URL")


@pytest.mark.skipif(not DB_URL, reason="RELEASE_COPILOT_TEST_DATABASE_URL not set")
async def test_postgres_kill_restart_approve(mock_env, pg):  # noqa: F811
    """The acceptance on the real checkpointer: the waiting state survives in Postgres, not in this process."""
    h = ApprovalHarness()
    h.saver, h.runs, h.audit, h.documents = pg.checkpointer, pg.runs, pg.audit, pg.documents  # type: ignore[assignment]
    scripted = await h.scripted()
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    first = await started(h, scripted, run_id)
    assert first.result is not None and first.result.waiting is not None
    event = await decide(h.mocks, first.result.waiting["approvals"]["Dana Reyes"], "approved")
    async with h.webhook(scripted) as client:
        assert (await client.post("/webhooks/servicenow", json=event)).json()["status"] == "succeeded"
        assert (await client.post("/webhooks/servicenow", json=event)).json()["result"] == "not_waiting"
    record = await pg.runs.get(run_id)
    assert record is not None and record.status == "succeeded" and record.outcome["approval"] == "approved"
