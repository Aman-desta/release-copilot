"""Spec for A6: the ServiceNow change request, mapped in code, raised idempotently, linked from Jira.

YOUR PART is ``changes.ensure.ensure_change_request`` (the ``ensure_*`` tests below, and the acceptance tests that
run the whole graph). The mapping, the Jira links and the graph node are framework.
"""

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from release_copilot.agents.run import run_config
from release_copilot.agents.supervisor import build_supervisor
from release_copilot.changes import flow as change_flow
from release_copilot.changes.ensure import (
    ChangeRequestClosed,
    changed_fields,
    editable,
    ensure_change_request,
)
from release_copilot.changes.flow import raise_change_request
from release_copilot.changes.jira import ensure_change_comments, idempotency_key
from release_copilot.changes.mapping import (
    build_change_draft,
    change_type,
    change_window,
    document_section,
    impact,
)
from release_copilot.config import get_settings
from release_copilot.documents.graph import DocumentResult
from release_copilot.documents.store import DocumentRecord
from release_copilot.integrations.clients import jira_client, servicenow_client
from release_copilot.integrations.errors import (
    ConflictError,
    InvalidRequestError,
    UpstreamUnavailableError,
)
from release_copilot.integrations.models import ChangeRequestDraft
from release_copilot.risk.model import Factor, RiskAssessment
from release_copilot.risk.policy import load_policy
from release_copilot.tools.jira import comment_footer, has_comment_footer
from tests.integrations_support import Mocks
from tests.test_documents import assessment_for
from tests.test_durable import RELEASE, Crash, Harness
from tests.test_evidence import toolbox

CHANGES = "/servicenow/api/now/table/change_request"


# ------------------------------------------------------------------------------------------------ helpers


def draft(**changes: Any) -> ChangeRequestDraft:
    start = datetime(2026, 11, 23, 19, 0, tzinfo=UTC)
    fields: dict[str, Any] = {
        "short_description": "Deploy payments-api 2.4.0 to production", "description": "Risk: Moderate.", "type": "normal",
        "risk": "3", "impact": "1", "cmdb_ci": "ci-payments-api", "assignment_group": "g-payments",
        "start_date": start, "end_date": start + timedelta(hours=1), "implementation_plan": "1. Deploy. 2. Swap.",
        "backout_plan": "Swap back to 2.3.1.", "test_plan": "Watch Http5xx for 30 minutes.", "justification": "Adds idempotent capture.",
        "correlation_id": RELEASE,
    }
    return ChangeRequestDraft(**(fields | changes))


def changes_in(mocks: Mocks, correlation_id: str = RELEASE) -> list[dict[str, Any]]:
    return [r for r in mocks.state.world("clean")["servicenow"]["tables"]["change_request"] if r.get("correlation_id") == correlation_id]


def requests(mocks: Mocks, method: str, path: str = CHANGES) -> list[dict[str, Any]]:
    return [r for r in mocks.calls(path) if r["method"] == method]


def a_user(mocks: Mocks) -> str:
    return mocks.state.world("clean")["servicenow"]["tables"]["sys_user"][0]["sys_id"]


class RecordBodies(httpx.AsyncBaseTransport):
    """Passes requests through and keeps the JSON body of each one sent with ``method``."""

    def __init__(self, inner: httpx.AsyncBaseTransport, method: str) -> None:
        self.inner, self.method, self.bodies = inner, method, []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == self.method:
            self.bodies.append(json.loads(request.content or b"null"))
        return await self.inner.handle_async_request(request)


class LoseResponse(httpx.AsyncBaseTransport):
    """The POST reaches ServiceNow and is processed; the answer never comes back (a timeout on the way back)."""

    def __init__(self, inner: httpx.AsyncBaseTransport, method: str = "POST") -> None:
        self.inner, self.method, self.left = inner, method, 1

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        if request.method == self.method and self.left:
            self.left -= 1
            raise httpx.ReadTimeout("the response was lost", request=request)
        return response


@asynccontextmanager
async def snow_for(mocks: Mocks, transport: httpx.AsyncBaseTransport | None = None):
    async with servicenow_client(get_settings(), transport=transport or mocks.transport()) as client:
        yield client


# ------------------------------------------------------------------------- ensure_change_request (YOUR PART)


async def test_ensure_creates_the_change_when_none_exists(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        out = await ensure_change_request(snow, draft())
    assert out.action == "created" and out.updated_fields == ()
    assert [r["sys_id"] for r in changes_in(m)] == [out.change.sys_id]
    assert changed_fields(draft(), out.change) == {}  # every field the draft sets is on the record
    assert (len(requests(m, "POST")), len(requests(m, "PATCH"))) == (1, 0)


async def test_ensure_again_sends_nothing(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        first = await ensure_change_request(snow, draft())
        again = await ensure_change_request(snow, draft())
    assert again.action == "unchanged" and again.change.sys_id == first.change.sys_id
    assert len(changes_in(m)) == 1
    assert (len(requests(m, "POST")), len(requests(m, "PATCH"))) == (1, 0)


async def test_ensure_updates_only_the_fields_that_differ(mock_env):
    m = Mocks()
    later = datetime(2026, 11, 24, 19, 0, tzinfo=UTC)
    patches = RecordBodies(m.transport(), "PATCH")
    async with snow_for(m, patches) as snow:
        first = await ensure_change_request(snow, draft())
        out = await ensure_change_request(snow, draft(backout_plan="Swap back; restore the Captures index.", start_date=later, end_date=later + timedelta(hours=1)))
    assert out.action == "updated" and out.change.sys_id == first.change.sys_id
    assert out.updated_fields == ("backout_plan", "end_date", "start_date")
    assert out.change.backout_plan == "Swap back; restore the Captures index." and out.change.start_date == later
    assert len(changes_in(m)) == 1 and (len(requests(m, "POST")), len(requests(m, "PATCH"))) == (1, 1)
    # Only what differs is sent: a field a person may have edited is never rewritten with the same draft value.
    assert patches.bodies == [{"backout_plan": "Swap back; restore the Captures index.",
                               "start_date": "2026-11-24 19:00:00", "end_date": "2026-11-24 20:00:00"}]


async def test_ensure_leaves_a_change_under_approval_alone(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        first = await ensure_change_request(snow, draft())
        await snow.request_approval(first.change.sys_id, a_user(m))  # A7 asked someone: it's theirs now
        out = await ensure_change_request(snow, draft(backout_plan="Something else."))
    assert out.action == "locked" and out.change.backout_plan == "Swap back to 2.3.1."
    assert out.change.approval == "requested" and not editable(out.change)
    assert (len(requests(m, "POST")), len(requests(m, "PATCH"))) == (1, 0)


async def test_ensure_leaves_a_change_past_new_alone_even_without_an_approval(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        await ensure_change_request(snow, draft())
        changes_in(m)[0]["state"] = "-4"  # a person moved it to Assess
        out = await ensure_change_request(snow, draft(test_plan="Something else."))
    assert out.action == "locked" and len(requests(m, "PATCH")) == 0


async def test_ensure_leaves_a_new_change_alone_once_approval_was_requested(mock_env):
    """Approval workflows can ask for approval while the change is still New: the approval decides, not only the state."""
    m = Mocks()
    async with snow_for(m) as snow:
        await ensure_change_request(snow, draft())
        changes_in(m)[0]["approval"] = "requested"  # state stays -5 (New)
        out = await ensure_change_request(snow, draft(test_plan="Something else."))
    assert out.action == "locked" and out.change.state == "-5" and len(requests(m, "PATCH")) == 0


@pytest.mark.parametrize("state", ["3", "4"])  # Closed, Canceled
async def test_ensure_refuses_when_a_person_closed_the_change(mock_env, state):
    m = Mocks()
    async with snow_for(m) as snow:
        await ensure_change_request(snow, draft())
        changes_in(m)[0]["state"] = state
        with pytest.raises(ChangeRequestClosed):
            await ensure_change_request(snow, draft())
    assert len(changes_in(m)) == 1 and (len(requests(m, "POST")), len(requests(m, "PATCH"))) == (1, 0)


async def test_ensure_never_picks_one_of_two_duplicates(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        await snow.create_change(draft())
        await snow.create_change(draft())  # made by hand, or by a buggy earlier version
        with pytest.raises(ConflictError):
            await ensure_change_request(snow, draft())
    assert len(changes_in(m)) == 2 and len(requests(m, "PATCH")) == 0


async def test_ensure_recovers_a_change_whose_answer_was_lost(mock_env):
    """The A6 acceptance, at the client: the POST was processed, the response timed out. One change, one POST."""
    m = Mocks()
    async with snow_for(m, LoseResponse(m.transport())) as snow:
        out = await ensure_change_request(snow, draft())
    assert out.action == "recovered"
    assert [r["sys_id"] for r in changes_in(m)] == [out.change.sys_id]
    assert len(requests(m, "POST")) == 1  # read again, never POSTed again
    assert len(requests(m, "GET")) == 2  # the lookup, and the look after the unknown outcome


async def test_ensure_reports_an_unknown_outcome_that_turned_out_not_to_happen(mock_env):
    m = Mocks()
    m.fault(CHANGES, 503, method="POST", times=1)  # refused before it was processed
    async with snow_for(m) as snow:
        with pytest.raises(UpstreamUnavailableError):
            await ensure_change_request(snow, draft())
    assert changes_in(m) == []
    assert len(requests(m, "POST")) == 1 and len(requests(m, "GET")) == 2  # looked again, didn't POST again


async def test_ensure_does_not_look_again_after_a_definite_refusal(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        with pytest.raises(InvalidRequestError):
            await ensure_change_request(snow, draft(cmdb_ci="no-such-ci"))  # 400: certainly not created
    assert changes_in(m) == [] and len(requests(m, "POST")) == 1 and len(requests(m, "GET")) == 1


# ----------------------------------------------------------------------------------------- changed_fields


def test_changed_fields_compares_in_servicenow_form_and_never_clears(mock_env):
    from release_copilot.integrations.models import ChangeRequest

    existing = ChangeRequest(
        sys_id="x", number="CHG1", short_description="Deploy payments-api 2.4.0 to production", description="Risk: Moderate.",
        type="normal", state="-5", risk="3", impact="1", approval="not requested", cmdb_ci="ci-payments-api",
        assignment_group="g-payments", correlation_id=RELEASE, start_date="2026-11-23 19:00:00", end_date="2026-11-23 20:00:00",  # type: ignore[arg-type]
        implementation_plan="1. Deploy. 2. Swap.", backout_plan="Swap back to 2.3.1.", test_plan="Watch Http5xx for 30 minutes.",
        justification="Adds idempotent capture.", close_notes="kept",
    )
    assert changed_fields(draft(), existing) == {}
    assert changed_fields(draft(risk="2", justification=""), existing) == {"risk": "2"}  # "" is not sent, so not cleared


# ---------------------------------------------------------------------------------------------- mapping


def risk_of(tier: str = "moderate", decision: str = "proceed", **kw: Any) -> RiskAssessment:
    return RiskAssessment(tier=tier, score=2, decision=decision, policy_version="2026-11-12", **kw)  # type: ignore[arg-type]


def record_of(markdown: str, status: str = "valid") -> DocumentRecord:
    return DocumentRecord(
        release=RELEASE, version=3, run_id="run-1", status=status, markdown=markdown,  # type: ignore[arg-type]
        content_key="k", evidence_fingerprint="f", created_at=datetime(2026, 11, 20, tzinfo=UTC),
    )


DOCUMENT = """# payments-api 2.4.0 release notes (draft)

Release 2.4.0, replacing 2.3.1 in production.

## Facts at a glance

| a | b |

## Summary

Adds idempotent capture [jira:PAY-102].

## Quality and security

The quality gate passes [fact:gate_status].

## Deployment and migration notes

One migration adds an index [gh:pr:412].

## Risks

- None.

## Rollback summary

Swap back to 2.3.1.
"""


@pytest.mark.parametrize(("tier", "decision", "expected"), [
    ("low", "proceed", "standard"),
    ("low", "proceed_with_conditions", "normal"),
    ("moderate", "proceed", "normal"),
    ("very_high", "proceed", "normal"),
])
def test_only_a_low_risk_unconditional_release_is_a_standard_change(tier, decision, expected):
    assert change_type(risk_of(tier, decision)) == expected


@pytest.mark.parametrize(("criticality", "expected"), [("1", "1"), ("2", "2"), ("3", "3"), ("", "3"), (None, "3"), (" 1 ", "1")])
def test_impact_follows_the_ci_criticality(criticality, expected):
    assert impact(criticality) == expected


@pytest.mark.parametrize(("after", "start"), [
    (datetime(2026, 11, 18, 10, 0, tzinfo=UTC), datetime(2026, 11, 19, 19, 0, tzinfo=UTC)),  # Wed -> Thu
    (datetime(2026, 11, 20, 10, 0, tzinfo=UTC), datetime(2026, 11, 23, 19, 0, tzinfo=UTC)),  # Fri -> Mon
    (datetime(2026, 11, 21, 23, 0, tzinfo=UTC), datetime(2026, 11, 23, 19, 0, tzinfo=UTC)),  # Sat -> Mon
    (datetime(2026, 11, 19, 1, 0, tzinfo=timezone(timedelta(hours=5))), datetime(2026, 11, 19, 19, 0, tzinfo=UTC)),  # Wed 20:00 UTC
])
def test_the_window_is_the_next_weekday_evening_in_utc(after, start):
    assert change_window(after) == (start, start + timedelta(hours=1))


def test_document_section_reads_one_section():
    assert document_section(DOCUMENT, "Rollback summary") == "Swap back to 2.3.1."
    assert document_section(DOCUMENT, "Summary") == "Adds idempotent capture [jira:PAY-102]."
    assert document_section(DOCUMENT, "No such section") == ""


async def test_the_draft_is_built_from_the_evidence_the_risk_and_the_document(mock_env):
    a = await assessment_for("clean")
    risk = risk_of("moderate", "proceed_with_conditions", conditions=("Every ticket in scope is Done",),
                   factors=(Factor(rule_id="critical-service", reason="Criticality 1", min_tier="moderate", evidence_ids=("snow:ci:payments-api",)),))
    d = build_change_draft(a, risk, record_of(DOCUMENT))
    assert d.short_description == "Deploy payments-api 2.4.0 to production" and d.correlation_id == RELEASE
    assert (d.type, d.risk) == ("normal", "3")
    ci, group = a.evidence.service.ci, a.evidence.service.support_group
    assert ci is not None and group is not None
    assert (d.cmdb_ci, d.assignment_group, d.impact) == (ci.sys_id, group.sys_id, impact(ci.business_criticality))
    assert (d.start_date, d.end_date) == change_window(a.evidence.collected_at)
    assert d.backout_plan == "Swap back to 2.3.1." and d.justification == "Adds idempotent capture [jira:PAY-102]."
    assert d.implementation_plan.startswith("1. Deploy 2.4.0") and d.implementation_plan.endswith("One migration adds an index [gh:pr:412].")
    assert d.test_plan.endswith("The quality gate passes [fact:gate_status].")
    for text in ("critical-service", "snow:ci:payments-api", "Every ticket in scope is Done", "not published"):
        assert text in d.description
    assert "version 3" not in d.description and "run-" not in d.description  # nothing per-run: re-runs send nothing
    assert build_change_draft(a, risk, record_of(DOCUMENT)) == d  # same inputs, same draft: re-runs update nothing


# ------------------------------------------------------------------------------------------- Jira links


async def test_each_ticket_is_commented_once(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        change = await snow.create_change(draft())
    async with jira_client(get_settings(), transport=m.transport()) as jira:
        first = await ensure_change_comments(jira, ["PAY-101", "PAY-102", "PAY-101"], change, RELEASE)
        again = await ensure_change_comments(jira, ["PAY-101", "PAY-102"], change, RELEASE)
        issue = await jira.get_issue("PAY-102")
    assert first == ("PAY-101", "PAY-102") and again == ()
    assert len([r for r in m.calls("/jira") if r["method"] == "POST" and r["path"].endswith("/comment")]) == 2
    assert change.number in issue.comments[-1].body_markdown and has_comment_footer(issue.comments[-1].body_markdown, idempotency_key(RELEASE))


async def test_a_ticket_with_the_marker_already_is_skipped(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        change = await snow.create_change(draft())
    async with jira_client(get_settings(), transport=m.transport()) as jira:
        await jira.add_comment("PAY-101", f"posted by an earlier run\n\n{comment_footer(idempotency_key(RELEASE))}")
        assert await ensure_change_comments(jira, ["PAY-101"], change, RELEASE) == ()
        assert await ensure_change_comments(jira, ["PAY-101"], change, "payments-api@9.9.9") == ("PAY-101",)  # another release


# ------------------------------------------------------------------------------------------- the node


async def node(mocks: Mocks, risk: RiskAssessment, document: DocumentResult):
    a = await assessment_for("clean")
    async with toolbox(mocks) as box:
        return await raise_change_request(box, a, risk, document, run_config("run-1", "release:" + RELEASE))


async def test_a_blocked_release_raises_no_change(mock_env):
    m = Mocks()
    blocked = risk_of("high", "block", blockers=(Factor(rule_id="blocking-security-alert", reason="r", block=True),))
    out = await node(m, blocked, DocumentResult(status="published", record=record_of(DOCUMENT)))
    assert out.status == "skipped" and "blocking-security-alert" in out.reason
    assert out.change is None and requests(m, "POST") == [] and requests(m, "GET") == []


@pytest.mark.parametrize("document", [
    DocumentResult(status="rejected", record=record_of(DOCUMENT, status="rejected")),
    DocumentResult(status="failed"),
])
async def test_no_valid_document_raises_no_change(mock_env, document):
    m = Mocks()
    out = await node(m, risk_of(), document)
    assert out.status == "skipped" and out.change is None and requests(m, "POST") == []


async def test_duplicates_block_the_node_without_failing_the_run(mock_env):
    m = Mocks()
    async with snow_for(m) as snow:
        await snow.create_change(draft())
        await snow.create_change(draft())
    out = await node(m, risk_of(), DocumentResult(status="published", record=record_of(DOCUMENT)))
    assert out.status == "blocked" and out.change is None
    assert [g.error_type for g in out.gaps] == ["ConflictError"] and "resolve" in out.reason


async def test_a_failed_create_is_a_retryable_gap(mock_env):
    m = Mocks()
    m.fault(CHANGES, 503, method="POST", times=1)
    out = await node(m, risk_of(), DocumentResult(status="published", record=record_of(DOCUMENT)))
    assert out.status == "failed" and [(g.error_type, g.retryable) for g in out.gaps] == [("UpstreamUnavailableError", True)]
    assert changes_in(m) == []


# ------------------------------------------------------------------------------------ acceptance (graph)


class ChangeHarness(Harness):
    @asynccontextmanager
    async def graph(self, scripted):
        async with toolbox(self.mocks) as box:
            yield build_supervisor(box, scripted.models, checkpointer=self.saver, documents=self.documents,
                                   change_policy=load_policy(), change_requests=True)


def comment_posts(mocks: Mocks) -> list[dict[str, Any]]:
    return [r for r in mocks.calls("/jira") if r["method"] == "POST" and r["path"].endswith("/comment")]


def crash_after(monkeypatch, name: str) -> dict[str, int]:
    """``changes.flow.<name>`` does its work, then the process dies before the change node's checkpoint."""
    real, left = getattr(change_flow, name), {"n": 1}

    async def crashing(*args, **kwargs):
        value = await real(*args, **kwargs)
        if left["n"] > 0:
            left["n"] -= 1
            raise Crash(f"killed after {name}")
        return value

    monkeypatch.setattr(change_flow, name, crashing)
    return left


async def test_the_change_request_is_raised_and_linked(mock_env):
    h = ChangeHarness()
    first = await h.run(await h.scripted(), run_id="run-1")
    change = first.result.change if first.result else None
    assert change is not None and change.status == "created" and change.change is not None
    keys = [i.key for i in first.result.assessment.evidence.tickets.issues or ()]  # type: ignore[union-attr]
    assert keys and change.commented == tuple(keys)
    assert first.record is not None and first.record.outcome["change_number"] == change.number
    events = [e for e in await h.audit.events("run-1") if e.tool == "servicenow.create_change"]
    assert [(e.phase, e.writes) for e in events] == [("started", None), ("succeeded", 1)]
    assert events[1].result == {"sys_id": change.change.sys_id, "number": change.number, "state": "-5"}  # the number, in the audit log
    assert events[0].actor == "release-copilot:change" and "snow:ci:payments-api" in events[0].evidence_ids


async def test_running_the_release_twice_leaves_one_change_request(mock_env):
    """The A6 acceptance, part 1: a re-run (a new attempt, a new thread) finds the change and changes nothing."""
    h = ChangeHarness()
    await h.run(await h.scripted(), run_id="run-1")
    second = await h.run(await h.scripted(), rerun=True, run_id="run-2")
    assert second.plan.action == "start" and second.plan.attempt == 2
    change = second.result.change if second.result else None
    assert change is not None and change.status == "unchanged" and change.commented == ()
    assert len(changes_in(h.mocks)) == 1 and len(requests(h.mocks, "POST")) == 1 and len(requests(h.mocks, "PATCH")) == 0
    assert second.record is not None and second.record.outcome["change_number"] == change.number


async def test_a_crash_after_the_post_then_a_resume_leaves_one_change_request(mock_env, monkeypatch):
    """The A6 acceptance, part 2: the change was created, the process died before the checkpoint. The resumed run
    re-runs the node; its evidence still says "no change yet", so only a query at write time prevents a second one."""
    crash_after(monkeypatch, "ensure_change_request")
    h = ChangeHarness()
    scripted = await h.scripted()
    with pytest.raises(Crash):
        await h.run(scripted, run_id="run-1")
    assert len(changes_in(h.mocks)) == 1

    resumed = await h.run(scripted)
    assert resumed.plan.action == "resume"
    change = resumed.result.change if resumed.result else None
    assert change is not None and change.status == "unchanged"
    assert resumed.result.assessment.evidence.service.existing_change is None  # type: ignore[union-attr]  (the stale snapshot)
    assert len(changes_in(h.mocks)) == 1 and len(requests(h.mocks, "POST")) == 1
    creates = [e for e in await h.audit.events("run-1") if e.tool == "servicenow.create_change"]
    assert [(e.phase, e.writes) for e in creates] == [("started", None), ("succeeded", 1)]
    assert change.commented and len(comment_posts(h.mocks)) == len(change.commented)  # linked once, by the resume


async def test_a_crash_after_the_comments_then_a_resume_comments_nothing_twice(mock_env, monkeypatch):
    crash_after(monkeypatch, "ensure_change_comments")
    h = ChangeHarness()
    scripted = await h.scripted()
    with pytest.raises(Crash):
        await h.run(scripted, run_id="run-1")
    posted = len(comment_posts(h.mocks))
    assert posted > 0

    resumed = await h.run(scripted)
    change = resumed.result.change if resumed.result else None
    assert change is not None and change.status == "unchanged" and change.commented == ()
    assert len(comment_posts(h.mocks)) == posted and len(changes_in(h.mocks)) == 1
