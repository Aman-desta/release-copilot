"""The approval step (A7): a subgraph after the change request, with a durable human in the loop.

    START -> approval_request --(waiting)--> approval_wait --(waiting: loop)--> approval_wait ...
                    |                              |
                    `--(no human / blocked / failed)`--(approved | rejected)--> END

- **approval_request** (code): who approves (``routing``), one ``sysapproval_approver`` record each (idempotent:
  ``request_approval`` returns an existing one), then a card to the channel. Its own node, so the records and the
  card are checkpointed before the run waits: waking up never asks anyone twice.
- **approval_wait** (YOUR PART, ``wait_for_decision``): read the decisions from ServiceNow; if none is final,
  ``interrupt()``. The run's process can then exit; the thread waits in the checkpointer (Postgres, P1) for as
  long as the approvers take. A **wake** (``durable.wake_release``: the ServiceNow webhook, or the SLA timer)
  resumes it with ``Command(resume=...)``; the node runs again from its first line and reads ServiceNow again.
  Still pending (a partial approval) loops back to wait again.

The resume value only says *why* the run woke up ("a callback came", "the SLA timer fired"). It is never the
decision: anyone who can reach the webhook could send "approved". The decision is what ServiceNow says when the
node reads it, so a forged, duplicated or out-of-order callback can at most cause one extra read.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from release_copilot.agents.assessment import ReleaseAssessment
from release_copilot.agents.run import run_context
from release_copilot.approvals.model import (
    ApprovalRequest,
    ApprovalResult,
    approval_status,
    waiting_for,
)
from release_copilot.approvals.notices import (
    approval_request_notice,
    change_link,
    escalation_notice,
    send,
)
from release_copilot.approvals.routing import (
    ApproverNotFound,
    needs_approval,
    resolve_approvers,
)
from release_copilot.changes.flow import ChangeResult
from release_copilot.evidence.model import EvidenceGap
from release_copilot.integrations.audit import audit_details
from release_copilot.integrations.errors import IntegrationError
from release_copilot.integrations.notify import Notifier
from release_copilot.integrations.servicenow import ServiceNowClient
from release_copilot.risk.model import RiskAssessment
from release_copilot.risk.policy import ApprovalPolicy
from release_copilot.tools.toolbox import Toolbox

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


def _gap(kind: Literal["unavailable", "blocked"], error_type: str, message: str, *, retryable: bool = False, section: str = "approval") -> EvidenceGap:
    return EvidenceGap(source="agent", section=section, kind=kind, error_type=error_type, message=message, retryable=retryable)


# ------------------------------------------------------------------------------------------- request


async def request_approvals(
    box: Toolbox, assessment: ReleaseAssessment, risk: RiskAssessment, change: ChangeResult, policy: ApprovalPolicy, now: datetime
) -> ApprovalResult:
    """Ask the tier's approvers to approve the change (see the module docstring). Runs inside the node's run context."""
    if risk.decision == "block":
        rules = ", ".join(b.rule_id for b in risk.blockers)
        return ApprovalResult(status="blocked", reason=f"the risk rules block this release ({rules}): nothing is sent for approval")
    if change.status == "blocked":
        return ApprovalResult(status="blocked", reason=change.reason)
    if change.change is None:
        status: Literal["failed", "skipped"] = "failed" if change.status == "failed" else "skipped"
        return ApprovalResult(status=status, reason=f"no change request to approve: {change.reason}")
    cr = change.change
    if not needs_approval(cr):
        return ApprovalResult(status="not_required", reason=f"{cr.number} is a standard change: pre-approved, nobody is asked")

    try:
        approvers = await resolve_approvers(box.servicenow, policy.groups_for(risk.tier), assessment.evidence)
    except ApproverNotFound as exc:
        return ApprovalResult(status="failed", reason=str(exc), gaps=(_gap("blocked", "ApproverNotFound", str(exc)),))
    except IntegrationError as exc:
        message = f"looking up the approvers failed: {exc.message}"
        return ApprovalResult(status="failed", reason=message, gaps=(_gap("unavailable", type(exc).__name__, message, retryable=exc.retryable),))

    with audit_details(evidence_ids=[cr.evidence_id]):
        try:
            requested = [
                a.model_copy(update={"approval_sys_id": (await box.servicenow.request_approval(cr.sys_id, a.user_sys_id, group_sys_id=a.group_sys_id)).sys_id})
                for a in approvers
            ]
        except IntegrationError as exc:
            # Some records may exist: the next run's request_approval finds them instead of asking twice.
            message = f"requesting approval of {cr.number} failed: {exc.message}"
            return ApprovalResult(status="failed", reason=message, gaps=(_gap("unavailable", type(exc).__name__, message, retryable=exc.retryable),))
        request = ApprovalRequest(
            change_sys_id=cr.sys_id, change_number=cr.number, correlation_id=assessment.identity.correlation_id, tier=risk.tier,
            approvers=tuple(requested), requested_at=now, due_at=now + timedelta(hours=policy.sla_hours),
        )
        link = change_link(str(box.settings.servicenow.base_url), cr.sys_id)
        gaps = await send(box.notifiers, approval_request_notice(request, risk, link), section="approval.notify")
    names = ", ".join(f"{a.name} ({a.group})" for a in requested)
    return ApprovalResult(status="waiting", request=request, reason=f"{cr.number} waits for {names}", gaps=gaps)


# ------------------------------------------------------------------------------------------- YOUR PART


async def wait_for_decision(snow: ServiceNowClient, notifiers: list[Notifier], current: ApprovalResult, now: datetime) -> ApprovalResult:
    """One pass of the ``approval_wait`` node (YOUR PART). The contract is in tests/test_approvals.py.

    ``current`` is the step's state: ``status == "waiting"`` with its ``request`` set. Return the new state with
    ``current.model_copy(update=...)`` (keep the request, the gaps so far, and ``escalated`` unless you set it).

    1. **Read the decisions from ServiceNow, every time**: ``approval_status(request, await
       snow.approvals(request.change_sys_id))``. This node runs again from its first line on every wake, so this
       read is what sees a decision made while the process was down, or before the run ever waited.
    2. **Decided** (``approved`` / ``rejected``) -> return with ``status`` = the outcome and ``decision`` = the
       roll-up. No interrupt: the step is over.
    3. **Pending and overdue** (``now >= request.due_at``) **and not yet escalated** -> send the escalation card
       (``escalation_notice``, via ``send(..., section="approval.notify")``; add its gaps) and return
       ``status="waiting"``, ``escalated=True``, ``decision`` = the roll-up. **Do not interrupt in this pass**:
       code before an ``interrupt()`` runs again when the node resumes, so a card sent before waiting would be sent
       again on every wake. Returning ends the pass and checkpoints ``escalated=True``; the graph loops straight
       back to this node, which then waits.
    4. **Pending otherwise** -> ``interrupt(waiting_for(request, status))``. On the first pass that raises and
       the run stops here. On a resume it *returns* the wake value: ignore it (it is not the decision) and return
       ``status="waiting"`` with ``decision`` = the roll-up; the graph loops back and step 1 reads again.
    """
    if current.status != "waiting" or current.request is None:
        raise ValueError(f"wait_for_decision: expected status='waiting' with a request, got {current.status!r} and {current.request!r}")

    request = current.request
    decision = approval_status(request, await snow.approvals(request.change_sys_id))

    if decision.outcome in ("approved", "rejected"):
        return current.model_copy(update={"status": decision.outcome, "decision": decision})

    if now >= request.due_at and not current.escalated:
        gaps = await send(
            notifiers,
            escalation_notice(request, decision),
            section="approval.notify",
        )
        return current.model_copy(
            update={
                "escalated": True,
                "decision": decision,
                "status": "waiting",
                "gaps": current.gaps + gaps
            }
        )

    interrupt(waiting_for(request, decision))
    return current.model_copy(update={"status": "waiting", "decision": decision})  # the run resumes here, with a wake value that is not the decision


# --------------------------------------------------------------------------------------------- graph


class ApprovalState(TypedDict):
    assessment: ReleaseAssessment
    risk: RiskAssessment
    change: ChangeResult
    approval: ApprovalResult  # absent until approval_request has run (TypedDicts aren't checked at runtime)


class ApprovalOutput(TypedDict):
    approval: ApprovalResult


def _next(state: ApprovalState) -> str:
    return "approval_wait" if state["approval"].status == "waiting" else END


def build_approval_graph(box: Toolbox, policy: ApprovalPolicy, *, clock: Clock = utc_now) -> CompiledStateGraph:
    """The approval subgraph. Compiled without a checkpointer: as a supervisor node it uses the supervisor's (its
    interrupt then stops the whole run, and the thread shows it), and a test compiles it with its own."""

    async def approval_request(state: ApprovalState, config: RunnableConfig) -> dict:
        with run_context(config):
            return {"approval": await request_approvals(box, state["assessment"], state["risk"], state["change"], policy, clock())}

    async def approval_wait(state: ApprovalState, config: RunnableConfig) -> dict:
        with run_context(config):
            return {"approval": await wait_for_decision(box.servicenow, box.notifiers, state["approval"], clock())}

    graph = StateGraph(ApprovalState, output_schema=ApprovalOutput)
    graph.add_node("approval_request", approval_request)
    graph.add_node("approval_wait", approval_wait)
    graph.add_edge(START, "approval_request")
    graph.add_conditional_edges("approval_request", _next, ["approval_wait", END])
    graph.add_conditional_edges("approval_wait", _next, ["approval_wait", END])
    return graph.compile(name="approval")
