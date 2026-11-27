"""What the approval step records (A7). Plain pydantic: it is checkpointed while the run waits, for days if need be.

**ServiceNow is the system of record for decisions.** The run never stores "approved" because something told it so;
it reads the ``sysapproval_approver`` records and rolls them up (``approval_status``):

    any required approver rejected   -> rejected  (one "no" is enough; the change goes back to New)
    every required approver approved -> approved
    otherwise                        -> pending   (none yet, or some: a partial approval)

Records of people the copilot didn't ask (someone added an approver by hand) don't count either way: the route
decides who must approve, and an extra "yes" can't stand in for a missing one.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from release_copilot.evidence.model import EvidenceGap
from release_copilot.integrations.models import Approval
from release_copilot.risk.model import Tier

ApprovalOutcome = Literal["approved", "rejected", "pending"]
ApprovalStep = Literal[
    "not_required",  # a standard change: pre-approved, nobody asked
    "blocked",  # the risk rules block the release, or a person closed its change: nothing to approve
    "skipped",  # no change request to approve (no valid document)
    "failed",  # the change or the approval records couldn't be written; the next run tries again
    "waiting",  # approvers asked; the run is (or will be) interrupted until they decide
    "approved",
    "rejected",
]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Approver(_Frozen):
    group: str  # the group's name, e.g. "Change Advisory Board"
    group_sys_id: str
    user_sys_id: str  # the group's manager
    name: str  # for the cards: "Marcus Bell"
    approval_sys_id: str | None = None  # the sysapproval_approver record, once requested


class ApprovalRequest(_Frozen):
    change_sys_id: str
    change_number: str
    correlation_id: str
    tier: Tier
    approvers: tuple[Approver, ...] = Field(min_length=1)
    requested_at: datetime
    due_at: datetime  # requested_at + the policy's SLA: past it, the run escalates once

    def name_of(self, user_sys_id: str) -> str:
        return next((a.name for a in self.approvers if a.user_sys_id == user_sys_id), user_sys_id)


class ApprovalStatus(_Frozen):
    """The required approvers' decisions, as ServiceNow has them now."""

    outcome: ApprovalOutcome
    approved: tuple[str, ...] = ()  # user sys_ids, in route order
    rejected: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    comments: tuple[str, ...] = ()  # the rejecting approvers' comments, "Name: text"


class ApprovalResult(_Frozen):
    """The approval step's state, updated by each of its nodes."""

    status: ApprovalStep
    request: ApprovalRequest | None = None  # set from "waiting" on
    decision: ApprovalStatus | None = None  # the latest roll-up read from ServiceNow
    escalated: bool = False  # the SLA escalation was sent (at most once per run)
    reason: str = ""
    gaps: tuple[EvidenceGap, ...] = ()

    @model_validator(mode="after")
    def _asked_means_a_request(self) -> "ApprovalResult":
        # approval_wait reads the request on every pass: a run must never wait (or end decided) without knowing
        # whom it asked. Enforced here, not only by request_approvals, so no new code path can build that state.
        if self.status in ("waiting", "approved", "rejected") and self.request is None:
            raise ValueError(f"an approval step that is {self.status!r} needs the request it waits on")
        return self

    @property
    def decided(self) -> bool:
        return self.status in ("approved", "rejected")


def approval_status(request: ApprovalRequest, approvals: list[Approval]) -> ApprovalStatus:
    """Roll the approval records up into one outcome for the required approvers (see the module docstring)."""
    by_user = {a.approver_sys_id: a for a in approvals if a.change_sys_id == request.change_sys_id}
    approved, rejected, pending, comments = [], [], [], []
    for approver in request.approvers:
        record = by_user.get(approver.user_sys_id)
        state = record.state if record is not None else "requested"  # a missing record is still owed a decision
        if state == "approved":
            approved.append(approver.user_sys_id)
        elif state == "rejected":
            rejected.append(approver.user_sys_id)
            if record is not None and record.comments:
                comments.append(f"{approver.name}: {record.comments}")
        else:
            pending.append(approver.user_sys_id)
    outcome: ApprovalOutcome = "rejected" if rejected else "pending" if pending else "approved"
    return ApprovalStatus(outcome=outcome, approved=tuple(approved), rejected=tuple(rejected), pending=tuple(pending), comments=tuple(comments))


def waiting_for(request: ApprovalRequest, status: ApprovalStatus) -> dict[str, Any]:
    """The ``interrupt()`` payload: what the run waits on, for people and tools that read the thread.

    Plain JSON types, not models: it is stored in the checkpoint and shown by ``aget_state``, and nothing reads it
    back into the graph (the decision comes from ServiceNow, not from this payload).
    """
    return {
        "kind": "approval",
        "change": request.change_number,
        "correlation_id": request.correlation_id,
        "tier": request.tier,
        "pending": [request.name_of(u) for u in status.pending],
        "approved": [request.name_of(u) for u in status.approved],
        "approvals": {a.name: a.approval_sys_id for a in request.approvers},
        "due_at": request.due_at.isoformat(),
    }
