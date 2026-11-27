"""The cards the approval step sends (A7): "please approve" when it asks, and one escalation past the SLA.

A card is a pointer, not the approval: people decide in ServiceNow (the link), which records who decided and
when. Delivery is at least once (``notify.py``), and a failed card is a gap on the result, never a failed step:
the approval records exist either way, and ServiceNow notifies its approvers too.
"""

from collections.abc import Sequence

from release_copilot.approvals.model import ApprovalRequest, ApprovalStatus
from release_copilot.evidence.model import EvidenceGap
from release_copilot.integrations.notify import Notification, Notifier, notify_all
from release_copilot.risk.model import RiskAssessment


def change_link(servicenow_base_url: str, change_sys_id: str) -> str:
    return f"{servicenow_base_url.rstrip('/')}/nav_to.do?uri=change_request.do?sys_id={change_sys_id}"


def approval_request_notice(request: ApprovalRequest, risk: RiskAssessment, link: str) -> Notification:
    summary = (
        f"{request.correlation_id} is ready for approval. Risk {risk.tier.replace('_', ' ')} (score {risk.score}), "
        f"decision {risk.decision.replace('_', ' ')}."
    )
    if risk.conditions:
        summary += " Conditions: " + "; ".join(risk.conditions) + "."
    return Notification(
        title=f"Approval needed: {request.change_number} ({request.correlation_id})",
        summary=summary[:3000],
        severity="info",
        facts=(
            ("Change", request.change_number),
            ("Risk", risk.tier.replace("_", " ")),
            ("Approvers", ", ".join(f"{a.name} ({a.group})" for a in request.approvers)),
            ("Due", request.due_at.strftime("%Y-%m-%d %H:%M UTC")),
        ),
        link_text="Review in ServiceNow",
        link_url=link,
    )


def escalation_notice(request: ApprovalRequest, status: ApprovalStatus) -> Notification:
    waiting_on = ", ".join(request.name_of(u) for u in status.pending) or "nobody"
    return Notification(
        title=f"Approval overdue: {request.change_number} ({request.correlation_id})",
        summary=(
            f"{request.change_number} has waited past its approval SLA ({request.due_at.strftime('%Y-%m-%d %H:%M UTC')}). "
            f"Still waiting on {waiting_on}. The release can't go out until they decide."
        ),
        severity="warning",
        facts=(("Change", request.change_number), ("Waiting on", waiting_on)),
    )


async def send(notifiers: Sequence[Notifier], notification: Notification, *, section: str) -> tuple[EvidenceGap, ...]:
    """Send to every channel; each channel that failed is a gap (``section``), not an exception."""
    failed = {channel: exc for channel, exc in (await notify_all(notifiers, notification)).items() if exc is not None}
    return tuple(
        EvidenceGap(
            source="agent", section=section, kind="unavailable", error_type=type(exc).__name__,
            message=f"the {channel} card was not delivered: {exc.message}", retryable=exc.retryable,
        )
        for channel, exc in failed.items()
    )
