"""The cards the deploy step sends (A8). The change request is the record; a card tells people to look at it."""

from release_copilot.deploy.model import DeployResult
from release_copilot.integrations.notify import Notification

TITLES = {
    "rolled_back": "Rolled back",
    "rollback_failed": "Rollback FAILED",
    "unknown": "Deployment needs a person",
    "unverified": "Deployment unverified",
    "failed": "Deployment failed",
}
SEVERITY = {"rolled_back": "warning", "rollback_failed": "critical", "unknown": "critical", "unverified": "warning", "failed": "warning"}


def deploy_notice(result: DeployResult, *, correlation_id: str, change_number: str, link: str | None = None) -> Notification:
    """A card for an outcome a person should know about (``TITLES``). Not for ``deployed``: the closed change says it."""
    plan = result.plan
    facts: list[tuple[str, str]] = [("Change", change_number)]
    if plan is not None:
        facts += [("Release", plan.release), ("Previous release", plan.previous_release)]
    last = result.checks[-1] if result.checks else None
    if last is not None and last.reasons:
        facts.append(("Last health check", "; ".join(last.reasons)[:500]))
    return Notification(
        title=f"{TITLES[result.status]}: {correlation_id} ({change_number})",
        summary=result.reason[:3000] or TITLES[result.status],
        severity=SEVERITY[result.status],  # type: ignore[arg-type]
        facts=tuple(facts),
        link_text="Open the change in ServiceNow" if link else None,
        link_url=link,
    )
