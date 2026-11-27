"""Tell the tickets which change request ships them (A6): one comment per ticket, never twice.

Jira comments have no idempotency key, so each comment ends with the same footer the agents' ``jira_add_comment``
tool uses (D22): ``— posted by release-copilot · ref <digest>``, here with the key ``change-request:<correlation
id>``. A ticket that already has a comment with that footer is skipped. One footer format for the whole app also
means the tools hide these lines from the model when it reads the tickets, like every other footer.

As with the change itself, the check reads Jira **now** (``get_issue``), not the comments in the evidence: those
were read when the run started, before a crashed attempt may have posted.
"""

from collections.abc import Sequence

from release_copilot.integrations.jira import JiraClient
from release_copilot.integrations.models import RISK_LEVELS, ChangeRequest
from release_copilot.tools.jira import comment_footer, has_comment_footer


def idempotency_key(correlation_id: str) -> str:
    return f"change-request:{correlation_id}"


def comment_text(change: ChangeRequest, correlation_id: str) -> str:
    risk = RISK_LEVELS.get(change.risk, change.risk)
    return (
        f"Change request **{change.number}** covers this ticket: {change.short_description} "
        f"(risk {risk}, state {change.state_label}).\n\n{comment_footer(idempotency_key(correlation_id))}"
    )


async def ensure_change_comments(jira: JiraClient, keys: Sequence[str], change: ChangeRequest, correlation_id: str) -> tuple[str, ...]:
    """Comment on each ticket in ``keys`` that doesn't have this release's footer yet; return the keys commented now."""
    key, posted = idempotency_key(correlation_id), []
    for ticket in dict.fromkeys(keys):  # in order, once each
        issue = await jira.get_issue(ticket)
        if any(has_comment_footer(c.body_markdown, key) for c in issue.comments):
            continue
        await jira.add_comment(ticket, comment_text(change, correlation_id))
        posted.append(ticket)
    return tuple(posted)
