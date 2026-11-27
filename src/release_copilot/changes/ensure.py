"""Exactly one change request per release, whatever happened before (A6). "Ensure state", like the GitHub draft.

ServiceNow has no idempotency key on create. What makes creation idempotent here is the ``correlation_id``
(``payments-api@2.4.0``) plus three rules:

**Query at the moment of the write.** Not the evidence: ``evidence.service.existing_change`` was read when the run
started and is checkpointed. If the process died after the POST and before the next checkpoint, the resumed run
still has the old snapshot that says "no change yet". Only ServiceNow knows now.

**A lost answer is not a failure.** ``create_change`` is never retried by the HTTP layer (``idempotent=False``),
because a timeout or a 5xx after the request was sent may mean the change *was* created. The client reports that
as ``UpstreamUnavailableError`` with ``retryable=True``: true for the call, wrong for the decision. Retrying the
POST is how duplicates are made. The outcome is *unknown*, so the answer is to read again: found -> it exists
("recovered"); not found -> report the error, and let the next run start from the query again.

**Don't edit what people are reviewing.** A change still New with no approval requested is the copilot's draft:
fields that differ are updated (only those). Once approval was requested, it belongs to the approvers (A7): it is
returned as it is ("locked"). A Closed or Canceled change for this release is a person's decision that the copilot
can't undo or work around (a second one would make the correlation id ambiguous): ``ChangeRequestClosed``.

Two runs for one release never race here: P1's per-release lock serializes them.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from release_copilot.integrations.errors import UpstreamUnavailableError
from release_copilot.integrations.models import (
    ChangeRequest,
    ChangeRequestDraft,
    format_snow_datetime,
)
from release_copilot.integrations.servicenow import ServiceNowClient

ChangeAction = Literal["created", "recovered", "updated", "unchanged", "locked"]
DRAFT_STATE = "-5"  # New
CLOSED_STATES = frozenset({"3", "4"})  # Closed, Canceled
NOT_REQUESTED = "not requested"


class ChangeOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: ChangeAction
    change: ChangeRequest
    updated_fields: tuple[str, ...] = ()  # "updated": the fields sent, sorted


class ChangeRequestClosed(Exception):
    """This release's change request was closed or canceled by a person: a new one is not raised automatically."""


def editable(change: ChangeRequest) -> bool:
    """The copilot's own draft: still New, and nobody has been asked to approve it."""
    return change.state == DRAFT_STATE and change.approval == NOT_REQUESTED


def changed_fields(draft: ChangeRequestDraft, existing: ChangeRequest) -> dict[str, str]:
    """The draft's fields whose value differs from ``existing``, in the Table API's string form.

    Only fields the draft sets are compared (``to_snow`` omits empty ones), so a field a person filled in on the
    record and the draft leaves empty is never cleared.
    """
    wanted = draft.to_snow()
    return {name: value for name, value in wanted.items() if _snow_value(getattr(existing, name, None)) != value}


def _snow_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return format_snow_datetime(value)
    return str(value)


# ------------------------------------------------------------------------------------------- YOUR PART


async def ensure_change_request(snow: ServiceNowClient, draft: ChangeRequestDraft) -> ChangeOutcome:
    """Make sure ServiceNow has exactly one change request for ``draft.correlation_id``, matching ``draft`` while it
    is still the copilot's draft (YOUR PART). The contract is in tests/test_change_request.py.

    1. **Look it up** with ``snow.find_change_by_correlation_id``. Two matches raise ``ConflictError``: let it
       propagate (a person must merge them; picking one hides the duplicate).
    2. **None found:** ``snow.create_change(draft)`` -> ``created``.
       If the create raises ``UpstreamUnavailableError`` (timeout, connection lost, 5xx), the outcome is unknown:
       look it up **once** more. Found -> ``recovered`` with that change (it was created; nothing else to do).
       Still none -> re-raise the original error. **Never POST a second time** in this call.
       Any other error from the create (400, 403...) is a definite answer: let it propagate.
    3. **Closed or Canceled** (``CLOSED_STATES``) -> raise ``ChangeRequestClosed``.
    4. **Not ``editable``** (approval requested, or past New) -> ``locked``, returned as found, nothing sent.
    5. **Editable:** ``changed_fields(draft, existing)``. Empty -> ``unchanged``, nothing sent. Otherwise
       ``snow.update_change(sys_id, **fields)`` -> ``updated``, with ``updated_fields`` = the sorted field names.
    """
    existing = await snow.find_change_by_correlation_id(draft.correlation_id)
    if existing is None:
        try:
            change = await snow.create_change(draft)
        except UpstreamUnavailableError:
            existing = await snow.find_change_by_correlation_id(draft.correlation_id)
            if existing is not None:
                return ChangeOutcome(action="recovered", change=existing)
            raise
        else:
            return ChangeOutcome(action="created", change=change)

    if existing.state in CLOSED_STATES:
        raise ChangeRequestClosed(
            f"{existing.number} for {draft.correlation_id} is {existing.state_label}: a person closed it, "
            "so no new change is raised; reopen it or raise one by hand"
        )

    if not editable(existing):
        return ChangeOutcome(action="locked", change=existing)

    fields = changed_fields(draft, existing)
    if not fields:
        return ChangeOutcome(action="unchanged", change=existing)

    updated = await snow.update_change(existing.sys_id, **fields)
    return ChangeOutcome(action="updated", change=updated, updated_fields=tuple(sorted(fields)))
