"""The supervisor's ``change`` node (A6): raise the release's change request, then link it from the tickets.

It runs after ``risk`` and ``document`` and is a deterministic step, not a tool: no model decides whether a change
is raised or what it says (the design's rule for high-risk writes).

    risk blocks          -> skipped: nothing to deploy until the blockers are fixed (A7 ends the run blocked)
    no valid document    -> skipped: the change's plans come from the document
    otherwise            -> ensure_change_request, then a comment on each ticket in scope

The write is audited with the evidence it relies on: the risk factors' evidence and the service's CI. The change
number is in the ``succeeded`` audit row's result (``servicenow.create_change``) and in the run's outcome.

A failure is reported as a gap on the result, not raised: the run still ends with its assessment and document,
and the next run (or a resume) tries again from the query. A crash is different: the node never finishes, the
checkpoint keeps the steps before it, and the resumed run re-runs this node, which is safe because every write in
it is "ensure state".
"""

from typing import Literal

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict

from release_copilot.agents.assessment import ReleaseAssessment
from release_copilot.agents.run import run_context
from release_copilot.changes.ensure import (
    ChangeAction,
    ChangeRequestClosed,
    ensure_change_request,
)
from release_copilot.changes.jira import ensure_change_comments
from release_copilot.changes.mapping import build_change_draft
from release_copilot.documents.graph import DocumentResult
from release_copilot.evidence.model import EvidenceGap
from release_copilot.integrations.audit import audit_details
from release_copilot.integrations.errors import ConflictError, IntegrationError
from release_copilot.integrations.models import ChangeRequest
from release_copilot.risk.model import RiskAssessment
from release_copilot.tools.toolbox import Toolbox

ChangeStatus = Literal[ChangeAction, "skipped", "blocked", "failed"]


class ChangeResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ChangeStatus
    change: ChangeRequest | None = None
    updated_fields: tuple[str, ...] = ()
    commented: tuple[str, ...] = ()  # tickets commented by this invocation (a re-run comments on none)
    reason: str = ""
    gaps: tuple[EvidenceGap, ...] = ()

    @property
    def number(self) -> str | None:
        return self.change.number if self.change is not None else None


def _gap(kind: Literal["unavailable", "blocked"], error_type: str, message: str, retryable: bool = False, section: str = "change") -> EvidenceGap:
    return EvidenceGap(source="agent", section=section, kind=kind, error_type=error_type, message=message, retryable=retryable)


def relied_on(assessment: ReleaseAssessment, risk: RiskAssessment) -> list[str]:
    """The evidence the change request rests on, for its audit rows."""
    ids = {i for f in risk.factors for i in f.evidence_ids}
    if (ci := assessment.evidence.service.ci) is not None:
        ids.add(ci.evidence_id)
    return sorted(ids)


async def raise_change_request(
    box: Toolbox, assessment: ReleaseAssessment, risk: RiskAssessment, document: DocumentResult, config: RunnableConfig
) -> ChangeResult:
    if risk.decision == "block":
        rules = ", ".join(b.rule_id for b in risk.blockers)
        return ChangeResult(status="skipped", reason=f"the risk rules block this release ({rules}): no change request is raised")
    record = document.record
    if record is None or record.status != "valid":
        return ChangeResult(status="skipped", reason=f"no valid release document (document {document.status}): the change's plans come from it")

    identity = assessment.identity
    draft = build_change_draft(assessment, risk, record, document.release)
    with run_context(config), audit_details(evidence_ids=relied_on(assessment, risk)):
        try:
            outcome = await ensure_change_request(box.servicenow, draft)
        except ChangeRequestClosed as exc:
            return ChangeResult(status="blocked", reason=str(exc), gaps=(_gap("blocked", "ChangeRequestClosed", str(exc)),))
        except ConflictError as exc:
            message = f"more than one change request has correlation id {identity.correlation_id}: a person must resolve it"
            return ChangeResult(status="blocked", reason=message, gaps=(_gap("blocked", type(exc).__name__, message),))
        except IntegrationError as exc:
            message = f"raising the change request failed: {exc.message}"
            return ChangeResult(status="failed", reason=message, gaps=(_gap("unavailable", type(exc).__name__, message, exc.retryable),))

        keys = [i.key for i in assessment.evidence.tickets.issues or ()]
        commented: tuple[str, ...] = ()
        gaps: tuple[EvidenceGap, ...] = ()
        try:
            commented = await ensure_change_comments(box.jira, keys, outcome.change, identity.correlation_id)
        except IntegrationError as exc:
            message = f"linking {outcome.change.number} from the tickets failed: {exc.message}"
            gaps = (_gap("unavailable", type(exc).__name__, message, exc.retryable, section="change.jira"),)

    return ChangeResult(
        status=outcome.action, change=outcome.change, updated_fields=outcome.updated_fields, commented=commented,
        reason=f"{outcome.change.number} {outcome.action}", gaps=gaps,
    )
