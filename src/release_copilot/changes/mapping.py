"""From the release document and the risk assessment to a ServiceNow change request (A6). Code only, no model.

Every field is derived by rules a reviewer can read here, so the same inputs always give the same draft. That is
what makes "update only what differs" work on a re-run: an unchanged release produces an identical draft, and
``ensure_change_request`` sends nothing.

    short_description   "Deploy payments-api 2.4.0 to production" (the convention the change history uses)
    type                standard only for a low-risk release that proceeds without conditions (A7: no human);
                        otherwise normal. Never emergency: that is a person's call, not the copilot's
    risk                the tier, as ServiceNow's code (very_high=1 ... low=4)
    impact              from the CI's business criticality (1 -> 1 high, 2 -> 2, anything else -> 3 low)
    cmdb_ci, group      the service's CI and its support group, from the evidence (sys_ids)
    window              the next weekday after the evidence was collected, 19:00-20:00 UTC: derived from the
                        checkpointed evidence, so a resumed run computes the same window
    description         the risk decision, factors, conditions and rationale, and where the document is. Nothing
                        per-run (run id, document version): a re-run of an unchanged release must send nothing
    implementation_plan fixed steps, then the document's deployment notes
    backout_plan        the document's rollback section
    test_plan           fixed post-swap checks, then the document's quality section
    justification       the document's summary
    correlation_id      payments-api@2.4.0: what makes the change findable, so creation is idempotent
"""

from datetime import UTC, datetime, time, timedelta

from release_copilot.agents.assessment import ReleaseAssessment
from release_copilot.documents.store import DocumentRecord
from release_copilot.integrations.models import (
    RISK_LEVELS,
    ChangeRequestDraft,
    ChangeType,
    ImpactCode,
    Release,
    RiskCode,
)
from release_copilot.risk.model import RiskAssessment, Tier

TIER_RISK: dict[Tier, RiskCode] = {"very_high": "1", "high": "2", "moderate": "3", "low": "4"}
CRITICALITY_IMPACT: dict[str, ImpactCode] = {"1": "1", "2": "2"}
WINDOW_START, WINDOW_LENGTH = time(19, 0), timedelta(hours=1)
SHORT_DESCRIPTION = "Deploy {service} {version} to production"

IMPLEMENTATION_STEPS = (
    "1. Deploy {version} to the staging slot and wait for its health check.\n"
    "2. Swap staging into production.\n"
    "3. Watch Http5xx and response time against the pre-swap baseline for 30 minutes (the test plan)."
)
TEST_STEPS = (
    "After the swap: the health endpoint answers 200, Http5xx stays under 1% and response time within 20% "
    "of the baseline for 30 minutes. Any breach is a backout."
)


def change_type(risk: RiskAssessment) -> ChangeType:
    return "standard" if risk.tier == "low" and risk.decision == "proceed" else "normal"


def impact(business_criticality: str | None) -> ImpactCode:
    return CRITICALITY_IMPACT.get((business_criticality or "").strip(), "3")


def change_window(after: datetime) -> tuple[datetime, datetime]:
    """The next weekday (Mon-Fri) strictly after ``after``'s UTC date, 19:00-20:00 UTC."""
    day = after.astimezone(UTC).date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    start = datetime.combine(day, WINDOW_START, tzinfo=UTC)
    return start, start + WINDOW_LENGTH


def document_section(markdown: str, title: str) -> str:
    """The body under ``## <title>`` in a rendered release document, or "" when it has no such section."""
    for block in markdown.split("\n## ")[1:]:
        heading, _, body = block.partition("\n")
        if heading.strip() == title:
            return body.strip()
    return ""


def describe(assessment: ReleaseAssessment, risk: RiskAssessment, release: Release | None) -> str:
    identity = assessment.identity
    lines = [
        f"Release {identity.version} of {identity.service}, replacing {identity.previous_version} in production.",
        # No run id here: a re-run would change the description and update the change for nothing. The audit
        # rows link the change to the runs that wrote it.
        f"Raised by Release Copilot. Correlation id: {identity.correlation_id}.",
        "",
        (
            f"Risk: {RISK_LEVELS[TIER_RISK[risk.tier]]} (tier {risk.tier}, score {risk.score}); decision {risk.decision}; "
            f"policy {risk.policy_version}."
        ),
    ]
    if risk.factors:
        lines += ["", "Risk factors:"] + [
            f"- {f.rule_id}: {f.reason}" + (f" [{', '.join(f.evidence_ids)}]" if f.evidence_ids else "") for f in risk.factors
        ]
    if risk.conditions:
        lines += ["", "Conditions to proceed:"] + [f"- {c}" for c in risk.conditions]
    if risk.rationale:
        lines += ["", "Rationale:", risk.rationale.strip()]
    # The document's link, not its version: a re-run's evidence includes this run's own writes (this change, the
    # Jira comments, the GitHub draft), so its document is a new version even when nothing else changed. Naming the
    # version here would update the change on every re-run.
    lines += ["", f"Release document: {release.url}." if release is not None else "Release document: stored, not published on GitHub."]
    return "\n".join(lines)


def build_change_draft(
    assessment: ReleaseAssessment, risk: RiskAssessment, record: DocumentRecord, release: Release | None = None
) -> ChangeRequestDraft:
    identity, service = assessment.identity, assessment.evidence.service
    start, end = change_window(assessment.evidence.collected_at)
    md = record.markdown
    return ChangeRequestDraft(
        short_description=SHORT_DESCRIPTION.format(service=identity.service, version=identity.version),
        description=describe(assessment, risk, release),
        type=change_type(risk),
        risk=TIER_RISK[risk.tier],
        impact=impact(service.ci.business_criticality if service.ci else None),
        cmdb_ci=service.ci.sys_id if service.ci else None,
        assignment_group=service.support_group.sys_id if service.support_group else None,
        start_date=start,
        end_date=end,
        implementation_plan=_join(IMPLEMENTATION_STEPS.format(version=identity.version), document_section(md, "Deployment and migration notes")),
        backout_plan=document_section(md, "Rollback summary"),
        test_plan=_join(TEST_STEPS, document_section(md, "Quality and security")),
        justification=document_section(md, "Summary"),
        correlation_id=identity.correlation_id,
    )


def _join(*parts: str) -> str:
    return "\n\n".join(p for p in parts if p)
