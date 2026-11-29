"""The rollback plan (A8): made before the swap, written to the change request, checked against the evidence.

The plan is built in code from facts: what production runs now (the swap-back target), the migrations in the diff
(``additive`` ones stay in place, any other is a manual step: the policy's pattern decides, and a migration it
can't classify fails closed), the verification that confirms a rollback, this service's past failed changes, and
the lessons long-term memory recalled for this release (P2), each cited as ``[memory:<id>]``.

**Reflection** (``reflect_plan``) re-reads the *rendered* plan against the evidence, independently of how it was
built: does it name the release a rollback puts back, every migration in the diff (did it mention the PAY-102
migration?), a manual step for each non-additive one, the health query, and a citation of every recalled lesson? The rendered text is what the CAB
pre-approves, so that is what is checked. An issue blocks the deployment: a release doesn't go out with a rollback
plan that doesn't cover it. Today the builder and the check agree by construction; the check is what keeps it so
when the plan is edited, or written by a model.
"""

import re
from pathlib import PurePosixPath

from release_copilot.deploy.model import Migration, RollbackPlan
from release_copilot.documents.facts import MIGRATION_PATH
from release_copilot.evidence.model import ReleaseEvidence
from release_copilot.memory.model import RecalledLesson
from release_copilot.risk.policy import DeployPolicy

UNKNOWN_MIGRATIONS = "(unknown: the diff was not collected)"


def _stem(filename: str) -> str:
    return PurePosixPath(filename).stem


def migration_files(evidence: ReleaseEvidence) -> tuple[str, ...] | None:
    """The diff's migration files, or None when the diff is unknown."""
    comparison = evidence.change.comparison
    return None if comparison is None else tuple(f.filename for f in comparison.files if MIGRATION_PATH.search(f.filename))


def classify(filename: str, policy: DeployPolicy) -> Migration:
    stem = _stem(filename)
    if re.search(policy.additive_migration, stem):
        return Migration(file=filename, kind="additive", action=f"{stem}: leave in place (it only adds schema the previous release ignores)")
    return Migration(file=filename, kind="manual", action=f"{stem}: manual step (not additive): a DBA reverses it after the code is rolled back, with the CAB")


def lesson_note(lesson: RecalledLesson) -> str:
    stored = lesson.lesson
    return f"{stored.summary.rstrip('.')} (learned from {', '.join(stored.sources)}) [{lesson.id}]"


def build_rollback_plan(
    evidence: ReleaseEvidence, *, release: str, previous_release: str, policy: DeployPolicy, lessons: tuple[RecalledLesson, ...] = ()
) -> RollbackPlan:
    files = migration_files(evidence)
    if files is None:
        migrations: tuple[Migration, ...] = (Migration(
            file=UNKNOWN_MIGRATIONS, kind="manual",
            action=f"{UNKNOWN_MIGRATIONS}: manual step: check the release for migrations before any rollback",
        ),)
    else:
        migrations = tuple(classify(f, policy) for f in files)
    slo = policy.slo
    verification = (
        f"the production slot runs {previous_release} again (its release tag)",
        (
            f"Http5xx under {slo.max_error_rate:.1%} of requests and mean HttpResponseTime under "
            f"{slo.max_response_time_ratio:g}x the pre-swap baseline (and {slo.max_response_time_seconds:g}s)"
        ),
    )
    past = tuple(
        f"{c.number}: {c.close_notes or c.short_description}"
        for c in evidence.service.recent_changes or ()
        if c.close_code == "unsuccessful"
    )
    plan = RollbackPlan(
        service=evidence.identity.service, release=release, previous_release=previous_release,
        migrations=migrations, verification=verification, past_incidents=past, lessons=tuple(map(lesson_note, lessons)),
    )
    return plan.model_copy(update={"text": render_plan(plan, policy)})


def render_plan(plan: RollbackPlan, policy: DeployPolicy) -> str:
    slo = policy.slo
    lines = [
        f"Rollback plan for {plan.service} {plan.release} (pre-approved with this change: rolling back needs no new approval).",
        (
            f"Trigger: {policy.breaches_to_rollback} consecutive health checks breaching the SLO in the {policy.watch_minutes}-minute "
            f"watch after the swap: Http5xx above {slo.max_error_rate:.1%} of requests, or mean HttpResponseTime above "
            f"{slo.max_response_time_ratio:g}x the baseline or {slo.max_response_time_seconds:g}s."
        ),
        "Steps:",
        f"1. Swap the staging slot back into production: production runs {plan.previous_release} again.",
        "2. Database migrations:" + ("" if plan.migrations else " none in this release."),
        *(f"   - {m.action}" for m in plan.migrations),
        "3. Feature flags: none recorded for this release (no kill switch to turn off).",
        "4. Verify: " + "; ".join(plan.verification) + ".",
        "5. Notify the release channel and close the change unsuccessful, with the breach in the close notes.",
    ]
    if plan.past_incidents:
        lines += ["Past failed changes of this service:", *(f"- {p}" for p in plan.past_incidents)]
    if plan.lessons:
        lines += ["Lessons from past releases (long-term memory):", *(f"- {lesson}" for lesson in plan.lessons)]
    return "\n".join(lines)


def reflect_plan(
    text: str, evidence: ReleaseEvidence, *, previous_release: str, policy: DeployPolicy, lessons: tuple[RecalledLesson, ...] = ()
) -> tuple[str, ...]:
    """What the rendered plan misses, judged from the evidence. Empty: the plan covers the release."""
    issues = []
    if previous_release not in text:
        issues.append(f"it doesn't say which release a rollback puts back ({previous_release})")
    files = migration_files(evidence)
    if files is None and UNKNOWN_MIGRATIONS not in text:
        issues.append("the diff is unknown, and it doesn't say that the migrations must be checked by hand")
    for filename in files or ():
        stem = _stem(filename)
        lines = [line for line in text.splitlines() if stem in line]
        if not lines:
            issues.append(f"it doesn't mention the migration {stem}")
        elif classify(filename, policy).kind == "manual" and not any("manual" in line.lower() for line in lines):
            issues.append(f"the migration {stem} isn't additive, and the plan doesn't make it a manual step")
    if "Http5xx" not in text:
        issues.append("it has no health query to verify a rollback with (Http5xx)")
    for lesson in lessons:
        if f"[{lesson.id}]" not in text:
            issues.append(f"it doesn't cite the lesson {lesson.id} recalled for this release ({lesson.lesson.summary})")
    return tuple(issues)
