"""The deploy step (A8): a subgraph after the approval. Every node does one thing that changes the world, and is
checkpointed before the next one starts, so a crash re-runs one node, never the swap *and* the watch.

    START -> deploy_prepare --ready--> deploy_swap --swapped--> deploy_watch --healthy----------------> deploy_close -> END
                  |                        |                        |  --breached--> deploy_rollback --rolled_back--^
                  |                        `--failed--------------------------------------------------------------^
                  `--(skipped / blocked / failed)--> END     (unknown, unverified, rollback_failed) --> END

- **deploy_prepare**: only an approved (or standard, pre-approved) change that isn't closed yet. Reads both slots
  (staging must run a build of this version), production's baseline health, builds the rollback plan and
  *reflects* on it (``plan.reflect_plan``: an incomplete plan blocks the deployment), then writes the plan to the
  change request's backout plan and moves the change to Implement. Nothing is deployed before the plan exists.
- **deploy_swap**: ``azure.swap`` staging -> production. Idempotent ("ensure production runs X"), so re-running it
  after a crash doesn't swap back. An accepted swap whose outcome is unknown stops here for a person.
- **deploy_watch**: a health check (``health.assess_health``, YOUR PART) right away, then one every
  ``poll_seconds`` for ``watch_minutes``. ``breaches_to_rollback`` consecutive breaches end the watch early.
- **deploy_rollback**: the same idempotent swap, back to the previous release, then a card. Pre-approved: the CAB
  approved the plan (the change's backout plan) with the change, so no new approval is asked for.
- **deploy_close**: closes the change ``successful`` (healthy) or ``unsuccessful`` (rolled back, or the swap
  failed), with notes saying what happened. Ensure-state: a closed change isn't written again.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from release_copilot.agents.assessment import ReleaseAssessment
from release_copilot.agents.run import run_context
from release_copilot.approvals.flow import Clock, utc_now
from release_copilot.approvals.model import ApprovalResult
from release_copilot.approvals.notices import change_link, send
from release_copilot.changes.flow import ChangeResult
from release_copilot.deploy.health import assess_health, baseline_from
from release_copilot.deploy.model import (
    METRICS,
    DeployResult,
    HealthBaseline,
    HealthCheck,
)
from release_copilot.deploy.notices import deploy_notice
from release_copilot.deploy.plan import build_rollback_plan, reflect_plan
from release_copilot.evidence.model import EvidenceGap
from release_copilot.integrations.audit import audit_details
from release_copilot.integrations.errors import (
    ConflictError,
    IntegrationError,
    OperationFailedError,
    PolicyViolationError,
    UpstreamUnavailableError,
)
from release_copilot.integrations.models import ChangeRequest
from release_copilot.memory.model import MemoryRecall, RecalledLesson
from release_copilot.risk.policy import DeployPolicy
from release_copilot.tools.toolbox import Toolbox

Sleep = Callable[[float], Awaitable[None]]
DEPLOYABLE = ("approved", "not_required")
IMPLEMENT, CLOSED, CANCELED = "-1", "3", "4"


def _gap(kind: Literal["unavailable", "blocked"], error_type: str, message: str, *, retryable: bool = False, section: str = "deploy") -> EvidenceGap:
    return EvidenceGap(source="agent", section=section, kind=kind, error_type=error_type, message=message, retryable=retryable)


def _failed(exc: IntegrationError, what: str, section: str = "deploy") -> tuple[str, tuple[EvidenceGap, ...]]:
    message = f"{what} failed: {exc.message}"
    return message, (_gap("unavailable", type(exc).__name__, message, retryable=exc.retryable, section=section),)


def is_build_of(release: str | None, version: str) -> bool:
    """2.4.0 and 2.4.0-rc.1 are builds of 2.4.0; 2.4.1 and 2.3.1 aren't."""
    return release is not None and (release == version or release.startswith(version + "-"))


# --------------------------------------------------------------------------------------------- nodes


async def prepare(box: Toolbox, assessment: ReleaseAssessment, change: ChangeResult, approval: ApprovalResult | None,
                  policy: DeployPolicy, now: datetime, lessons: tuple[RecalledLesson, ...] = ()) -> DeployResult:
    if approval is None or approval.status not in DEPLOYABLE:
        status = approval.status if approval is not None else "not run"
        return DeployResult(status="skipped", reason=f"not deploying: the approval step is {status}")
    if change.change is None:
        return DeployResult(status="skipped", reason="not deploying: there is no change request")
    sys_id = change.change.sys_id
    try:
        cr = await box.servicenow.get_change(sys_id)
        production, staging = await box.azure.get_slot("production"), await box.azure.get_slot("staging")
    except IntegrationError as exc:
        message, gaps = _failed(exc, "reading the change and the slots")
        return DeployResult(status="failed", change_sys_id=sys_id, reason=message + ": nothing was changed", gaps=gaps)
    if cr.state in (CLOSED, CANCELED):
        return DeployResult(status="skipped", change_sys_id=sys_id, reason=f"{cr.number} is already {cr.state_label.lower()} ({cr.close_code or 'no close code'})")

    version = assessment.identity.version
    if not is_build_of(staging.release, version):
        return DeployResult(
            status="blocked", change_sys_id=sys_id,
            reason=f"staging runs {staging.release}, not a build of {version} (production runs {production.release}): nothing was swapped",
        )
    if production.release is None:
        return DeployResult(status="blocked", change_sys_id=sys_id, reason="production's release is unknown: there is nothing to roll back to")

    gaps: tuple[EvidenceGap, ...] = ()
    try:
        series = await box.azure.metrics(list(METRICS), slot="production", timespan=f"PT{policy.baseline_minutes}M", interval="PT1M")
        baseline: HealthBaseline | None = baseline_from(series, now)
    except IntegrationError as exc:  # the watch still has the absolute ceiling and the error rate
        baseline = None
        gaps = _failed(exc, "reading production's baseline health", section="deploy.baseline")[1]

    plan = build_rollback_plan(assessment.evidence, release=staging.release or "", previous_release=production.release, policy=policy, lessons=lessons)
    issues = reflect_plan(plan.text, assessment.evidence, previous_release=production.release, policy=policy, lessons=lessons)
    result = DeployResult(status="ready", change_sys_id=sys_id, plan=plan, baseline=baseline, gaps=gaps)
    if issues:
        return result.model_copy(update={"status": "blocked", "reason": "the rollback plan is incomplete: " + "; ".join(issues)})

    if cr.state != IMPLEMENT or cr.backout_plan != plan.text:
        with audit_details(evidence_ids=[cr.evidence_id], approval_ref=cr.number):  # G2 confirms it with ServiceNow
            try:
                await box.servicenow.update_change(sys_id, state=IMPLEMENT, backout_plan=plan.text)
            except PolicyViolationError as exc:
                return result.model_copy(update={"status": "blocked", "reason": f"ServiceNow refused to start {cr.number}: {exc.message}"})
            except IntegrationError as exc:
                message, more = _failed(exc, f"moving {cr.number} to Implement")
                return result.model_copy(update={"status": "failed", "reason": message + ": nothing was swapped", "gaps": gaps + more})
    return result.model_copy(update={"reason": f"{cr.number} in Implement; swapping {plan.release} in for {plan.previous_release}"})


async def swap(box: Toolbox, current: DeployResult, change_number: str, clock: Clock) -> DeployResult:
    assert current.plan is not None
    plan = current.plan
    with audit_details(evidence_ids=[f"snow:change:{change_number}", "azure:slot:staging", "azure:slot:production"], approval_ref=change_number):
        try:
            result = await box.azure.swap(release=plan.release, source="staging", target="production")
        except OperationFailedError as exc:  # Azure says it failed: the slots are as they were
            message, gaps = _failed(exc, f"swapping {plan.release} into production")
            return current.model_copy(update={"status": "failed", "reason": message + f": production still runs {plan.previous_release}", "gaps": current.gaps + gaps})
        except (UpstreamUnavailableError, ConflictError) as exc:  # accepted, or the slots aren't what the plan says
            message, gaps = _failed(exc, f"swapping {plan.release} into production")
            return current.model_copy(update={"status": "unknown", "reason": message + ": check the slots before doing anything", "gaps": current.gaps + gaps})
        except IntegrationError as exc:  # refused before anything started
            message, gaps = _failed(exc, f"swapping {plan.release} into production")
            return current.model_copy(update={"status": "failed", "reason": message + f": production still runs {plan.previous_release}", "gaps": current.gaps + gaps})
    return current.model_copy(update={
        "status": "swapped", "swap": result, "swapped_at": clock(),
        "reason": f"production runs {plan.release} ({result.status}); watching it for the SLO",
    })


async def watch(box: Toolbox, current: DeployResult, policy: DeployPolicy, clock: Clock, sleep: Sleep) -> DeployResult:
    assert current.swapped_at is not None
    checks: list[HealthCheck] = []
    breaches = 0
    for i in range(policy.polls):
        if i:
            await sleep(policy.poll_seconds)
        try:
            series = await box.azure.metrics(list(METRICS), slot="production", timespan=f"PT{policy.watch_minutes}M", interval="PT1M")
            check = assess_health(series, current.baseline, current.swapped_at, policy.slo, clock())
        except IntegrationError as exc:
            check = HealthCheck(at=clock(), verdict="unknown", requests=0, reasons=(f"the metrics were unavailable: {exc.message}",))
        checks.append(check)
        breaches = breaches + 1 if check.verdict == "breached" else 0
        if breaches >= policy.breaches_to_rollback:
            return current.model_copy(update={
                "status": "breached", "checks": tuple(checks),
                "reason": f"{breaches} consecutive health checks breached the SLO: " + "; ".join(check.reasons),
            })
    last = checks[-1]
    if last.verdict == "healthy":
        return current.model_copy(update={"status": "healthy", "checks": tuple(checks), "reason": f"healthy for {len(checks)} checks after the swap"})
    if last.verdict == "breached":  # the window ended on a breach, before the count was reached: still a breach
        return current.model_copy(update={"status": "breached", "checks": tuple(checks), "reason": "the watch ended on a breached check: " + "; ".join(last.reasons)})
    return current.model_copy(update={
        "status": "unverified", "checks": tuple(checks),
        "reason": "the watch ended without usable metrics (" + "; ".join(last.reasons) + "): nothing was decided automatically",
    })


async def rollback(box: Toolbox, current: DeployResult, change_number: str) -> DeployResult:
    assert current.plan is not None
    plan = current.plan
    with audit_details(evidence_ids=[f"snow:change:{change_number}", "azure:slot:production"], approval_ref=change_number):
        try:
            result = await box.azure.swap(release=plan.previous_release, source="staging", target="production")
        except UpstreamUnavailableError as exc:
            message, gaps = _failed(exc, f"swapping {plan.previous_release} back into production")
            return current.model_copy(update={"status": "unknown", "reason": f"{current.reason}. {message}: check the slots now", "gaps": current.gaps + gaps})
        except IntegrationError as exc:
            message, gaps = _failed(exc, f"swapping {plan.previous_release} back into production")
            return current.model_copy(update={"status": "rollback_failed", "reason": f"{current.reason}. {message}: production may still run {plan.release}", "gaps": current.gaps + gaps})
    return current.model_copy(update={
        "status": "rolled_back", "rollback": result,
        "reason": f"{current.reason}. Rolled back: production runs {plan.previous_release} again",
    })


def close_code_and_notes(current: DeployResult) -> tuple[str, str]:
    plan = current.plan
    if current.status == "healthy" and plan is not None:
        last = current.checks[-1]
        base = current.baseline.response_time if current.baseline is not None else None
        return "successful", (
            f"Deployed {plan.release} to production (swap operation {current.swap.operation_id if current.swap else 'n/a'}). "
            f"Healthy for {len(current.checks)} checks over the watch: Http5xx {_pct(last.error_rate)}, mean response time "
            f"{_secs(last.response_time)} (baseline {_secs(base)}). Rollback plan not needed."
        )
    if current.status == "rolled_back" and plan is not None:
        left = [m.file for m in plan.migrations if m.kind == "additive"]
        manual = [m.file for m in plan.migrations if m.kind == "manual"]
        return "unsuccessful", (
            f"{plan.release} breached the SLO after the swap and was rolled back automatically (pre-approved backout plan). "
            f"Breach: {'; '.join(current.checks[-1].reasons) if current.checks else 'n/a'}. "
            f"Production runs {plan.previous_release} again (swap back operation {current.rollback.operation_id if current.rollback else 'n/a'}). "
            f"Migrations left in place: {', '.join(left) or 'none'}. Manual follow-up: {', '.join(manual) or 'none'}."
        )
    return "unsuccessful", f"Not deployed: {current.reason}"


async def close(box: Toolbox, current: DeployResult) -> DeployResult:
    assert current.change_sys_id is not None
    code, notes = close_code_and_notes(current)
    final = "deployed" if current.status == "healthy" else current.status
    try:
        cr = await box.servicenow.get_change(current.change_sys_id)
        if cr.state != CLOSED or cr.close_code != code:
            with audit_details(evidence_ids=[cr.evidence_id], approval_ref=cr.number):
                cr = await box.servicenow.update_change(current.change_sys_id, state=CLOSED, close_code=code, close_notes=notes)
    except IntegrationError as exc:
        message, gaps = _failed(exc, "closing the change", section="deploy.close")
        return current.model_copy(update={"reason": f"{current.reason}. {message}", "gaps": current.gaps + gaps})
    return current.model_copy(update={"status": final, "closed": cr, "reason": f"{current.reason}. {cr.number} closed {code}"})


async def notify(box: Toolbox, current: DeployResult, correlation_id: str, change: ChangeRequest) -> DeployResult:
    link = change_link(str(box.settings.servicenow.base_url), change.sys_id)
    card = deploy_notice(current, correlation_id=correlation_id, change_number=change.number, link=link)
    gaps = await send(box.notifiers, card, section="deploy.notify")
    return current.model_copy(update={"gaps": current.gaps + gaps}) if gaps else current


# --------------------------------------------------------------------------------------------- graph


class DeployState(TypedDict):
    assessment: ReleaseAssessment
    change: ChangeResult
    approval: ApprovalResult
    deploy: DeployResult  # absent until deploy_prepare has run (TypedDicts aren't checked at runtime)
    memory: MemoryRecall  # P2: absent when the supervisor has no long-term memory


class DeployOutput(TypedDict):
    deploy: DeployResult


NOTIFY = ("failed", "unknown", "unverified", "rolled_back", "rollback_failed")
NEXT = {
    "deploy_prepare": {"ready": "deploy_swap"},
    "deploy_swap": {"swapped": "deploy_watch", "failed": "deploy_close"},
    "deploy_watch": {"healthy": "deploy_close", "breached": "deploy_rollback"},
    "deploy_rollback": {"rolled_back": "deploy_close"},
}


def _route(node: str) -> Callable[[DeployState], str]:
    def route(state: DeployState) -> str:
        return NEXT[node].get(state["deploy"].status, END)

    return route


def build_deploy_graph(
    box: Toolbox, policy: DeployPolicy, *, clock: Clock = utc_now, sleep: Sleep = asyncio.sleep, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    """The deploy subgraph. As a supervisor node it has no checkpointer of its own (it uses the supervisor's);
    a test gives it one to crash and resume it."""

    async def finish(state: DeployState, result: DeployResult) -> dict:
        """A card for the outcomes a person must see, sent by the node that reached them."""
        cr = state["change"].change
        if result.status in NOTIFY and cr is not None:
            result = await notify(box, result, state["assessment"].identity.correlation_id, cr)
        return {"deploy": result}

    async def deploy_prepare(state: DeployState, config: RunnableConfig) -> dict:
        with run_context(config):
            memory = state.get("memory")
            lessons = memory.lessons if memory is not None else ()
            return {"deploy": await prepare(box, state["assessment"], state["change"], state.get("approval"), policy, clock(), lessons)}

    async def deploy_swap(state: DeployState, config: RunnableConfig) -> dict:
        number = state["change"].number or ""
        with run_context(config):
            result = await swap(box, state["deploy"], number, clock)
            return await finish(state, result) if result.status == "unknown" else {"deploy": result}

    async def deploy_watch(state: DeployState, config: RunnableConfig) -> dict:
        with run_context(config):
            result = await watch(box, state["deploy"], policy, clock, sleep)
            return await finish(state, result) if result.status == "unverified" else {"deploy": result}

    async def deploy_rollback(state: DeployState, config: RunnableConfig) -> dict:
        with run_context(config):
            return await finish(state, await rollback(box, state["deploy"], state["change"].number or ""))

    async def deploy_close(state: DeployState, config: RunnableConfig) -> dict:
        with run_context(config):
            result = await close(box, state["deploy"])
            # rolled_back already sent its card; a failed swap sends one now that the change says so
            return await finish(state, result) if result.status == "failed" else {"deploy": result}

    graph = StateGraph(DeployState, output_schema=DeployOutput)
    for name, node in [("deploy_prepare", deploy_prepare), ("deploy_swap", deploy_swap), ("deploy_watch", deploy_watch),
                       ("deploy_rollback", deploy_rollback), ("deploy_close", deploy_close)]:
        graph.add_node(name, node)
    graph.add_edge(START, "deploy_prepare")
    for name, targets in NEXT.items():
        graph.add_conditional_edges(name, _route(name), [*targets.values(), END])
    graph.add_edge("deploy_close", END)
    return graph.compile(name="deploy", checkpointer=checkpointer)


def _pct(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.2%}"


def _secs(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.3f}s"
