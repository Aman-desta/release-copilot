"""What the deploy step records (A8). Plain pydantic: it is checkpointed between the swap, the watch and the rollback.

    ready -> swapped -> healthy  -> (closed successful)       = deployed
                     -> breached -> rolled_back -> (closed unsuccessful)
                                 -> rollback_failed | unknown  (a person takes over)
                     -> unverified                (no usable metrics: the change waits in Review for a person)
          -> failed  (the swap was refused or failed: production never changed -> closed unsuccessful)
          -> unknown (Azure accepted the swap but its outcome is unknown: a person checks before anything else)
"""

import re
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict

from release_copilot.evidence.model import EvidenceGap
from release_copilot.integrations.models import ChangeRequest, SwapResult

METRICS = ("Requests", "Http5xx", "HttpResponseTime")

Verdict = Literal["healthy", "breached", "unknown"]
DeployStep = Literal[
    "skipped",  # nothing to deploy: not approved (yet), no change request, or the change is already closed
    "blocked",  # the rollback plan is incomplete, or staging doesn't run a build of this release: nothing was changed
    "ready",  # plan, baseline and change request in Implement: the swap is next
    "failed",  # the swap failed or was refused: production still runs the previous release
    "unknown",  # a swap (or the swap back) was accepted but its outcome is unknown: a person must look first
    "swapped",  # production runs the release: the watch is next
    "healthy",  # the watch passed: closing the change is next
    "breached",  # the SLO was breached: the rollback is next
    "unverified",  # the watch ended without usable metrics: no automatic decision either way
    "rolled_back",  # production runs the previous release again
    "rollback_failed",  # the swap back failed: production may still run the bad release
    "deployed",  # healthy and the change request is closed successful
]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def interval_of(iso: str) -> timedelta:
    """``PT1M`` / ``PT5M`` / ``PT1H`` (Azure Monitor's intervals) as a timedelta."""
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso)
    if not m or not any(m.groups()):
        raise ValueError(f"not an ISO 8601 interval Azure Monitor uses: {iso!r}")
    hours, minutes, seconds = (int(g or 0) for g in m.groups())
    return timedelta(hours=hours, minutes=minutes, seconds=seconds)


class HealthBaseline(_Frozen):
    """Production before the swap, over ``DeployPolicy.baseline_minutes``. A None is unknown (no traffic or data)."""

    measured_at: datetime
    requests: float
    error_rate: float | None
    response_time: float | None  # mean HttpResponseTime, seconds


class HealthCheck(_Frozen):
    """One look at production after the swap: ``assess_health``'s answer ."""

    at: datetime
    verdict: Verdict
    requests: float  # since the swap
    error_rate: float | None = None  # Http5xx / Requests since the swap; None when it can't be trusted
    response_time: float | None = None  # mean HttpResponseTime since the swap
    reasons: tuple[str, ...] = ()  # every breach, or why the verdict is unknown; empty when healthy


class Migration(_Frozen):
    file: str
    kind: Literal["additive", "manual"]
    action: str


class RollbackPlan(_Frozen):
    """Made before the swap, written to the change request's backout plan: what the CAB pre-approved."""

    service: str
    release: str  # what the swap puts in production (the staging slot's build of the version)
    previous_release: str  # what production runs now: what a rollback puts back
    migrations: tuple[Migration, ...]
    verification: tuple[str, ...]  # how a rollback is confirmed
    past_incidents: tuple[str, ...] = ()  # this service's changes that were closed unsuccessful
    lessons: tuple[str, ...] = ()  # P2: "summary [memory:<id>]" for each lesson recalled for this release
    text: str = ""  # rendered (plan.render_plan): what the change request holds


class DeployResult(_Frozen):
    status: DeployStep
    reason: str = ""
    change_sys_id: str | None = None
    plan: RollbackPlan | None = None
    baseline: HealthBaseline | None = None
    swap: SwapResult | None = None
    swapped_at: datetime | None = None
    checks: tuple[HealthCheck, ...] = ()
    rollback: SwapResult | None = None
    closed: ChangeRequest | None = None  # the change request as closed by this step
    gaps: tuple[EvidenceGap, ...] = ()
