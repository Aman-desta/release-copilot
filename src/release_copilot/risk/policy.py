"""The change policy: rules as data (``policies/change_policy.yaml``), validated when it is loaded.

A rule says *when* (a signal and a test on it) and *what* (block, add points, set a minimum tier, add a condition
to proceed). Rules only **add** risk: points can't be negative and there is no "maximum tier", so a policy can't
contain a rule that makes a release look safer. The signals are a closed set computed in code (``signals.py``):
a rule naming a signal that doesn't exist is a load error, not a rule that silently never fires.

**Unknown is not empty.** A rule's ``on_unknown`` says what happens when its signal couldn't be computed (the
evidence has a gap). The default is ``trigger``: fail closed, an unknown security scan blocks like a bad one.
A rule that blocks or sets a minimum tier *must* trigger, because both decide whether a human approves the
release: ``ignore`` is allowed only on rules that add points or a condition.

**Who approves** is policy too (``approvals``, A7): the groups whose managers approve a change, by tier, and how
long they have before an escalation. ``support_group`` names the service's own support group (its engineering
manager); any other name is a ServiceNow group. A low-risk release that proceeds without conditions is a standard
change (A6) and needs nobody; a ``normal`` change always needs someone, so the tiers above low can't be empty.

**How a deployment is judged** is policy too (``deployment``, A8): how long production is watched after the swap,
the health thresholds (the SLO) that trigger an automatic rollback, and which migrations are safe to leave in place
when the code is rolled back. The CAB approves these numbers once, with the policy; a rollback inside them needs
no new approval.

**What memory keeps and recalls** is policy too (``memory``, P2): how similar two lessons must be to count as one,
how many lessons a run recalls and how relevant they must be, and how fast an old lesson loses weight. Lessons
inform the rationale and the rollback plan; they never change a tier or a decision (the rules above do).

**What the nodes read from the knowledge base** too (``knowledge``, P3): how many candidates each search returns
before fusion, the fusion constant, and how many policy sections a risk assessment cites. Like lessons, retrieved
policy text explains a decision; it never makes one.
"""

import hashlib
import itertools
import re
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from release_copilot.risk.model import TIER_RANK, TIERS, Tier
from release_copilot.risk.signals import RiskSignals

Op = Literal["present", "equals", "at_most", "at_least", "in"]
_RULE_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DEFAULT_POLICY_FILE = "change_policy.yaml"


class PolicyError(ValueError):
    """The policy file is invalid. The message names the rule and the field, never the file's other content."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Match(_Frozen):
    signal: str
    op: Op = "present"
    value: Any = None

    @model_validator(mode="after")
    def _check(self) -> "Match":
        if self.signal not in RiskSignals.model_fields:
            raise ValueError(f"unknown signal {self.signal!r}; known: {', '.join(RiskSignals.model_fields)}")
        if self.op == "present" and self.value is not None:
            raise ValueError("op 'present' takes no value")
        if self.op != "present" and self.value is None:
            raise ValueError(f"op {self.op!r} needs a value")
        if self.op in ("at_most", "at_least") and not isinstance(self.value, int | float):
            raise ValueError(f"op {self.op!r} needs a number")
        if self.op == "in" and not isinstance(self.value, list):
            raise ValueError("op 'in' needs a list")
        return self

    def matches(self, value: Any) -> bool:
        """Whether a **known** signal value matches. Callers handle unknown (None) themselves: it is a policy
        decision (``on_unknown``), not a match."""
        if value is None:
            raise ValueError("matches() is for known values; an unknown signal is decided by on_unknown")
        if self.op == "present":
            return bool(value)  # a non-empty tuple, True, a non-zero number
        if self.op == "equals":
            return value == self.value
        if self.op == "at_most":
            return value <= self.value
        if self.op == "at_least":
            return value >= self.value
        return value in self.value


class Rule(_Frozen):
    id: str
    reason: str = Field(min_length=1)
    when: Match
    block: bool = False
    score: int = Field(default=0, ge=0)  # rules only add risk
    min_tier: Tier | None = None
    # Non-empty: a blank condition would make a release "proceed with conditions" with nothing to check.
    condition: str | None = Field(default=None, min_length=1)
    on_unknown: Literal["trigger", "ignore"] = "trigger"

    @model_validator(mode="after")
    def _check(self) -> "Rule":
        if not _RULE_ID.fullmatch(self.id):
            raise ValueError(f"rule id {self.id!r} must be lower-case words joined by dashes")
        if not (self.block or self.score or self.min_tier or self.condition):
            raise ValueError(f"rule {self.id!r} has no effect (block, score, min_tier or condition)")
        if (self.block or self.min_tier) and self.on_unknown == "ignore":
            # These decide whether a human sees the release at all. A blocker that ignores unknowns turns missing
            # evidence into approval (the release passes because the scan *timed out*); a floor that ignores them
            # can drop a critical service to "low", a standard change with no approver (A7). Points and conditions
            # may ignore unknowns: their harm is bounded, and the evidence policy still sees the gap.
            effect = "blocks" if self.block else "sets a minimum tier"
            raise ValueError(f"rule {self.id!r} {effect}, so it must fail closed (on_unknown: trigger)")
        return self


SUPPORT_GROUP = "support_group"  # in an approval route: the service's own support group, from the CMDB


class ApprovalPolicy(_Frozen):
    """Who approves a ``normal`` change, by risk tier, and how long they have (A7)."""

    sla_hours: float = Field(default=24, gt=0, description="After this long without a decision, the run escalates once.")
    routes: dict[Tier, tuple[str, ...]] = Field(default_factory=lambda: {
        "low": (SUPPORT_GROUP,),  # a low-risk release with conditions is a normal change: someone checks them
        "moderate": (SUPPORT_GROUP,),
        "high": ("Change Advisory Board", "Application Security"),
        "very_high": ("Change Advisory Board", "Application Security"),
    })

    @model_validator(mode="after")
    def _check(self) -> "ApprovalPolicy":
        empty = [t for t in TIERS if not self.routes.get(t)]
        if empty:
            raise ValueError(f"every tier needs at least one approving group (a normal change always needs a human): {empty}")
        duplicated = [t for t, groups in self.routes.items() if len(set(groups)) != len(groups)]
        if duplicated:
            raise ValueError(f"a group is listed twice for {duplicated}")
        return self

    def groups_for(self, tier: Tier) -> tuple[str, ...]:
        return self.routes[tier]


class HealthSLO(_Frozen):
    """When production counts as unhealthy after a swap (A8). The change request's test plan states the same."""

    max_error_rate: float = Field(default=0.01, gt=0, lt=1, description="Http5xx / Requests since the swap.")
    max_response_time_ratio: float = Field(default=1.2, gt=1, description="Mean response time vs the pre-swap baseline.")
    max_response_time_seconds: float = Field(default=1.0, gt=0, description="A ceiling that holds even without a baseline.")
    min_requests: int = Field(default=100, ge=1, description="Fewer requests since the swap: the error rate is unknown, not 0.")


class DeployPolicy(_Frozen):
    """How a release is deployed and watched (A8)."""

    baseline_minutes: int = Field(default=30, ge=5, description="Production health before the swap: the comparison.")
    watch_minutes: int = Field(default=30, gt=0, description="How long production is watched after the swap.")
    poll_seconds: int = Field(default=60, gt=0, description="Time between two health checks.")
    breaches_to_rollback: int = Field(default=2, ge=1, description="Consecutive breached checks that trigger the rollback.")
    slo: HealthSLO = Field(default_factory=HealthSLO)
    # A migration whose name says it only adds (EF Core: 20261005120000_AddIdempotencyKey) stays in place when the
    # code is rolled back: the old code ignores a new column. Any other name is a manual step (fail closed).
    additive_migration: str = r"^\d*_?(Add|Create)[A-Z]"

    @model_validator(mode="after")
    def _check(self) -> "DeployPolicy":
        try:
            re.compile(self.additive_migration)
        except re.error as exc:
            raise ValueError(f"additive_migration is not a valid regular expression: {exc}") from None
        if self.poll_seconds > self.watch_minutes * 60:
            raise ValueError("poll_seconds is longer than the watch: production would be checked once at most")
        return self

    @property
    def polls(self) -> int:
        """Health checks in the watch window: one right after the swap, then one every ``poll_seconds``."""
        return max(1, (self.watch_minutes * 60) // self.poll_seconds)


class MemoryPolicy(_Frozen):
    """How long-term memory deduplicates, recalls and ages lessons (P2)."""

    duplicate_similarity: float = Field(default=0.85, gt=0, le=1, description="At least this similar: the same lesson, merged.")
    recall_k: int = Field(default=3, ge=1, le=10, description="At most this many lessons per run.")
    min_similarity: float = Field(default=0.35, ge=0, lt=1, description="Less similar to the run's query: not recalled.")
    half_life_days: float = Field(default=180, gt=0, description="A lesson not seen again for this long counts half.")
    ttl_days: int = Field(default=730, ge=1, description="Not seen again for this long: never recalled, and pruned.")
    min_weight: float = Field(default=0.2, ge=0, lt=1, description="Decayed confidence below this: not recalled, and pruned.")

    @model_validator(mode="after")
    def _check(self) -> "MemoryPolicy":
        if self.min_similarity >= self.duplicate_similarity:
            raise ValueError("min_similarity must be below duplicate_similarity: a duplicate is always relevant")
        return self


class KnowledgePolicy(_Frozen):
    """How the risk and writer nodes retrieve policy, template and runbook sections (P3)."""

    pool: int = Field(default=20, ge=1, le=200, description="Candidates from each search (full text, vector) before fusion.")
    rrf_k: int = Field(default=60, ge=1, description="Reciprocal rank fusion's constant: higher flattens the head of each list.")
    per_rule: int = Field(default=1, ge=1, le=5, description="Policy sections retrieved for each rule that fired.")
    max_policy_sections: int = Field(default=4, ge=1, le=10, description="At most this many policy sections per risk assessment.")


class ChangePolicy(_Frozen):
    version: str
    block_min_tier: Tier = "high"  # a blocked release is at least this risky
    score_tiers: dict[Tier, int]  # the lowest score for each tier above "low"
    rules: tuple[Rule, ...]
    approvals: ApprovalPolicy = Field(default_factory=ApprovalPolicy)
    deployment: DeployPolicy = Field(default_factory=DeployPolicy)
    memory: MemoryPolicy = Field(default_factory=MemoryPolicy)
    knowledge: KnowledgePolicy = Field(default_factory=KnowledgePolicy)

    @model_validator(mode="after")
    def _check(self) -> "ChangePolicy":
        if "low" in self.score_tiers:
            raise ValueError("score_tiers starts at 'moderate'; 'low' is every score below it")
        ordered = [self.score_tiers[t] for t in TIERS if t in self.score_tiers]
        if any(a >= b for a, b in itertools.pairwise(ordered)) or any(s <= 0 for s in ordered):
            raise ValueError("score_tiers must be positive and increase with the tier")
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate rule ids: {sorted({i for i in ids if ids.count(i) > 1})}")
        return self

    def tier_for_score(self, score: int) -> Tier:
        tier: Tier = "low"
        for candidate in TIERS:
            threshold = self.score_tiers.get(candidate)
            if threshold is not None and score >= threshold and TIER_RANK[candidate] > TIER_RANK[tier]:
                tier = candidate
        return tier


def load_policy(path: str | Path | None = None) -> ChangePolicy:
    """The policy at ``path``, or the packaged default. Raises ``PolicyError`` (never a half-loaded policy)."""
    source = Path(path) if path is not None else files("release_copilot.policies").joinpath(DEFAULT_POLICY_FILE)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))  # safe_load: a policy file can't construct objects
        return ChangePolicy.model_validate(raw)
    except yaml.YAMLError as exc:
        raise PolicyError(f"the policy is not valid YAML: {type(exc).__name__}") from None
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False))
        raise PolicyError(f"invalid change policy: {problems}") from None


def policy_fingerprint(policy: ChangePolicy) -> str:
    return hashlib.sha256(policy.model_dump_json().encode()).hexdigest()[:16]
