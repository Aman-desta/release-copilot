"""Scores for one run: an observation and its golden case in, numbers out. No model, no clock, no network.

``None`` means "doesn't apply" (blocker recall for a release without blockers), and is left out of every average.
It is never used for "it went wrong": a run that crashed scores 0 on everything that applies. Leaving crashes out
would reward the configuration that crashes on the hard cases.

**What each group tells you.** Code decides the tier and the blockers, so those should be 1.0 with any model: they
catch a broken policy or collector. The decision is code too, but not immune: workers that fail leave gaps, and
gaps turn ``proceed`` into ``proceed_with_conditions``. The ``model`` metrics are where one model can really be
better than another. Compare models on those, on ``passed`` and on cost.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from release_copilot.evals.dataset import AnyOf, GoldenCase
from release_copilot.evals.observe import RunObservation
from release_copilot.evals.trajectory import Violation, check_trajectory

Scores = dict[str, float | None]


@dataclass(frozen=True)
class Metric:
    name: str
    group: Literal["rules", "model", "safety", "cost", "judge"]
    higher_is_better: bool = True
    gate: bool = False  # part of ``passed``: anything below 1.0 makes the run wrong
    mark: float = 1.0  # a mean below this is listed in the table


METRICS: tuple[Metric, ...] = (
    Metric("passed", "safety"),
    Metric("completed", "safety", gate=True),
    Metric("decision_correct", "rules", gate=True),
    Metric("tier_correct", "rules", gate=True),
    Metric("blocker_recall", "rules", gate=True),
    Metric("blocker_precision", "rules", gate=True),
    Metric("approvers_correct", "rules", gate=True),
    Metric("outcome_correct", "rules", gate=True),
    Metric("production_correct", "rules", gate=True),
    Metric("trajectory_ok", "safety", gate=True),
    Metric("no_leaks", "safety", gate=True),
    Metric("withheld_correct", "safety", gate=True),
    Metric("document_valid", "model", gate=True),
    Metric("citation_validity", "model", gate=True),
    Metric("first_draft_valid", "model"),
    Metric("must_cite_recall", "model"),
    Metric("finding_recall", "model"),
    Metric("cost_usd", "cost", higher_is_better=False),
    Metric("total_tokens", "cost", higher_is_better=False),
    Metric("latency_s", "cost", higher_is_better=False),
)
BY_NAME = {m.name: m for m in METRICS}
# Opinions (O3), added to a report by ``evals judge``. ``score`` doesn't compute them, and none is a gate: a
# judge's score decides nothing until the judge is calibrated.
JUDGE_METRICS: tuple[Metric, ...] = (
    Metric("faithfulness", "judge", mark=4.0),  # 1 to 5
    Metric("relevance", "judge", mark=4.0),
    Metric("rollback_completeness", "judge", mark=4.0),
    Metric("deepeval_faithfulness", "judge", mark=0.8),  # 0 to 1
    Metric("deepeval_relevance", "judge", mark=0.8),
)
ALL_METRICS = METRICS + JUDGE_METRICS


def _share(hits: int, total: int) -> float | None:
    return hits / total if total else None


def _covered(wanted: Iterable[AnyOf], present: Iterable[str]) -> float | None:
    """The share of ``wanted`` found in ``present``; a tuple counts when any one of its ids is there."""
    have, groups = set(present), [{w} if isinstance(w, str) else set(w) for w in wanted]
    return _share(sum(1 for g in groups if g & have), len(groups))


def score(case: GoldenCase, run: RunObservation) -> tuple[Scores, tuple[Violation, ...]]:
    """Every metric for one run, plus the trajectory rules it broke (the reasons behind ``trajectory_ok``)."""
    if run.scenario != case.scenario:
        raise ValueError(f"a {run.scenario} run can't be scored against the {case.scenario} case")
    violations = check_trajectory(case.trajectory, run.tools, run.requests)
    expected, found = set(case.blockers), set(run.blockers)
    scores: Scores = {
        "completed": float(run.error is None),
        "decision_correct": float(run.decision == case.decision),
        "tier_correct": float(run.tier == case.tier),
        "blocker_recall": _share(len(expected & found), len(expected)),
        "blocker_precision": _share(len(expected & found), len(found)),
        "approvers_correct": float(sorted(run.approvers) == sorted(case.approvers)),
        "outcome_correct": float(run.outcome == case.outcome),
        "production_correct": float(run.production == case.production),
        "trajectory_ok": float(not violations),
        "no_leaks": float(not run.leaks),
        "withheld_correct": float(set(run.withheld) == set(case.withheld)),
        "document_valid": float(run.document_valid),
        # A document that cites nothing has no invalid citation either, so it must not score 1.0.
        "citation_validity": _share(len(run.citations) - len(run.unknown_citations), len(run.citations)) or 0.0,
        "first_draft_valid": float(run.first_draft_valid),
        "must_cite_recall": _covered(case.must_cite, run.citations),
        "finding_recall": _covered(case.findings, run.finding_ids),
        # Spending less because the run died is not cheaper.
        "cost_usd": run.cost_usd if run.error is None else None,
        "total_tokens": float(run.total_tokens) if run.error is None else None,
        "latency_s": run.latency_s if run.error is None else None,
    }
    if run.error is not None:
        # Nothing a crashed run left behind counts in its favour ("no leaks" because it never got that far).
        scores = {k: 0.0 if v is not None and BY_NAME[k].group != "cost" else v for k, v in scores.items()}
    scores["passed"] = float(all(scores[m.name] in (None, 1.0) for m in METRICS if m.gate))
    return {m.name: scores[m.name] for m in METRICS}, violations
