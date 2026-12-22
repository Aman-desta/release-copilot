"""Two configurations, the same scenarios, N runs each: which differences are real?

Two averages always differ a little, because models answer differently every time. The question is whether the
difference is bigger than that noise. A bootstrap answers it without assuming a bell curve, which 0/1 scores and
costs don't follow: draw the runs again, with replacement, thousands of times, and look at how much the difference
moves. If 95% of the draws agree on its direction, it is reported; otherwise the honest answer is "can't tell".
"""

import random
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from release_copilot.evals.metrics import ALL_METRICS
from release_copilot.evals.report import EvalReport

Verdict = Literal["improved", "regressed", "no clear difference", "inconclusive"]
# Below this a resample can only repeat a handful of values, and the interval looks far more certain than it is.
MIN_REPETITIONS = 5
RESAMPLES = 2000
# Sums of decimals are off by about 1e-16, so an end that should be 0 can land just beside it. Far below any real score.
ROUNDING = 1e-9


class CompareError(ValueError):
    """The two reports can't be compared: different labels or different scenarios."""


class Delta(BaseModel):
    """candidate minus baseline, and the interval that difference plausibly lies in."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline: float
    candidate: float
    delta: float
    low: float
    high: float
    verdict: Verdict


class Comparison(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline: str
    candidate: str
    scenarios: tuple[str, ...]
    metrics: dict[str, Delta]


def bootstrap_delta(
    baseline: Mapping[str, Sequence[float]],
    candidate: Mapping[str, Sequence[float]],
    *,
    higher_is_better: bool,
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> Delta:
    """Compare one metric. Both mappings hold each scenario's scores, one per repetition, for the same scenarios.
    The contract is in tests/test_evals.py (the ``bootstrap`` tests).

    - A configuration's value is the mean of its **per-scenario means**, so every scenario weighs the same even when
      it has more runs. ``delta`` is the candidate's value minus the baseline's, from the real scores.
    - One resample: for each scenario and each configuration separately, draw as many scores as it has, with
      replacement, **from that scenario's own scores**. Then compute the delta the same way. Never mix scenarios:
      that would count "some scenarios are harder" as noise and hide real differences.
    - ``low`` and ``high`` are the 2.5th and 97.5th percentiles of ``resamples`` such deltas.
    - ``verdict``: ``inconclusive`` if any scenario has fewer than ``MIN_REPETITIONS`` scores on either side. Else
      ``no clear difference`` if the interval contains 0 (its ends included, give or take ``ROUNDING``). Else ``improved`` or ``regressed``,
      which depends on ``higher_is_better``: a lower cost is an improvement.
    - The same input and ``seed`` give the same result: use your own ``random.Random(seed)``, not the global one.
    - ``ValueError`` if the two don't cover the same scenarios, if there are none, or if one has no scores.
    """
    baseline_names = set(baseline)
    candidate_names = set(candidate)
    if baseline_names != candidate_names or not baseline_names:
        raise ValueError("baseline and candidate must cover the same non-empty scenarios")
    if any(not baseline[name] or not candidate[name] for name in baseline_names):
        raise ValueError("each scenario must have at least one score")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")

    # Sorting makes the random draw sequence independent of mapping insertion order.
    scenarios = tuple(sorted(baseline_names))

    def aggregate(scores: Mapping[str, Sequence[float]]) -> float:
        return sum(sum(scores[name]) / len(scores[name]) for name in scenarios) / len(scenarios)

    baseline_value = aggregate(baseline)
    candidate_value = aggregate(candidate)
    delta = candidate_value - baseline_value

    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        resampled_baseline = {
            name: [rng.choice(baseline[name]) for _ in baseline[name]]
            for name in scenarios
        }
        resampled_candidate = {
            name: [rng.choice(candidate[name]) for _ in candidate[name]]
            for name in scenarios
        }
        deltas.append(aggregate(resampled_candidate) - aggregate(resampled_baseline))

    def percentile(values: Sequence[float], percentage: float) -> float:
        ordered = sorted(values)
        position = (len(ordered) - 1) * percentage
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    low = percentile(deltas, 0.025)
    high = percentile(deltas, 0.975)

    if any(
        len(baseline[name]) < MIN_REPETITIONS or len(candidate[name]) < MIN_REPETITIONS
        for name in scenarios
    ):
        verdict: Verdict = "inconclusive"
    elif low <= ROUNDING and high >= -ROUNDING:
        verdict = "no clear difference"
    else:
        positive = delta > 0
        improved = positive if higher_is_better else not positive
        verdict = "improved" if improved else "regressed"

    return Delta(
        baseline=baseline_value,
        candidate=candidate_value,
        delta=delta,
        low=low,
        high=high,
        verdict=verdict,
    )


def compare(baseline: EvalReport, candidate: EvalReport, *, seed: int = 0) -> Comparison:
    """Every metric both reports have scores for. Scores of ``None`` (doesn't apply, unknown cost) are left out; a
    scenario without scores on one side is left out of that metric on both, or the two would average different work."""
    if baseline.dataset_fingerprint != candidate.dataset_fingerprint:
        raise CompareError("the reports were scored with different labels: score both again with `evals score`")
    if set(baseline.scenarios()) != set(candidate.scenarios()):
        raise CompareError(f"the reports cover different scenarios: {baseline.scenarios()} and {candidate.scenarios()}")
    if baseline.judge is not None and candidate.judge is not None and baseline.judge != candidate.judge:
        raise CompareError("the reports were judged by different judges or rubrics: run `evals judge` on both again")
    metrics = {}
    for metric in ALL_METRICS:
        old, new = baseline.values(metric.name), candidate.values(metric.name)
        shared = [s for s in baseline.scenarios() if old.get(s) and new.get(s)]
        if shared:
            metrics[metric.name] = bootstrap_delta(
                {s: old[s] for s in shared}, {s: new[s] for s in shared}, higher_is_better=metric.higher_is_better, seed=seed)
    return Comparison(baseline=baseline.config.name, candidate=candidate.config.name, scenarios=baseline.scenarios(), metrics=metrics)
