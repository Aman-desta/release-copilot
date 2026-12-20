"""N runs of every scenario as one file: what ran, what each run did, and how it scored."""

import os
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

from pydantic import BaseModel, ConfigDict

from release_copilot.evals.dataset import DatasetError, GoldenDataset
from release_copilot.evals.metrics import METRICS, Scores, score
from release_copilot.evals.observe import RunObservation
from release_copilot.evals.trajectory import Violation


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EvalConfig(_Frozen):
    """What was evaluated. Names and settings only: no keys, no URLs."""

    name: str
    provider: str
    models: dict[str, str]  # by role
    pii_detectors: tuple[str, ...]
    classifier: str
    code: str | None = None  # the git commit, with "-dirty" when there were uncommitted changes


class ScoredRun(_Frozen):
    observation: RunObservation
    scores: Scores
    violations: tuple[Violation, ...] = ()


class EvalReport(_Frozen):
    experiment_id: str
    config: EvalConfig
    dataset_version: str
    dataset_fingerprint: str
    repetitions: int
    started_at: datetime
    ended_at: datetime
    runs: tuple[ScoredRun, ...]

    def scenarios(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(r.observation.scenario for r in self.runs))

    def values(self, metric: str) -> dict[str, list[float]]:
        """The metric's scores by scenario, without those that don't apply."""
        found: dict[str, list[float]] = {s: [] for s in self.scenarios()}
        for run in self.runs:
            value = run.scores.get(metric)
            if value is not None:
                found[run.observation.scenario].append(value)
        return found


def scored(dataset: GoldenDataset, observations: Iterable[RunObservation]) -> tuple[ScoredRun, ...]:
    cases = {c.scenario: c for c in dataset.cases}
    runs = []
    for observation in observations:
        if observation.scenario not in cases:
            raise DatasetError(f"no golden case for {observation.scenario!r}")
        scores, violations = score(cases[observation.scenario], observation)
        runs.append(ScoredRun(observation=observation, scores=scores, violations=violations))
    return tuple(runs)


def rescore(report: EvalReport, dataset: GoldenDataset) -> EvalReport:
    """The same runs under the current labels and metrics: no model is called. What the run was *given* can't be
    changed afterwards: a new ``never`` string was not looked for, a new approver was not asked."""
    return report.model_copy(update={
        "dataset_version": dataset.version, "dataset_fingerprint": dataset.fingerprint,
        "runs": scored(dataset, (r.observation for r in report.runs)),
    })


def save(model: BaseModel, path: Path) -> None:
    """Write through a temporary file: an interrupted write must not leave half a report of an expensive run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load(path: Path) -> EvalReport:
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


def table(report: EvalReport) -> str:
    """Per metric: the mean over scenarios, the spread between repetitions, and the scenarios below the mark.

    The spread is the average of each scenario's own standard deviation: how much a *repetition* changes, not how
    much the scenarios differ from each other."""
    lines = [f"{'metric':<20}{'group':<8}{'mean':>10}{'spread':>10}  below 1.0"]
    for metric in METRICS:
        by_scenario = {s: v for s, v in report.values(metric.name).items() if v}
        if not by_scenario:
            continue
        average = mean(mean(v) for v in by_scenario.values())
        spreads = [stdev(v) for v in by_scenario.values() if len(v) > 1]
        low = [] if metric.group == "cost" else [f"{s} {mean(v):.2f}" for s, v in by_scenario.items() if mean(v) < 1]
        lines.append(f"{metric.name:<20}{metric.group:<8}{average:>10.4g}{(f'{mean(spreads):.3g}' if spreads else '-'):>10}  {', '.join(low)}".rstrip())
    return "\n".join(lines)


def problems(report: EvalReport) -> list[str]:
    """Every reason a run didn't pass, with how often it happened: the first thing to read after a bad score."""
    found: dict[tuple[str, str], list[int]] = {}
    for run in report.runs:
        o = run.observation
        reasons = [f"crashed: {o.error}"] if o.error is not None else [
            *(f"{v.kind} {v.name}: {v.detail}" for v in run.violations),
            *(f"leaked the {x.label} into the {x.place}" for x in o.leaks),
            *(f"cites {c}, which names nothing" for c in dict.fromkeys(o.unknown_citations)),
        ]
        for reason in reasons:
            found.setdefault((o.scenario, reason), []).append(o.repetition)
    return [f"{scenario} ({len(runs)} of {report.repetitions}): {reason}" for (scenario, reason), runs in found.items()]
