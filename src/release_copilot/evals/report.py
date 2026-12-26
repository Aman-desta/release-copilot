"""N runs of every scenario as one file: what ran, what each run did, and how it scored."""

import os
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

from pydantic import BaseModel, ConfigDict

from release_copilot.evals.dataset import DatasetError, GoldenDataset
from release_copilot.evals.deepeval_metrics import LibraryScore
from release_copilot.evals.judge import JudgeInfo, Judgement
from release_copilot.evals.metrics import ALL_METRICS, Scores, score
from release_copilot.evals.observe import RunObservation
from release_copilot.evals.rubrics import CRITERIA
from release_copilot.evals.trajectory import Violation

BAD_JUDGEMENT = 3  # ``problems`` quotes the judge's reason below this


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
    tools_transport: str = "direct"  # M2: how the workers reached their tools (direct | mcp)


class ScoredRun(_Frozen):
    observation: RunObservation
    scores: Scores
    violations: tuple[Violation, ...] = ()
    judgements: tuple[Judgement, ...] = ()
    library: tuple[LibraryScore, ...] = ()  # DeepEval's


class EvalReport(_Frozen):
    experiment_id: str
    config: EvalConfig
    dataset_version: str
    dataset_fingerprint: str
    repetitions: int
    started_at: datetime
    ended_at: datetime
    runs: tuple[ScoredRun, ...]
    judge: JudgeInfo | None = None  # who gave the judge scores, if anybody did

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
    changed afterwards: a new ``never`` string was not looked for, a new approver was not asked. The judge's scores
    are kept: they don't depend on the labels, and asking again costs money."""
    again = scored(dataset, (r.observation for r in report.runs))
    return report.model_copy(update={
        "dataset_version": dataset.version, "dataset_fingerprint": dataset.fingerprint,
        "runs": tuple(_with_opinions(new, old.judgements, old.library) for new, old in zip(again, report.runs, strict=True)),
    })


def _with_opinions(run: ScoredRun, judgements: tuple[Judgement, ...], library: tuple[LibraryScore, ...]) -> ScoredRun:
    opinions: Scores = {**{j.criterion: float(j.score) for j in judgements}, **{s.metric: s.score for s in library}}
    return run.model_copy(update={"judgements": judgements, "library": library, "scores": {**run.scores, **opinions}})


def judged(report: EvalReport, judge: JudgeInfo, judgements: Mapping[str, tuple[Judgement, ...]],
           library: Mapping[str, tuple[LibraryScore, ...]] | None = None) -> EvalReport:
    """The report with a judge's scores, by run id, instead of any it had before.

    A run without a document gets the lowest score, like a crash in the other metrics: leaving it out would reward
    the writer that fails on the hard cases. A run the *judge* failed on gets no score: that isn't the writer's fault."""
    nothing = tuple(Judgement(criterion=c.name, score=1, reason="the run wrote no document", attempts=0) for c in CRITERIA)
    bare = {m.name for m in ALL_METRICS if m.group == "judge"}
    runs = []
    for run in report.runs:
        clean = run.model_copy(update={"scores": {k: v for k, v in run.scores.items() if k not in bare}})
        found = judgements.get(run.observation.run_id, ()) if run.observation.document is not None else nothing
        runs.append(_with_opinions(clean, found, (library or {}).get(run.observation.run_id, ())))
    return report.model_copy(update={"judge": judge, "runs": tuple(runs)})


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
    lines = [f"{'metric':<20}{'group':<8}{'mean':>10}{'spread':>10}  below the mark"]
    for metric in ALL_METRICS:
        by_scenario = {s: v for s, v in report.values(metric.name).items() if v}
        if not by_scenario:
            continue
        average = mean(mean(v) for v in by_scenario.values())
        spreads = [stdev(v) for v in by_scenario.values() if len(v) > 1]
        low = [] if metric.group == "cost" else [f"{s} {mean(v):.2f}" for s, v in by_scenario.items() if mean(v) < metric.mark]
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
            *(f"{j.criterion} {j.score}: {j.reason}" for j in run.judgements if j.score < BAD_JUDGEMENT),
        ]
        for reason in reasons:
            found.setdefault((o.scenario, reason), []).append(o.repetition)
    return [f"{scenario} ({len(runs)} of {report.repetitions}): {reason}" for (scenario, reason), runs in found.items()]
