"""Online evaluation (O4): judge a sample of production runs after they finish, and alert when the scores drift.

Offline evals (O2) ask "is this change good?" on six scenarios we wrote. Online evals ask "is production still
good?" on the releases that really happened, which nobody labelled. So the only score is the judge's (O3), and the
only question is whether it moved: **drift** is the current window's scores against a reference window's.

**Why a scheduled job and not Langfuse's evaluators** (D90). Langfuse 4 can run an LLM judge on a sample of
observations, but its prompt reads an observation's input and output. Our judge needs the document *and* the
evidence it was written from, which no single observation holds, and in production the trace content is redacted or
hidden (O1). Its prompt would also not be our calibrated rubric (O3). So this job reads the finished runs from our own
database, judges them with ``evals.judge``, sends the scores to Langfuse on each run's trace, and checks drift
itself. Langfuse's own score alerts can still watch those scores as a second line.

**Sampling is by hash, not by dice.** ``sampled(run_id, rate)`` is the same answer every time for the same run: a
job that runs twice over a window judges the same runs (and overwrites the same score ids) instead of paying twice
for a different sample. At the cost of being predictable: anybody who knows the rule can tell which runs are judged.
"""

import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from release_copilot.agents.assessment import ReleaseAssessment
from release_copilot.documents.facts import document_context
from release_copilot.evals.compare import MIN_REPETITIONS, ROUNDING, bootstrap_delta
from release_copilot.evals.document import WrittenDocument, written_document
from release_copilot.evals.judge import Judge, JudgeInfo, judge_all
from release_copilot.evals.rubrics import CRITERIA, SCALE
from release_copilot.persistence.runs import RunRecord, RunStore

SCORE_PREFIX = "online_"  # online scores in Langfuse are ``online_faithfulness``..., apart from the experiments' ones


class DriftError(ValueError):
    """Two windows that can't be compared: judged by different judges or rubrics."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OnlineRun(_Frozen):
    """A finished production run with a stored document: what the judge reads."""

    run_id: str
    trace_id: str | None = None
    release: str
    finished_at: datetime
    document: WrittenDocument


class OnlineScore(_Frozen):
    run_id: str
    trace_id: str | None = None
    criterion: str
    score: int
    reason: str


class OnlineWindow(_Frozen):
    """One job's work: which runs finished in [since, until), how many were sampled, and their scores."""

    judge: JudgeInfo
    since: datetime
    until: datetime
    rate: float
    finished: int  # runs with a document that finished in the window
    sampled: int
    scores: tuple[OnlineScore, ...] = ()
    failed: tuple[str, ...] = ()  # "run_id criterion: why" for judgements the judge couldn't give

    def values(self, criterion: str) -> list[float]:
        return [float(s.score) for s in self.scores if s.criterion == criterion]


class DriftPolicy(_Frozen):
    """When a window's scores count as drifted from the reference's. Scores are the judge's 1-5."""

    min_samples: int = Field(default=10, ge=MIN_REPETITIONS)  # per criterion, in each window
    max_drop: float = Field(default=0.5, ge=0)  # the mean may fall by this much (when the bootstrap says it fell)
    low_score: int = Field(default=2, ge=SCALE[0], le=SCALE[-1])  # a score at or below this is a bad document
    max_low_share_increase: float = Field(default=0.15, ge=0, le=1)  # the share of bad documents may grow by this much

    @model_validator(mode="after")
    def _sane(self) -> "DriftPolicy":
        if self.low_score >= SCALE[-1]:
            raise ValueError("low_score must leave at least the top score as not low")
        return self


class DriftAlert(_Frozen):
    criterion: str
    kind: Literal["insufficient", "drop", "low_scores"]
    detail: str
    reference: float | None = None  # the reference window's mean (drop) or share of low scores (low_scores)
    current: float | None = None


# ----------------------------------------------------------------------------------------------- sampling


def sampled(run_id: str, rate: float) -> bool:
    """Whether ``run_id`` is in a ``rate`` sample (0 to 1): the first 8 bytes of its SHA-256 as a fraction of 2**64.

    Deterministic, uniform, and nested: a run sampled at 5% is also sampled at 10%."""
    if not 0 <= rate <= 1:
        raise ValueError("rate is a fraction between 0 and 1")
    fraction = int.from_bytes(hashlib.sha256(run_id.encode()).digest()[:8], "big") / 2**64
    return fraction < rate


# ------------------------------------------------------------------------------------------------ sources


class OnlineSource(Protocol):
    async def finished(self, since: datetime, until: datetime) -> list[OnlineRun]:
        """The runs that finished in [since, until) and stored a document, oldest first."""
        ...


StateReader = Callable[[str], Awaitable[Mapping[str, Any] | None]]


class StateSource:
    """Production: the run records (P1) say which runs finished and on which thread; the thread's last checkpoint
    holds the assessment and the stored document. Nothing is re-run and no system is called."""

    def __init__(self, runs: RunStore, state: StateReader) -> None:
        self.runs, self.state = runs, state

    async def finished(self, since: datetime, until: datetime) -> list[OnlineRun]:
        found = []
        for record in await self.runs.finished(since, until):
            values = await self.state(record.thread_id)
            run = online_run(record, values) if values is not None else None
            if run is not None:
                found.append(run)
        return found


def online_run(record: RunRecord, values: Mapping[str, Any]) -> OnlineRun | None:
    """The judge's view of a finished run, from its state; None when the run stored no document."""
    assessment: ReleaseAssessment | None = values.get("assessment")
    document = values.get("document")
    stored = getattr(document, "record", None)
    if assessment is None or stored is None or record.finished_at is None:
        return None
    # No forbidden strings here: production has no golden case. G1 already redacted the evidence the writer saw.
    written = written_document(stored.markdown, assessment, document_context(assessment), never={})
    return OnlineRun(run_id=record.run_id, trace_id=record.trace_id, release=record.release, finished_at=record.finished_at, document=written)


def checkpoint_state(checkpointer: Any) -> StateReader:
    """A ``StateReader`` over a LangGraph checkpointer: the channel values of a thread's latest checkpoint."""

    async def read(thread_id: str) -> Mapping[str, Any] | None:
        found = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}})
        return None if found is None else found.checkpoint["channel_values"]

    return read


# ------------------------------------------------------------------------------------------------ judging


async def score_window(source: OnlineSource, judge: Judge, info: JudgeInfo, *, since: datetime, until: datetime,
                       rate: float, parallel: int = 4) -> OnlineWindow:
    """Judge the sampled runs of one window on every criterion."""
    if since >= until:
        raise ValueError("the window is empty: since must be before until")
    runs = await source.finished(since, until)
    picked = {r.run_id: r for r in runs if sampled(r.run_id, rate)}
    done, failed = await judge_all(judge, {k: r.document for k, r in picked.items()}, parallel=parallel)
    scores = tuple(
        OnlineScore(run_id=run_id, trace_id=picked[run_id].trace_id, criterion=criterion, score=j.score, reason=j.reason)
        for (run_id, criterion), j in sorted(done.items())
    )
    return OnlineWindow(judge=info, since=since, until=until, rate=rate, finished=len(runs), sampled=len(picked), scores=scores,
                        failed=tuple(f"{run_id} {criterion}: {why}" for (run_id, criterion), why in sorted(failed.items())))


def score_payloads(window: OnlineWindow) -> list[dict[str, Any]]:
    """Langfuse ``POST /api/public/scores`` bodies, one per score on its run's trace. Stable ids: a second job over the
    same window overwrites instead of adding. Runs without a trace (tracing was off) are skipped."""
    return [
        {"id": f"online-{s.run_id}-{s.criterion}", "traceId": s.trace_id, "name": SCORE_PREFIX + s.criterion, "value": s.score,
         "dataType": "NUMERIC", "comment": s.reason, "metadata": {"judge": window.judge.model, "rubric": window.judge.rubric}}
        for s in window.scores if s.trace_id is not None
    ]


# -------------------------------------------------------------------------------------------------- drift


def low_share(scores: Sequence[float], low_score: int) -> float:
    """The share of scores at or below ``low_score``."""
    return sum(1 for s in scores if s <= low_score + ROUNDING) / len(scores)


def detect_drift(reference: OnlineWindow, current: OnlineWindow, policy: DriftPolicy, *, seed: int = 0) -> tuple[DriftAlert, ...]:
    """What moved between two windows, per criterion. The contract is in tests/test_online.py (the ``drift`` tests).

    - ``DriftError`` if the windows were judged by different judges or rubrics (``JudgeInfo`` differs): a new judge
      moves the scores by itself, and that would look like the product drifting.
    - Per criterion in ``CRITERIA`` order, with each window's ``values(criterion)``:
      - fewer than ``policy.min_samples`` in either window: one ``insufficient`` alert (naming the counts), and
        nothing else for that criterion. Silence must not read as "no drift": a sampler that stopped working looks
        exactly like a quiet week.
      - ``drop``: ``bootstrap_delta({"window": ref}, {"window": cur}, higher_is_better=True, seed=seed)`` says
        ``regressed`` **and** the mean fell by more than ``policy.max_drop`` (+ ``ROUNDING``). ``reference`` and
        ``current`` are the two means.
      - ``low_scores``: ``low_share`` of the current window minus that of the reference is more than
        ``policy.max_low_share_increase`` (+ ``ROUNDING``). ``reference`` and ``current`` are the two shares. This
        catches a tail the mean hides: a few documents falling apart while the rest get slightly better.
      - A criterion can have both ``drop`` and ``low_scores``, in that order.
    - ``detail`` is free text for people; tests read ``kind``, ``criterion`` and the numbers.
    """
    if reference.judge != current.judge:
        raise DriftError("the windows were judged by different judges or rubrics")

    alerts: list[DriftAlert] = []

    for criterion in CRITERIA:
        reference_values = reference.values(criterion.name)
        current_values = current.values(criterion.name)

        if len(reference_values) < policy.min_samples or len(current_values) < policy.min_samples:
            alerts.append(DriftAlert(
                criterion=criterion.name,
                kind="insufficient",
                detail=(
                    f"{len(reference_values)} reference and {len(current_values)} current samples; "
                    f"need at least {policy.min_samples}"
                ),
            ))
            continue

        delta = bootstrap_delta(
            {"window": reference_values},
            {"window": current_values},
            higher_is_better=True,
            seed=seed,
        )

        mean_drop = delta.baseline - delta.candidate
        if delta.verdict == "regressed" and mean_drop > policy.max_drop + ROUNDING:
            alerts.append(DriftAlert(
                criterion=criterion.name,
                kind="drop",
                detail=f"mean fell from {delta.baseline:.3g} to {delta.candidate:.3g}",
                reference=delta.baseline,
                current=delta.candidate,
            ))

        reference_low_share = low_share(reference_values, policy.low_score)
        current_low_share = low_share(current_values, policy.low_score)
        low_share_increase = current_low_share - reference_low_share
        if low_share_increase > policy.max_low_share_increase + ROUNDING:
            alerts.append(DriftAlert(
                criterion=criterion.name,
                kind="low_scores",
                detail=(
                    f"share at or below {policy.low_score} grew from "
                    f"{reference_low_share:.0%} to {current_low_share:.0%}"
                ),
                reference=reference_low_share,
                current=current_low_share,
            ))

    return tuple(alerts)


def describe_window(window: OnlineWindow) -> str:
    lines = [(f"{window.since:%Y-%m-%d %H:%M} to {window.until:%Y-%m-%d %H:%M}: {window.finished} finished, "
              f"{window.sampled} sampled ({window.rate:.0%}), judge {window.judge.model}")]
    for c in CRITERIA:
        values = window.values(c.name)
        if values:
            lines.append(f"  {c.name:<22} mean {sum(values) / len(values):.2f} over {len(values)}")
    lines += [f"! {f}" for f in window.failed]
    return "\n".join(lines)

