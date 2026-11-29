"""Durable runs: start a release, or pick up where a crashed run stopped, without repeating what it finished (P1).

    async with open_persistence(settings) as p:
        graph = build_supervisor(box, checkpointer=p.checkpointer, ...)
        result = await run_release(graph, identity, runs=p.runs, audit=p.audit)

``run_release`` is the one way in. Under the release's lock it reads the latest run (``runs``) and that run's
checkpoint thread, asks ``plan_run`` what to do, and does it:

    start    a new run (attempt 1, or attempt n+1 when a re-run is asked for), on its own thread
    resume   the same run, same run_id and thread: ``ainvoke(None)`` runs only the nodes that didn't finish
    done     the latest run finished: return it, run nothing (running a release twice doesn't do it twice)
    wait     the latest run is waiting for a human (an ``interrupt()``, A7): only the approval resumes it
    refuse   the latest run keeps failing (``MAX_RESUMES``): a person has to look

``wake_release`` is the other way in, for a run that waits (A7): the ServiceNow webhook and the SLA timer call it.
It resumes the thread with ``Command(resume=wake)`` only if the thread is really stopped at an ``interrupt()``;
anything else (a duplicate callback after the run moved on, a release nobody runs) is a no-op. It never
*starts* or *crash-resumes* a run: that is ``run_release``'s decision, with its resume limit.

**What "without repeating side effects" rests on.** The checkpointer saves a node's writes when the node
finishes. A crash *inside* a node loses that node's progress, so on resume the node runs again from its start.
Everything a node does to the outside world must therefore be safe to do twice: the writes are "ensure state"
(D22, D40, D41), and they keep the same idempotency keys because the run keeps its ``run_id``. The checkpointer
makes *finished* work durable; idempotency makes *unfinished* work safe to repeat. The audit trail shows it: the
repeated call is a second ``started``/``succeeded`` pair with ``writes=0``.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from release_copilot.agents.budget import RunBudget
from release_copilot.agents.supervisor import (
    DEFAULT_BUDGET,
    SupervisorRun,
    run_supervisor,
)
from release_copilot.evidence.model import ReleaseIdentity
from release_copilot.integrations.audit import AuditSink
from release_copilot.persistence.runs import RunRecord, RunStore

MAX_RESUMES = 3  # a run that has needed this many resumes is failing for a reason a retry won't fix
RunAction = Literal["start", "resume", "done", "wait", "refuse"]


class ThreadState(BaseModel):
    """What a run's checkpoint thread says about it. The source of truth: the ``runs`` row can be stale."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpointed: bool = Field(default=False, description="The thread has at least one checkpoint.")
    next: tuple[str, ...] = Field(default=(), description="The nodes that would run next; empty when the graph ended.")
    interrupted: bool = Field(default=False, description="A node called interrupt() and is waiting for a resume value.")

    @property
    def finished(self) -> bool:
        return self.checkpointed and not self.next


class RunPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: RunAction
    release: str
    run_id: str  # the run to start, continue, or report
    attempt: int = Field(ge=1)
    thread_id: str
    reason: str = Field(min_length=1, description="One sentence, for logs and the CLI.")


def attempt_thread_id(release: str, attempt: int) -> str:
    """``release:payments-api@2.4.0`` for the first attempt, ``release:payments-api@2.4.0#2`` for a re-run.

    A re-run gets a new thread instead of reusing the finished one: the supervisor's list channels have
    append reducers, so a second run on the same thread would add its reports to the first run's.
    """
    return f"release:{release}" if attempt == 1 else f"release:{release}#{attempt}"


# ------------------------------------------------------------------------------------------- YOUR PART


def plan_run(
    release: str,
    latest: RunRecord | None,
    thread: ThreadState,
    *,
    rerun: bool,
    new_run_id: str,
    max_resumes: int = MAX_RESUMES,
) -> RunPlan:
    """What ``run_release`` should do for ``release`` . Pure: no I/O, so every case is a unit test.

    ``latest`` is the release's latest run (``None``: never run); ``thread`` is that run's checkpoint thread
    (``ThreadState()`` when there is no run). The contract is in tests/test_durable.py (the ``plan_run`` tests).

    1. **Never run** (``latest is None``): ``start`` attempt 1 on ``attempt_thread_id(release, 1)`` with
       ``new_run_id``. (``rerun`` changes nothing here: there is nothing to re-run.)
    2. **Finished** (``thread.finished``): with ``rerun``, ``start`` attempt ``latest.attempt + 1`` on its own
       thread with ``new_run_id``; without it, ``done`` (report ``latest``, run nothing). Trust the thread, not
       ``latest.status``: a process can die after the graph ended and before the row said so.
    3. **Not finished** (no checkpoint, or ``thread.next`` not empty). This is ``latest``'s own run, so the plan
       keeps its ``run_id``, ``attempt`` and ``thread_id`` whatever the action, and ``rerun`` is ignored (a run
       still in progress is finished first, never abandoned). In this order:
       a. ``thread.interrupted`` → ``wait``: a human decision resumes it, not a retry;
       b. ``latest.resumes >= max_resumes`` → ``refuse``;
       c. no checkpoint at all (the process died before the graph saved anything) → ``start``: the same run
          again from its input;
       d. otherwise → ``resume``.

    ``reason``: one short sentence saying why (any wording; the tests only check it isn't empty).
    """
    if latest is None:
        return RunPlan(
            action="start",
            release=release,
            run_id=new_run_id,
            attempt=1,
            thread_id=attempt_thread_id(release, 1),
            reason="first run of this release",
        )

    if thread.finished:
        if rerun:
            attempt = latest.attempt + 1
            return RunPlan(
                action="start",
                release=release,
                run_id=new_run_id,
                attempt=attempt,
                thread_id=attempt_thread_id(release, attempt),
                reason=f"re-run requested: attempt {attempt} after {latest.run_id} finished",
            )
        return RunPlan(
            action="done",
            release=release,
            run_id=latest.run_id,
            attempt=latest.attempt,
            thread_id=latest.thread_id,
            reason=f"{latest.run_id} already finished; nothing to run (use --rerun to run it again)",
        )

    action: RunAction
    if thread.interrupted:
        action = "wait"
        reason = f"{latest.run_id} is waiting for a human decision; only the approval resumes it"
    elif latest.resumes >= max_resumes:
        action = "refuse"
        reason = f"{latest.run_id} was resumed {latest.resumes} times (limit {max_resumes}); a person has to look"
    elif not thread.checkpointed:
        action = "start"
        reason = f"{latest.run_id} stopped before its first checkpoint; starting it again from its input"
    else:
        action = "resume"
        reason = f"{latest.run_id} stopped before finishing; resuming from its last checkpoint"

    return RunPlan(
        action=action,
        release=release,
        run_id=latest.run_id,
        attempt=latest.attempt,
        thread_id=latest.thread_id,
        reason=reason,
    )


# ---------------------------------------------------------------------------------------------- running


@dataclass(frozen=True)
class ReleaseRun:
    plan: RunPlan
    record: RunRecord | None  # the run after this call: started, resumed, or the one reported
    result: SupervisorRun | None = None  # None when nothing ran (done, wait, refuse)


async def thread_state(graph: CompiledStateGraph, thread_id: str) -> ThreadState:
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return ThreadState(
        checkpointed=snapshot.created_at is not None,
        next=tuple(snapshot.next),
        interrupted=any(task.interrupts for task in snapshot.tasks),
    )


def new_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:12]}"


async def run_release(
    graph: CompiledStateGraph,
    identity: ReleaseIdentity,
    *,
    runs: RunStore,
    audit: AuditSink | None = None,
    rerun: bool = False,
    scenario: str | None = None,
    budget: RunBudget = DEFAULT_BUDGET,
    callbacks: list[Any] | None = None,
    max_resumes: int = MAX_RESUMES,
    run_id: str | None = None,
) -> ReleaseRun:
    """Start or continue ``identity``'s release (see the module docstring). ``graph`` must have a checkpointer.

    Raises ``RunInProgress`` if another process is running this release. An exception from the graph is marked
    on the run (``failed``) and re-raised: the checkpoint keeps what finished, and the next call resumes it.
    A resumed run keeps its own scenario (the one it started with), whatever ``scenario`` says now.
    """
    if graph.checkpointer is None:
        raise ValueError("run_release needs a graph compiled with a checkpointer")
    release = identity.correlation_id
    async with runs.lock(release):
        latest = await runs.latest(release)
        thread = await thread_state(graph, latest.thread_id) if latest is not None else ThreadState()
        plan = plan_run(release, latest, thread, rerun=rerun, new_run_id=run_id or new_run_id(), max_resumes=max_resumes)
        if plan.action in ("done", "wait", "refuse"):
            return ReleaseRun(plan=plan, record=latest)

        if latest is not None and plan.run_id == latest.run_id:
            record = await runs.update(plan.run_id, status="running", resumes=latest.resumes + 1, error_type=None)
        else:
            record = await runs.create(RunRecord(
                run_id=plan.run_id, release=release, attempt=plan.attempt, thread_id=plan.thread_id, scenario=scenario,
            ))
        try:
            result = await run_supervisor(
                graph, identity, run_id=record.run_id, thread_id=record.thread_id, scenario=record.scenario,
                budget=budget, callbacks=callbacks, resume=plan.action == "resume", audit=audit,
            )
        except BaseException as exc:
            # Best effort: a killed process never gets here, and that is fine (the checkpoint decides, not this row).
            await runs.update(record.run_id, status="failed", error_type=type(exc).__name__)
            raise
        record = await record_invocation(runs, record, result, await thread_state(graph, record.thread_id))
        return ReleaseRun(plan=plan, record=record, result=result)


WakeAction = Literal["resumed", "not_waiting", "unknown"]


@dataclass(frozen=True)
class WakeResult:
    action: WakeAction
    release: str
    reason: str
    record: RunRecord | None = None  # the run after the wake (resumed), or the latest run as found
    result: SupervisorRun | None = None  # None unless resumed


async def wake_release(
    graph: CompiledStateGraph,
    release: str,
    *,
    runs: RunStore,
    wake: Mapping[str, Any],
    audit: AuditSink | None = None,
    budget: RunBudget = DEFAULT_BUDGET,
    callbacks: list[Any] | None = None,
) -> WakeResult:
    """Resume ``release``'s latest run if it is waiting at an ``interrupt()`` (A7); otherwise do nothing.

    ``wake`` says why (``{"source": "servicenow", ...}``, ``{"source": "sla"}``): the node it resumes reads the
    decision from ServiceNow, never from here. Raises ``RunInProgress`` if the release's lock is held: the run is
    busy, and the caller should come back (the webhook answers 409 so ServiceNow retries). A wake that arrives
    while the run is between "asked" and "waiting" is not lost even if dropped: the wait node reads before it waits.
    """
    if graph.checkpointer is None:
        raise ValueError("wake_release needs a graph compiled with a checkpointer")
    if not wake:
        raise ValueError("a wake must not be empty: LangGraph ignores a falsy resume value")
    async with runs.lock(release):
        latest = await runs.latest(release)
        if latest is None:
            return WakeResult(action="unknown", release=release, reason=f"{release} has no runs: nothing to wake")
        config: RunnableConfig = {"configurable": {"thread_id": latest.thread_id}}
        snapshot = await graph.aget_state(config)
        if not any(task.interrupts for task in snapshot.tasks):
            state = "finished" if snapshot.created_at is not None and not snapshot.next else "not stopped at an approval"
            return WakeResult(action="not_waiting", release=release, reason=f"{latest.run_id} is {state}: the wake changes nothing", record=latest)

        identity: ReleaseIdentity = snapshot.values["identity"]
        record = await runs.update(latest.run_id, status="running", error_type=None)  # not a crash: resumes stays as it is
        try:
            result = await run_supervisor(
                graph, identity, run_id=record.run_id, thread_id=record.thread_id, scenario=record.scenario,
                budget=budget, callbacks=callbacks, audit=audit, wake=wake,
            )
        except BaseException as exc:
            await runs.update(record.run_id, status="failed", error_type=type(exc).__name__)
            raise
        record = await record_invocation(runs, record, result, await thread_state(graph, record.thread_id))
        return WakeResult(action="resumed", release=release, reason=f"{record.run_id} woke up ({wake.get('source', 'wake')}): {record.status}", record=record, result=result)


async def record_invocation(runs: RunStore, record: RunRecord, result: SupervisorRun, after: ThreadState) -> RunRecord:
    """Add one invocation's usage to the run, and set its status and outcome from where the thread stopped."""
    cost = result.usage.get("total_cost_usd")
    status = "waiting" if after.interrupted else "succeeded" if after.finished else "running"
    return await runs.update(
        record.run_id,
        status=status,
        total_tokens=record.total_tokens + result.usage.get("total_tokens", 0),
        cost_usd=None if cost is None and record.cost_usd is None else (record.cost_usd or 0.0) + (cost or 0.0),
        outcome=run_outcome(result),
        finished_at=datetime.now(UTC) if status == "succeeded" else None,
        trace_id=result.trace_id,
    )


def run_outcome(result: SupervisorRun) -> dict[str, Any]:
    """Labels and ids for the ``runs`` row: what a dashboard filters on. No content (findings' text, the document)."""
    a = result.assessment
    outcome: dict[str, Any] = {"coverage": a.coverage.status, "findings": len(a.findings), "gaps": len(a.all_gaps())}
    if result.risk is not None:
        outcome |= {"risk_tier": result.risk.tier, "decision": result.risk.decision}
    if result.document is not None:
        outcome |= {"document": result.document.status}
        if result.document.record is not None:
            outcome["document_version"] = result.document.record.version
        if result.document.release is not None:
            outcome["github_release_id"] = result.document.release.id
    if result.change is not None:
        outcome |= {"change": result.change.status}
        if result.change.number is not None:
            outcome["change_number"] = result.change.number
    if result.approval is not None:
        outcome |= {"approval": result.approval.status, "escalated": result.approval.escalated}
    elif result.waiting is not None:
        outcome |= {"approval": "waiting", "waiting_on": result.waiting.get("pending", [])}
    if result.deploy is not None:
        outcome |= {"deploy": result.deploy.status}
        if result.deploy.closed is not None:
            outcome["close_code"] = result.deploy.closed.close_code
    if result.memory is not None:
        outcome["lessons_recalled"] = [r.id for r in result.memory.lessons]
    if result.learned is not None:
        outcome["learned"] = result.learned.status
    return outcome
