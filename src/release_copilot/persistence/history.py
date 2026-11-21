"""Time travel: list a run's checkpoints, and replay the run from one of them (story P1).

    uv run python -m release_copilot.review --history                     # the latest run's checkpoints
    uv run python -m release_copilot.review --replay <checkpoint_id>      # re-run from there

A checkpoint is saved after every superstep, so the history reads like the graph: ``input``, then ``collect``,
``plan``, the workers, ``review``, ``finalize``, ``risk``, ``document``. Replaying from one runs every node after
it again, **forking** the thread: the old checkpoints stay, and the thread's latest becomes the replay's end.

Replay is for "what if": the evidence changed, a policy changed, a model call went wrong. It re-runs real nodes,
so it is held to the same rules as a resume: under the release's lock, as the same run (same ``run_id``, so the
same idempotency keys), with every write audited. A replay from before ``document`` calls the writer again and
re-publishes; the publish is "ensure state", so an unchanged document changes nothing on GitHub (``writes=0``).
"""

from datetime import datetime
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict

from release_copilot.agents.budget import RunBudget
from release_copilot.agents.supervisor import DEFAULT_BUDGET, run_supervisor
from release_copilot.evidence.model import ReleaseIdentity
from release_copilot.integrations.audit import AuditSink
from release_copilot.persistence.durable import (
    ReleaseRun,
    RunPlan,
    record_invocation,
    thread_state,
)
from release_copilot.persistence.runs import RunRecord, RunStore


class CheckpointInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint_id: str
    parent_id: str | None
    step: int  # -1 is the input; then one per superstep
    source: str  # input | loop | update | fork
    wrote: tuple[str, ...]  # the nodes whose writes this checkpoint saved
    next: tuple[str, ...]  # the nodes that run after it ("" when the graph ended here)
    created_at: datetime


async def checkpoints(graph: CompiledStateGraph, thread_id: str) -> list[CheckpointInfo]:
    """The thread's checkpoints, newest first (the top-level graph's; subgraphs keep their own)."""
    snaps = [snap async for snap in graph.aget_state_history({"configurable": {"thread_id": thread_id}})]
    # Checkpoint metadata no longer records the writes (LangGraph 1.x), but a checkpoint holds the writes of
    # exactly the nodes its parent said would run next.
    next_of = {_checkpoint_id(snap.config): tuple(snap.next) for snap in snaps}
    found: list[CheckpointInfo] = []
    for snap in snaps:
        metadata: dict[str, Any] = dict(snap.metadata or {})
        parent = (snap.parent_config or {}).get("configurable", {}).get("checkpoint_id")
        found.append(CheckpointInfo(
            checkpoint_id=_checkpoint_id(snap.config),
            parent_id=parent,
            step=int(metadata.get("step", -1)),
            source=str(metadata.get("source", "")),
            wrote=tuple(sorted(set(next_of.get(parent, ())))) if parent else (),
            next=tuple(snap.next),
            created_at=datetime.fromisoformat(snap.created_at) if snap.created_at else datetime.min,
        ))
    return found


async def replay(
    graph: CompiledStateGraph,
    identity: ReleaseIdentity,
    checkpoint_id: str,
    *,
    runs: RunStore,
    audit: AuditSink | None = None,
    run: RunRecord | None = None,
    budget: RunBudget = DEFAULT_BUDGET,
    callbacks: list[Any] | None = None,
) -> ReleaseRun:
    """Re-run ``run`` (default: the release's latest) from ``checkpoint_id``, which must be one of its thread's."""
    release = identity.correlation_id
    async with runs.lock(release):
        record = run or await runs.latest(release)
        if record is None or record.release != release:
            raise LookupError(f"{release} has no run to replay")
        if checkpoint_id not in {c.checkpoint_id for c in await checkpoints(graph, record.thread_id)}:
            raise LookupError(f"checkpoint {checkpoint_id} is not in thread {record.thread_id}")
        record = await runs.update(record.run_id, status="running", error_type=None)
        try:
            result = await run_supervisor(
                graph, identity, run_id=record.run_id, thread_id=record.thread_id, scenario=record.scenario,
                budget=budget, callbacks=callbacks, resume=True, audit=audit, checkpoint_id=checkpoint_id,
            )
        except BaseException as exc:
            await runs.update(record.run_id, status="failed", error_type=type(exc).__name__)
            raise
        record = await record_invocation(runs, record, result, await thread_state(graph, record.thread_id))
        plan = RunPlan(action="resume", release=release, run_id=record.run_id, attempt=record.attempt,
                       thread_id=record.thread_id, reason=f"replayed from checkpoint {checkpoint_id}")
        return ReleaseRun(plan=plan, record=record, result=result)


def _checkpoint_id(config: RunnableConfig) -> str:
    return config.get("configurable", {})["checkpoint_id"]
