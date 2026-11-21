"""P1: durable execution and the audit trail.

- ``plan_run`` (YOUR PART): what a release does next, from its latest run and that run's checkpoint thread.
- The audit trail: write-ahead rows for every write, arguments hashed, unaudited writes refused during a run.
- Acceptance: a crash in the middle of a run, then a resume, finishes without repeating completed side effects
  (or completed model calls); every write has an audit row. Time travel lists and replays checkpoints.
- Postgres (skipped without RELEASE_COPILOT_TEST_DATABASE_URL): the tables, the append-only trigger, the lock,
  and the crash-and-resume acceptance on the real checkpointer.
"""

import inspect
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from langgraph.checkpoint.memory import InMemorySaver

from release_copilot.agents.supervisor import build_supervisor, checkpoint_serializer
from release_copilot.documents import graph as document_graph
from release_copilot.documents.store import InMemoryDocumentStore
from release_copilot.integrations.audit import (
    AuditContext,
    AuditEvent,
    UnauditedWrite,
    arguments_hash,
    audit_scope,
    audited,
)
from release_copilot.integrations.azure import AzureAppServiceClient
from release_copilot.integrations.github import GitHubClient
from release_copilot.integrations.jira import JiraClient
from release_copilot.integrations.notify import SlackNotifier, TeamsNotifier
from release_copilot.integrations.servicenow import ServiceNowClient
from release_copilot.llm.fake import FakeChatModel
from release_copilot.persistence.audit import InMemoryAuditLog
from release_copilot.persistence.durable import (
    MAX_RESUMES,
    RunPlan,
    ThreadState,
    attempt_thread_id,
    plan_run,
    run_release,
)
from release_copilot.persistence.history import checkpoints, replay
from release_copilot.persistence.runs import InMemoryRunStore, RunInProgress, RunRecord
from release_copilot.risk.policy import load_policy
from tests.integrations_support import Mocks
from tests.test_documents import as_answer, oracle_draft
from tests.test_evidence import IDENTITY, collect, toolbox
from tests.test_supervisor import Scripted, scripts_for

RELEASE = IDENTITY.correlation_id  # payments-api@2.4.0
NEW = "run-new"

# ======================================================================================================
# plan_run (YOUR PART)
# ======================================================================================================


def run(*, attempt: int = 1, resumes: int = 0, status: str = "running", run_id: str = "run-old") -> RunRecord:
    return RunRecord(
        run_id=run_id, release=RELEASE, attempt=attempt, thread_id=attempt_thread_id(RELEASE, attempt),
        status=status, resumes=resumes,  # type: ignore[arg-type]
    )


FINISHED = ThreadState(checkpointed=True, next=())
UNFINISHED = ThreadState(checkpointed=True, next=("document",))
WAITING = ThreadState(checkpointed=True, next=("approval",), interrupted=True)
NOTHING_SAVED = ThreadState()


def plan(latest: RunRecord | None, thread: ThreadState, *, rerun: bool = False, max_resumes: int = MAX_RESUMES) -> RunPlan:
    return plan_run(RELEASE, latest, thread, rerun=rerun, new_run_id=NEW, max_resumes=max_resumes)


def same_run(p: RunPlan, latest: RunRecord) -> bool:
    return (p.run_id, p.attempt, p.thread_id) == (latest.run_id, latest.attempt, latest.thread_id)


def test_attempt_thread_ids():
    assert attempt_thread_id(RELEASE, 1) == "release:payments-api@2.4.0"
    assert attempt_thread_id(RELEASE, 3) == "release:payments-api@2.4.0#3"


@pytest.mark.parametrize("rerun", [False, True])
def test_a_release_never_run_starts_attempt_one(rerun):
    p = plan(None, ThreadState(), rerun=rerun)
    assert (p.action, p.release, p.run_id, p.attempt, p.thread_id) == ("start", RELEASE, NEW, 1, "release:payments-api@2.4.0")
    assert p.reason


def test_a_finished_run_is_done_and_nothing_runs():
    latest = run(status="succeeded")
    p = plan(latest, FINISHED)
    assert p.action == "done" and same_run(p, latest) and p.reason


def test_the_thread_decides_not_the_row():
    # The process died after the graph ended and before the row said "succeeded": the run is finished.
    latest = run(status="running")
    assert plan(latest, FINISHED).action == "done"


def test_a_rerun_of_a_finished_run_starts_the_next_attempt_on_its_own_thread():
    latest = run(attempt=2, status="succeeded")
    p = plan(latest, FINISHED, rerun=True)
    assert (p.action, p.run_id, p.attempt, p.thread_id) == ("start", NEW, 3, "release:payments-api@2.4.0#3")


@pytest.mark.parametrize("rerun", [False, True])
def test_an_unfinished_run_is_resumed_as_the_same_run(rerun):
    latest = run(attempt=2, resumes=1, status="failed")
    p = plan(latest, UNFINISHED, rerun=rerun)  # a re-run never abandons a run in progress
    assert p.action == "resume" and same_run(p, latest) and p.reason


def test_a_run_waiting_for_a_human_waits_even_past_the_resume_limit():
    latest = run(status="waiting", resumes=MAX_RESUMES + 5)
    p = plan(latest, WAITING, rerun=True)
    assert p.action == "wait" and same_run(p, latest)


def test_the_resume_limit():
    assert plan(run(resumes=MAX_RESUMES - 1), UNFINISHED).action == "resume"
    refused = plan(run(resumes=MAX_RESUMES), UNFINISHED)
    assert refused.action == "refuse" and same_run(refused, run()) and refused.reason
    assert plan(run(resumes=1), UNFINISHED, max_resumes=1).action == "refuse"


def test_a_run_that_saved_nothing_starts_again_as_the_same_run():
    latest = run(attempt=2)
    p = plan(latest, NOTHING_SAVED, rerun=True)
    assert p.action == "start" and same_run(p, latest)  # same run_id: the same idempotency keys
    assert plan(run(resumes=MAX_RESUMES), NOTHING_SAVED).action == "refuse"


threads = st.builds(
    ThreadState, checkpointed=st.booleans(), next=st.lists(st.sampled_from(["collect", "document"]), max_size=2).map(tuple),
    interrupted=st.booleans(),
).filter(lambda t: t.checkpointed or (not t.next and not t.interrupted))  # no checkpoint: nothing next, no interrupt
latests = st.one_of(st.none(), st.builds(run, attempt=st.integers(1, 5), resumes=st.integers(0, 6),
                                         status=st.sampled_from(["running", "waiting", "succeeded", "failed"])))


@given(latests, threads, st.booleans())
def test_plan_properties(latest, thread, rerun):
    if latest is None:
        thread = ThreadState()
    p = plan(latest, thread, rerun=rerun)
    assert p.reason and p.release == RELEASE
    # A new run id only for a new run: a continued run keeps its idempotency keys.
    fresh = latest is None or (thread.finished and rerun)
    assert (p.run_id == NEW) == fresh
    if fresh:
        assert p.action == "start"
        if latest is not None:  # the next attempt, on a thread of its own
            assert p.attempt == latest.attempt + 1 and p.thread_id != latest.thread_id
    else:  # every other plan is about the latest run itself
        assert latest is not None and p.attempt == latest.attempt and p.thread_id == latest.thread_id
    # Only an unfinished, checkpointed, uninterrupted thread is resumed.
    if p.action == "resume":
        assert thread.checkpointed and thread.next and not thread.interrupted
    if p.action == "done":
        assert thread.finished and not rerun


# ======================================================================================================
# The audit trail
# ======================================================================================================


def context(sink, *, actor: str = "release-copilot:test") -> AuditContext:
    return AuditContext(sink=sink, run_id="run-audit", thread_id="t-audit", actor=actor)


def posts(mocks: Mocks, suffix: str) -> list[dict[str, Any]]:
    return [r for r in mocks.calls() if r["method"] != "GET" and r["path"].endswith(suffix)]


async def test_a_write_leaves_a_started_and_a_succeeded_row(mock_env):
    mocks, log = Mocks(), InMemoryAuditLog()
    async with toolbox(mocks) as box:
        with audit_scope(context(log)):
            release = await box.github.create_release("v9.9.9", name="n", body="SECRET notes from PAY-1", target="main")
    started, succeeded = await log.events()
    assert (started.phase, succeeded.phase) == ("started", "succeeded") and started.call_id == succeeded.call_id
    assert started.tool == "github.create_release" and started.actor == "release-copilot:test" and started.run_id == "run-audit"
    assert succeeded.result == {"release_id": release.id, "tag": "v9.9.9", "draft": True} and succeeded.writes == 1
    assert started.arguments_hash == arguments_hash({"tag": "v9.9.9", "name": "n", "body": "SECRET notes from PAY-1", "target": "main", "draft": True})
    assert "SECRET" not in "".join(e.model_dump_json() for e in await log.events())  # hashed, not stored


async def test_ensure_state_shows_as_zero_writes(mock_env):
    mocks, log = Mocks(), InMemoryAuditLog()
    async with toolbox(mocks) as box:
        with audit_scope(context(log)):
            await box.github.create_release("v9.9.9", name="n", body="b", target="main")
            await box.github.create_release("v9.9.9", name="n", body="b", target="main")  # already exists: returned
    succeeded = [e for e in await log.events() if e.phase == "succeeded"]
    # The second POST was sent and refused ("already_exists"), so it changed nothing: writes counts accepted writes.
    assert [e.writes for e in succeeded] == [1, 0] and len({e.call_id for e in succeeded}) == 2
    assert succeeded[0].result == succeeded[1].result


async def test_the_write_is_not_sent_when_the_started_row_cant_be_stored(mock_env):
    mocks, log = Mocks(), InMemoryAuditLog()
    log.fail_next = True
    async with toolbox(mocks) as box:
        with audit_scope(context(log)), pytest.raises(ConnectionError):
            await box.github.create_release("v9.9.9", name="n", body="b", target="main")
    assert posts(mocks, "/releases") == [] and await log.events() == []


async def test_a_failed_write_leaves_a_failed_row(mock_env):
    mocks, log = Mocks(), InMemoryAuditLog()
    mocks.fault("/repos/", status=403)
    async with toolbox(mocks) as box:
        with audit_scope(context(log)), pytest.raises(Exception) as caught:
            await box.github.update_release(1, body="x")
    started, failed = await log.events()
    assert (started.phase, failed.phase, failed.error_type) == ("started", "failed", type(caught.value).__name__)
    assert failed.writes == 0 and failed.result is None


async def test_arguments_hash_ignores_key_order_and_sees_values():
    assert arguments_hash({"a": 1, "b": [1, 2]}) == arguments_hash({"b": [1, 2], "a": 1})
    assert arguments_hash({"a": 1}) != arguments_hash({"a": 2})
    assert len(arguments_hash({})) == 64


async def test_a_nested_audited_call_is_recorded_once():
    log = InMemoryAuditLog()

    class Client:
        @audited("x.inner")
        async def inner(self) -> None: ...

        @audited("x.outer", result=lambda _: {"ok": True})
        async def outer(self) -> None:
            await self.inner()

    with audit_scope(context(log)):
        await Client().outer()
    assert [(e.tool, e.phase) for e in await log.events()] == [("x.outer", "started"), ("x.outer", "succeeded")]


async def test_an_unaudited_write_during_a_run_is_refused(mock_env):
    mocks = Mocks()
    async with toolbox(mocks) as box:
        with audit_scope(context(InMemoryAuditLog())), pytest.raises(UnauditedWrite):
            await box.github._http.request("POST", "/repos/{owner}/{repo}/releases", path_params=box.github._repo, json={})
        # Outside a run (no sink) the client works on its own, unaudited.
        await box.github._http.request("POST", "/repos/{owner}/{repo}/releases", path_params=box.github._repo,
                                       json={"tag_name": "v0.0.1", "name": "x", "body": "", "draft": True})
    assert len(posts(mocks, "/releases")) == 1


WRITE_MARKERS = ('"POST"', "post_json", '"PATCH"', '"PUT"', '"DELETE"')


@pytest.mark.parametrize("cls", [GitHubClient, ServiceNowClient, AzureAppServiceClient, JiraClient, TeamsNotifier, SlackNotifier])
def test_every_client_write_method_is_audited(cls):
    writers = {
        name for name, fn in inspect.getmembers(cls, inspect.iscoroutinefunction)
        if not name.startswith("_") and any(m in inspect.getsource(inspect.unwrap(fn)) for m in WRITE_MARKERS)
    }
    assert writers, f"{cls.__name__} has no write methods?"
    assert {n for n in writers if not hasattr(getattr(cls, n), "__audited__")} == set()


# ======================================================================================================
# Durable runs (in memory): the P1 acceptance
# ======================================================================================================


class Crash(Exception):
    """The process 'dies': raised from inside a node, after its side effect and before its checkpoint."""


class Harness:
    """One release's persistent world: checkpoints, runs, audit, documents, and the mock services."""

    def __init__(self) -> None:
        self.mocks = Mocks()
        self.saver = InMemorySaver(serde=checkpoint_serializer())
        self.runs = InMemoryRunStore()
        self.audit = InMemoryAuditLog()
        self.documents = InMemoryDocumentStore()

    async def scripted(self) -> Scripted:
        scripted = Scripted(scripts_for(await collect(Mocks())))
        scripted.by_name["writer"] = FakeChatModel(responses=[as_answer(await oracle_draft("clean"))])
        scripted.by_name["risk"] = FakeChatModel(responses=["(no rationale: the code one is used)"])
        return scripted

    @asynccontextmanager
    async def graph(self, scripted: Scripted):
        async with toolbox(self.mocks) as box:
            yield build_supervisor(box, scripted.models, checkpointer=self.saver, documents=self.documents, change_policy=load_policy())

    async def run(self, scripted: Scripted, **kwargs: Any):
        async with self.graph(scripted) as graph:
            return await run_release(graph, IDENTITY, runs=self.runs, audit=self.audit, **kwargs)


def model_calls(scripted: Scripted) -> dict[str, int]:
    return {name: len(model.calls) for name, model in scripted.by_name.items()}


@pytest.fixture
def crash_after_publish(monkeypatch):
    """The GitHub draft is created, then the process dies before the document node's checkpoint is saved."""
    real = document_graph.ensure_draft_release
    left = {"n": 1}

    async def crashing(*args, **kwargs):
        release = await real(*args, **kwargs)
        if left["n"] > 0:
            left["n"] -= 1
            raise Crash("killed after the publish")
        return release

    monkeypatch.setattr(document_graph, "ensure_draft_release", crashing)
    return left


async def test_a_first_run_starts_and_is_recorded(mock_env):
    h = Harness()
    first = await h.run(await h.scripted(), run_id="run-1")
    assert first.plan.action == "start" and first.result is not None and first.record is not None
    record = first.record
    assert (record.run_id, record.attempt, record.thread_id, record.status) == ("run-1", 1, "release:payments-api@2.4.0", "succeeded")
    assert record.total_tokens > 0 and record.finished_at is not None and record.resumes == 0
    assert record.outcome["document"] == "published" and record.outcome["decision"] == "proceed"
    assert record.outcome["document_version"] == 1 and "github_release_id" in record.outcome


async def test_running_a_finished_release_again_runs_nothing(mock_env):
    h = Harness()
    scripted = await h.scripted()
    await h.run(scripted, run_id="run-1")
    calls, requests = model_calls(scripted), len(h.mocks.calls())
    again = await h.run(scripted)
    assert again.plan.action == "done" and again.result is None and again.record is not None and again.record.run_id == "run-1"
    assert model_calls(scripted) == calls and len(h.mocks.calls()) == requests


async def test_a_rerun_is_a_new_attempt_on_its_own_thread(mock_env):
    h = Harness()
    await h.run(await h.scripted(), run_id="run-1")
    first_thread = [c async for c in h.saver.alist({"configurable": {"thread_id": "release:payments-api@2.4.0"}})]
    second = await h.run(await h.scripted(), rerun=True, run_id="run-2")
    assert second.record is not None and (second.record.attempt, second.record.thread_id) == (2, "release:payments-api@2.4.0#2")
    assert [c async for c in h.saver.alist({"configurable": {"thread_id": "release:payments-api@2.4.0"}})] == first_thread
    assert [r.run_id for r in await h.runs.runs(RELEASE)] == ["run-1", "run-2"]
    assert len(posts(h.mocks, "/releases")) == 1  # the second attempt found the draft: ensure state


async def test_a_crash_then_a_resume_repeats_no_side_effect_and_no_model_call(mock_env, crash_after_publish):
    """The P1 acceptance."""
    h = Harness()
    scripted = await h.scripted()
    with pytest.raises(Crash):
        await h.run(scripted, run_id="run-1")
    crashed = await h.runs.get("run-1")
    assert crashed is not None and (crashed.status, crashed.error_type) == ("failed", "Crash")
    calls = model_calls(scripted)
    assert calls["writer"] == 1 and len(posts(h.mocks, "/releases")) == 1  # the draft exists: the side effect happened

    resumed = await h.run(scripted)
    assert resumed.plan.action == "resume" and resumed.record is not None
    assert (resumed.record.run_id, resumed.record.resumes, resumed.record.status) == ("run-1", 1, "succeeded")
    assert resumed.result is not None and resumed.result.document is not None and resumed.result.document.status == "published"
    # Nothing that finished before the crash ran again: no model call, no second draft, no second document version.
    assert model_calls(scripted) == calls
    assert len(posts(h.mocks, "/releases")) == 1
    assert [d.version for d in await h.documents.versions(RELEASE)] == [1]
    # Every write has its audit rows; the re-run publish found the draft in place and sent nothing.
    events = await h.audit.events("run-1")
    assert [(e.tool, e.phase, e.writes) for e in events] == [
        ("github.create_release", "started", None), ("github.create_release", "succeeded", 1),
    ]
    assert all(e.actor == "release-copilot:publish" and e.thread_id == "release:payments-api@2.4.0" for e in events)
    markdown = resumed.result.document.record.markdown  # type: ignore[union-attr]
    assert events[0].evidence_ids and all(f"[{i}]" in markdown for i in events[0].evidence_ids)  # what the draft cites


async def test_a_run_that_keeps_crashing_is_refused(mock_env, crash_after_publish):
    crash_after_publish["n"] = 10
    h = Harness()
    scripted = await h.scripted()
    with pytest.raises(Crash):
        await h.run(scripted, run_id="run-1", max_resumes=1)
    with pytest.raises(Crash):
        await h.run(scripted, max_resumes=1)  # resume 1
    refused = await h.run(scripted, max_resumes=1)
    assert refused.plan.action == "refuse" and refused.result is None
    assert refused.record is not None and (refused.record.resumes, refused.record.status) == (1, "failed")


async def test_one_run_of_a_release_at_a_time(mock_env):
    h = Harness()
    async with h.runs.lock(RELEASE):
        with pytest.raises(RunInProgress):
            await h.run(await h.scripted())
    assert await h.runs.latest(RELEASE) is None


async def test_run_release_needs_a_checkpointer(mock_env):
    h = Harness()
    async with toolbox(h.mocks) as box:
        with pytest.raises(ValueError, match="checkpointer"):
            await run_release(build_supervisor(box, (await h.scripted()).models), IDENTITY, runs=h.runs)


# ------------------------------------------------------------------------------------------ time travel


async def test_checkpoints_read_like_the_graph(mock_env):
    h = Harness()
    first = await h.run(await h.scripted(), run_id="run-1")
    assert first.record is not None
    async with h.graph(await h.scripted()) as graph:
        history = await checkpoints(graph, first.record.thread_id)
    assert history[-1].step == -1 and history[-1].source == "input" and history[-1].parent_id is None
    assert history[0].next == () and history[0].wrote == ("document",)
    order = [c.wrote for c in reversed(history) if c.wrote]
    assert order[:3] == [("__start__",), ("collect",), ("plan",)] and order[-3:] == [("finalize",), ("risk",), ("document",)]
    steps = [c.step for c in history]
    assert steps == sorted(steps, reverse=True)


async def test_a_replay_forks_the_thread_and_repeats_no_side_effect(mock_env):
    h = Harness()
    scripted = await h.scripted()
    first = await h.run(scripted, run_id="run-1")
    assert first.record is not None
    async with h.graph(scripted) as graph:
        before = await checkpoints(graph, first.record.thread_id)
        after_finalize = next(c for c in before if c.wrote == ("finalize",))
        replayed = await replay(graph, IDENTITY, after_finalize.checkpoint_id, runs=h.runs, audit=h.audit)
        history = await checkpoints(graph, first.record.thread_id)
    assert replayed.record is not None and replayed.record.run_id == "run-1" and replayed.record.status == "succeeded"
    assert scripted["writer"].calls and len(scripted["writer"].calls) == 2  # the document step ran again
    assert len(history) > len(before) and {c.checkpoint_id for c in before} <= {c.checkpoint_id for c in history}
    assert len(posts(h.mocks, "/releases")) == 1 and [d.version for d in await h.documents.versions(RELEASE)] == [1]
    assert [e.writes for e in await h.audit.events("run-1") if e.phase == "succeeded"] == [1]


async def test_a_replay_from_another_thread_is_refused(mock_env):
    h = Harness()
    await h.run(await h.scripted(), run_id="run-1")
    async with h.graph(await h.scripted()) as graph:
        with pytest.raises(LookupError):
            await replay(graph, IDENTITY, "not-a-checkpoint", runs=h.runs, audit=h.audit)


# ======================================================================================================
# Postgres
# ======================================================================================================

DB_URL = os.environ.get("RELEASE_COPILOT_TEST_DATABASE_URL")
DB_SCHEMA = os.environ.get("RELEASE_COPILOT_DB_SCHEMA", "copilot")
postgres = pytest.mark.skipif(not DB_URL, reason="RELEASE_COPILOT_TEST_DATABASE_URL not set")


@pytest.fixture
async def pg():
    import psycopg
    from alembic import command
    from alembic.config import Config
    from psycopg import sql

    from release_copilot.config import load_settings
    from release_copilot.persistence.postgres import open_persistence

    assert DB_URL
    cfg = Config(str(Path(__file__).parents[1] / "alembic.ini"))
    cfg.attributes.update(database_url=DB_URL, db_schema=DB_SCHEMA)
    command.upgrade(cfg, "head")
    settings = load_settings(database_url=DB_URL, db_schema=DB_SCHEMA)
    async with open_persistence(settings) as p:
        await p.checkpointer.setup()
        # Tests share one database across sessions: start each from a release nobody ran yet.
        async with await psycopg.AsyncConnection.connect(settings.database_conninfo(), autocommit=True) as conn:
            for table in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
                query = sql.SQL("DELETE FROM {} WHERE thread_id LIKE %s").format(sql.Identifier(table))
                await conn.execute(query, (f"release:{RELEASE}%",))
            await conn.execute("DELETE FROM runs WHERE release = %s", (RELEASE,))
        yield p


@postgres
async def test_postgres_the_audit_trail_is_append_only(pg):
    import psycopg

    event = AuditEvent(call_id=uuid.uuid4().hex, phase="started", run_id=f"run-{uuid.uuid4().hex[:8]}", thread_id="t",
                       actor="a", tool="github.create_release", arguments_hash="0" * 64, evidence_ids=("gh:pr:1",))
    await pg.audit.append(event)
    assert await pg.audit.events(event.run_id) == [event]
    for statement in ("UPDATE audit_events SET actor = 'x' WHERE run_id = %s", "DELETE FROM audit_events WHERE run_id = %s"):
        async with pg.pool.connection() as conn:
            with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
                await conn.execute(statement, (event.run_id,))
    async with pg.pool.connection() as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="append-only"):
            await conn.execute("TRUNCATE audit_events")
    with pytest.raises(psycopg.errors.UniqueViolation):
        await pg.audit.append(event)  # one row per (call, phase)


@postgres
async def test_postgres_run_store_and_lock(pg):
    record = await pg.runs.create(run(run_id=f"run-{uuid.uuid4().hex[:8]}"))
    updated = await pg.runs.update(record.run_id, status="succeeded", total_tokens=10, cost_usd=0.25, outcome={"document": "published"})
    assert (updated.status, updated.total_tokens, updated.cost_usd, updated.outcome) == ("succeeded", 10, 0.25, {"document": "published"})
    assert await pg.runs.latest(RELEASE) == updated and updated.updated_at >= record.updated_at
    with pytest.raises(ValueError):
        await pg.runs.update(record.run_id, release="other")
    async with pg.runs.lock(RELEASE):
        with pytest.raises(RunInProgress):
            async with pg.runs.lock(RELEASE):  # another connection from the pool: a second process
                pass
    async with pg.runs.lock(RELEASE):  # released
        pass


@postgres
async def test_postgres_a_crash_then_a_resume(mock_env, pg, crash_after_publish):
    """The P1 acceptance on the real checkpointer and tables."""
    h = Harness()
    h.saver, h.runs, h.audit, h.documents = pg.checkpointer, pg.runs, pg.audit, pg.documents  # type: ignore[assignment]
    scripted = await h.scripted()
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    with pytest.raises(Crash):
        await h.run(scripted, run_id=run_id)
    calls = model_calls(scripted)
    resumed = await h.run(scripted)
    assert resumed.plan.action == "resume" and resumed.record is not None and resumed.record.resumes == 1
    assert model_calls(scripted) == calls and len(posts(h.mocks, "/releases")) == 1
    assert [(e.tool, e.phase) for e in await pg.audit.events(run_id)] == [("github.create_release", "started"), ("github.create_release", "succeeded")]
    assert (await h.run(scripted)).plan.action == "done"
