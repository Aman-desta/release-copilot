"""The ``runs`` table: one row per run of a release, for people and dashboards (story P1).

A **run** is one attempt at a release, on its own checkpoint thread (``release:payments-api@2.4.0`` for the first,
``release:payments-api@2.4.0#2`` for a deliberate re-run). A run that crashes and is resumed is the *same* run:
same ``run_id`` (so its idempotency keys don't change, D22), same thread, ``resumes`` counted up.

**The checkpoint is the source of truth; this table is a projection.** A process that dies leaves its row at
``running``. Nothing trusts that: the next ``run_release`` reads the thread's checkpoint to decide what to do
(``durable.plan_run``). The row is for reporting (status, timings, tokens and cost, outcome) and for finding a
release's latest run.

**One run of a release at a time.** ``lock(release)`` is held for the whole run. In Postgres it is a session
advisory lock on a connection held for the run: if the process dies, the connection closes and the lock is
released with it, so a crash never leaves a release locked (no lease to expire, no heartbeat to keep).
"""

import json
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from typing import Any, Literal, LiteralString, Protocol

from psycopg import sql
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field

RunStatus = Literal["running", "waiting", "succeeded", "failed"]


class RunInProgress(RuntimeError):
    """Another process holds this release's run lock."""


class RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    release: str  # the release's correlation id, e.g. payments-api@2.4.0
    attempt: int = Field(ge=1)
    thread_id: str
    scenario: str | None = None
    status: RunStatus = "running"
    resumes: int = Field(default=0, ge=0, description="How many times the run was resumed after a crash or failure.")
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    total_tokens: int = Field(default=0, ge=0, description="Across every invocation of the run, resumes included.")
    cost_usd: float | None = None
    outcome: dict[str, Any] = Field(default_factory=dict, description="Coverage, risk, document status: ids and labels.")
    error_type: str | None = None
    trace_id: str | None = None  # the latest invocation's trace


class RunStore(Protocol):
    async def create(self, record: RunRecord) -> RunRecord: ...

    async def update(self, run_id: str, **fields: Any) -> RunRecord:
        """Set the given fields (and ``updated_at``). Unknown run → ``KeyError``."""
        ...

    async def get(self, run_id: str) -> RunRecord | None: ...

    async def latest(self, release: str) -> RunRecord | None:
        """The release's run with the highest attempt."""
        ...

    async def runs(self, release: str) -> list[RunRecord]:
        """Every run of the release, by attempt."""
        ...

    async def finished(self, since: datetime, until: datetime) -> list[RunRecord]:
        """Runs that succeeded with ``since <= finished_at < until``, oldest first (O4's online evaluation)."""
        ...

    def lock(self, release: str) -> AbstractAsyncContextManager[None]:
        """``async with store.lock(release):`` — raises ``RunInProgress`` at once if it is held elsewhere."""
        ...


class InMemoryRunStore:
    """For tests and local runs. The lock is per process."""

    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._locked: set[str] = set()

    async def create(self, record: RunRecord) -> RunRecord:
        if record.run_id in self._runs:
            raise ValueError(f"run {record.run_id} exists")
        self._runs[record.run_id] = record
        return record

    async def update(self, run_id: str, **fields: Any) -> RunRecord:
        if unknown := set(fields) - _UPDATABLE:
            raise ValueError(f"not updatable: {sorted(unknown)}")
        record = self._runs[run_id].model_copy(update={**fields, "updated_at": datetime.now(UTC)})
        self._runs[run_id] = RunRecord.model_validate(record.model_dump())  # re-validate the new values
        return self._runs[run_id]

    async def get(self, run_id: str) -> RunRecord | None:
        return self._runs.get(run_id)

    async def latest(self, release: str) -> RunRecord | None:
        runs = await self.runs(release)
        return runs[-1] if runs else None

    async def runs(self, release: str) -> list[RunRecord]:
        return sorted((r for r in self._runs.values() if r.release == release), key=lambda r: r.attempt)

    async def finished(self, since: datetime, until: datetime) -> list[RunRecord]:
        done = (r for r in self._runs.values() if r.status == "succeeded" and r.finished_at is not None and since <= r.finished_at < until)
        return sorted(done, key=lambda r: (r.finished_at, r.run_id))

    @asynccontextmanager
    async def lock(self, release: str) -> AsyncIterator[None]:
        if release in self._locked:
            raise RunInProgress(f"{release} is already running")
        self._locked.add(release)
        try:
            yield
        finally:
            self._locked.discard(release)


_COLUMNS = (
    "run_id, release, attempt, thread_id, scenario, status, resumes, started_at, updated_at, finished_at, "
    "total_tokens, cost_usd, outcome, error_type, trace_id"
)
_UPDATABLE = {"status", "resumes", "finished_at", "total_tokens", "cost_usd", "outcome", "error_type", "trace_id"}


class PostgresRunStore:
    """``runs`` in the app schema (migration 0003), on the shared pool."""

    def __init__(self, pool: AsyncConnectionPool, schema: str) -> None:
        self._pool = pool
        self._table = sql.Identifier(schema, "runs")

    async def _rows(self, query: LiteralString, params: tuple, extra: sql.Composable | None = None) -> list[DictRow]:
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql.SQL(query).format(table=self._table, columns=sql.SQL(_COLUMNS), sets=extra or sql.SQL("")), params)
            return await cur.fetchall()

    async def create(self, record: RunRecord) -> RunRecord:
        values = record.model_dump()
        values["outcome"] = json.dumps(values["outcome"])
        names = _COLUMNS.split(", ")
        query = sql.SQL("INSERT INTO {table} ({cols}) VALUES ({vals}) RETURNING {columns}").format(
            table=self._table, cols=sql.SQL(_COLUMNS), vals=sql.SQL(", ").join(sql.Placeholder() * len(names)), columns=sql.SQL(_COLUMNS)
        )
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(query, tuple(values[n] for n in names))
            return _record((await cur.fetchall())[0])

    async def update(self, run_id: str, **fields: Any) -> RunRecord:
        if unknown := set(fields) - _UPDATABLE:
            raise ValueError(f"not updatable: {sorted(unknown)}")
        RunRecord.model_validate({**(await self._get_or_raise(run_id)).model_dump(), **fields})  # validate before writing
        params = {k: json.dumps(v) if k == "outcome" else v for k, v in fields.items()}
        sets = sql.SQL(", ").join(sql.SQL("{} = {}").format(sql.Identifier(k), sql.Placeholder()) for k in params)
        rows = await self._rows("UPDATE {table} SET {sets}, updated_at = now() WHERE run_id = %s RETURNING {columns}", (*params.values(), run_id), sets)
        return _record(rows[0])

    async def _get_or_raise(self, run_id: str) -> RunRecord:
        record = await self.get(run_id)
        if record is None:
            raise KeyError(run_id)
        return record

    async def get(self, run_id: str) -> RunRecord | None:
        rows = await self._rows("SELECT {columns} FROM {table} WHERE run_id = %s", (run_id,))
        return _record(rows[0]) if rows else None

    async def latest(self, release: str) -> RunRecord | None:
        rows = await self._rows("SELECT {columns} FROM {table} WHERE release = %s ORDER BY attempt DESC LIMIT 1", (release,))
        return _record(rows[0]) if rows else None

    async def runs(self, release: str) -> list[RunRecord]:
        return [_record(r) for r in await self._rows("SELECT {columns} FROM {table} WHERE release = %s ORDER BY attempt", (release,))]

    async def finished(self, since: datetime, until: datetime) -> list[RunRecord]:
        rows = await self._rows(
            "SELECT {columns} FROM {table} WHERE status = 'succeeded' AND finished_at >= %s AND finished_at < %s ORDER BY finished_at, run_id",
            (since, until),
        )
        return [_record(r) for r in rows]

    @asynccontextmanager
    async def lock(self, release: str) -> AsyncIterator[None]:
        # A session lock on a connection kept for the whole run: it ends with the connection, crash included.
        async with self._pool.connection() as conn:
            key = f"runs:{release}"
            cur = await conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS ok", (key,))
            row = await cur.fetchone()
            if not (row["ok"] if isinstance(row, dict) else row[0]):  # type: ignore[index]
                raise RunInProgress(f"{release} is already running")
            try:
                yield
            finally:
                await conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))


def _record(row: DictRow) -> RunRecord:
    return RunRecord.model_validate({**row, "cost_usd": float(row["cost_usd"]) if row["cost_usd"] is not None else None})
