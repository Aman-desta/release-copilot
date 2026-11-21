"""Where audit events go (``integrations.audit`` writes them): ``audit_events``, append-only (story P1).

Append-only is enforced by the database, not by this code: migration 0003 puts triggers on the table that reject
``UPDATE``, ``DELETE`` and ``TRUNCATE``, for every role, the table's owner included. A bug, or someone with the
app's credentials, can add rows but can't rewrite history. (Removing the trigger needs DDL, which shows up in the
migrations and in Postgres' own logs.)
"""

import asyncio
import json

from psycopg import sql
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from release_copilot.integrations.audit import AuditEvent

_COLUMNS = (
    "call_id, phase, run_id, thread_id, actor, tool, arguments_hash, evidence_ids, approval_ref, result, writes, error_type, at"
)


class InMemoryAuditLog:
    """For tests and local runs. ``fail_next`` makes the next append raise: a database that is down."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._lock = asyncio.Lock()
        self.fail_next = False

    async def append(self, event: AuditEvent) -> None:
        async with self._lock:
            if self.fail_next:
                self.fail_next = False
                raise ConnectionError("audit store unavailable")
            self._events.append(event)

    async def events(self, run_id: str | None = None) -> list[AuditEvent]:
        return [e for e in self._events if run_id in (None, e.run_id)]


class PostgresAuditLog:
    def __init__(self, pool: AsyncConnectionPool, schema: str) -> None:
        self._pool = pool
        self._table = sql.Identifier(schema, "audit_events")

    async def append(self, event: AuditEvent) -> None:
        values = event.model_dump()
        values["evidence_ids"] = list(values["evidence_ids"])
        values["result"] = json.dumps(values["result"]) if values["result"] is not None else None
        names = _COLUMNS.split(", ")
        query = sql.SQL("INSERT INTO {table} ({cols}) VALUES ({vals})").format(
            table=self._table, cols=sql.SQL(_COLUMNS), vals=sql.SQL(", ").join(sql.Placeholder() * len(names))
        )
        async with self._pool.connection() as conn:
            await conn.execute(query, tuple(values[n] for n in names))

    async def events(self, run_id: str | None = None) -> list[AuditEvent]:
        query = sql.SQL("SELECT {columns} FROM {table} WHERE (%s::text IS NULL OR run_id = %s) ORDER BY id").format(
            columns=sql.SQL(_COLUMNS), table=self._table
        )
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(query, (run_id, run_id))
            return [_event(row) for row in await cur.fetchall()]


def _event(row: DictRow) -> AuditEvent:
    return AuditEvent.model_validate({**row, "evidence_ids": tuple(row["evidence_ids"])})
