"""One connection pool for everything the app keeps in Postgres (story P1).

    async with open_persistence(settings) as p:
        graph = build_supervisor(box, checkpointer=p.checkpointer, documents=p.documents, ...)
        await run_release(graph, identity, runs=p.runs, audit=p.audit)

The pool's connections are what LangGraph's ``AsyncPostgresSaver`` requires: ``autocommit`` (it manages its own
transactions), ``prepare_threshold=0`` (no server-side prepared statements, which break behind PgBouncer in
transaction mode) and ``dict_row``. The app's stores use the same pool. Every connection's ``search_path`` is the
role's default, the app schema (F2), so the checkpointer's unqualified table names land there too.

Tables: Alembic creates the app's (``make migrate``); ``setup_checkpointer`` creates LangGraph's with the
library's own ``.setup()`` (``python -m release_copilot.persistence.setup``, also run by ``make migrate``).
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from release_copilot.agents.supervisor import checkpoint_serializer
from release_copilot.config import DatabaseSettings
from release_copilot.documents.store import PostgresDocumentStore
from release_copilot.persistence.audit import PostgresAuditLog
from release_copilot.persistence.runs import PostgresRunStore

CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


@dataclass(frozen=True)
class Persistence:
    pool: AsyncConnectionPool
    checkpointer: AsyncPostgresSaver
    runs: PostgresRunStore
    audit: PostgresAuditLog
    documents: PostgresDocumentStore


def make_pool(settings: DatabaseSettings, *, min_size: int = 1, max_size: int = 10) -> AsyncConnectionPool:
    # A run holds one connection for its lock (runs.lock) and borrows others briefly: max_size bounds concurrent runs.
    return AsyncConnectionPool(
        settings.database_conninfo(), min_size=min_size, max_size=max_size, kwargs=dict(CONNECTION_KWARGS), open=False,
        name="release-copilot",
    )


@asynccontextmanager
async def open_persistence(settings: DatabaseSettings) -> AsyncIterator[Persistence]:
    pool = make_pool(settings)
    await pool.open(wait=True, timeout=10)
    try:
        yield Persistence(
            pool=pool,
            checkpointer=AsyncPostgresSaver(pool, serde=checkpoint_serializer()),  # type: ignore[arg-type]
            runs=PostgresRunStore(pool, settings.db_schema),
            audit=PostgresAuditLog(pool, settings.db_schema),
            documents=PostgresDocumentStore(settings.database_conninfo(), settings.db_schema, pool=pool),
        )
    finally:
        await pool.close()


async def setup_checkpointer(settings: DatabaseSettings) -> None:
    """Create or upgrade LangGraph's checkpoint tables. Idempotent: the library tracks its own migrations."""
    async with open_persistence(settings) as p:
        await p.checkpointer.setup()
