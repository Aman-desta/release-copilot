"""One connection pool for everything the app keeps in Postgres (story P1).

    async with open_persistence(settings) as p:
        graph = build_supervisor(box, checkpointer=p.checkpointer, documents=p.documents, ...)
        await run_release(graph, identity, runs=p.runs, audit=p.audit)

The pool's connections are what LangGraph's ``AsyncPostgresSaver`` requires: ``autocommit`` (it manages its own
transactions), ``prepare_threshold=0`` (no server-side prepared statements, which break behind PgBouncer in
transaction mode) and ``dict_row``. The app's stores use the same pool. Every connection's ``search_path`` is the
role's default, the app schema (F2), so the checkpointer's unqualified table names land there too.

Tables: Alembic creates the app's (``make migrate``); ``setup_checkpointer`` creates LangGraph's with the
library's own ``.setup()`` (``python -m release_copilot.persistence.setup``, also run by ``make migrate``): the
checkpoints, and the long-term memory store (P2: ``store`` and ``store_vectors``, a pgvector column of
``vector_dimensions``). The store needs the embeddings model to search: ``open_persistence(settings, embeddings=...)``.
The knowledge base (P3, ``knowledge_chunks``) is an Alembic table; ``python -m release_copilot.knowledge ingest``
fills it, with the same embeddings.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from release_copilot.agents.supervisor import checkpoint_serializer
from release_copilot.config import DatabaseSettings
from release_copilot.documents.store import PostgresDocumentStore
from release_copilot.knowledge.store import PostgresKnowledgeBase
from release_copilot.memory.store import memory_index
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
    store: AsyncPostgresStore  # long-term memory (P2); it can search only when opened with embeddings
    knowledge: PostgresKnowledgeBase  # policy and template RAG (P3): knowledge_chunks; searches need embeddings too


class _SetupOnly(Embeddings):
    """Creating the store's tables needs the vector size, not a model: embedding anything with this is a bug."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("the store was opened for setup only: open_persistence(settings, embeddings=...) to search")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("the store was opened for setup only: open_persistence(settings, embeddings=...) to search")


def make_pool(settings: DatabaseSettings, *, min_size: int = 1, max_size: int = 10) -> AsyncConnectionPool:
    # A run holds one connection for its lock (runs.lock) and borrows others briefly: max_size bounds concurrent runs.
    return AsyncConnectionPool(
        settings.database_conninfo(), min_size=min_size, max_size=max_size, kwargs=dict(CONNECTION_KWARGS), open=False,
        name="release-copilot",
    )


@asynccontextmanager
async def open_persistence(settings: DatabaseSettings, *, embeddings: Embeddings | None = None) -> AsyncIterator[Persistence]:
    pool = make_pool(settings)
    await pool.open(wait=True, timeout=10)
    try:
        yield Persistence(
            pool=pool,
            checkpointer=AsyncPostgresSaver(pool, serde=checkpoint_serializer()),  # type: ignore[arg-type]
            runs=PostgresRunStore(pool, settings.db_schema),
            audit=PostgresAuditLog(pool, settings.db_schema),
            documents=PostgresDocumentStore(settings.database_conninfo(), settings.db_schema, pool=pool),
            store=AsyncPostgresStore(pool, index=memory_index(embeddings or _SetupOnly(), settings.vector_dimensions)),  # type: ignore[arg-type]
            knowledge=PostgresKnowledgeBase(pool, settings.db_schema, embeddings or _SetupOnly()),
        )
    finally:
        await pool.close()


async def setup_checkpointer(settings: DatabaseSettings) -> None:
    """Create or upgrade LangGraph's tables: the checkpoints and the memory store. Idempotent: the library tracks
    its own migrations."""
    async with open_persistence(settings) as p:
        await p.checkpointer.setup()
        await p.store.setup()
