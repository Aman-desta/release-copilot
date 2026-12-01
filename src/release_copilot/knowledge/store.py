"""Where the chunks live and the two searches over them: full text and vector.

``KnowledgeBase`` is what ingestion and search need. ``PostgresKnowledgeBase`` is the real one: the
``knowledge_chunks`` table (migration 0004) with a generated ``tsvector`` (the heading weighted above the text, GIN
index) and a pgvector ``embedding``. ``InMemoryKnowledgeBase`` is the test double: BM25 over the same kind of
tokens, cosine over the same embeddings, so a retrieval test means the same thing on both.

**Full text is OR, not AND.** ``plainto_tsquery`` ANDs every word, so a question ("who approves a high risk
change?") matches only a section containing all of them: usually none. The query is turned into ``a or b or c``
for ``websearch_to_tsquery``, and ``ts_rank_cd`` ranks sections by how many of the words they have, and how close.

**No vector index, on purpose.** A knowledge base is a few hundred chunks: an exact scan is a millisecond, has
perfect recall, and lets the column be ``vector`` without a fixed size. Add an HNSW index (which needs a fixed
size) when the corpus grows to tens of thousands of chunks.
"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Protocol

from langchain_core.embeddings import Embeddings
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from release_copilot.knowledge.model import Chunk, Kind, SourceDocument

# Postgres' English stop words, the ones that matter for these queries.
_STOP = frozenset(["a", "about", "after", "all", "an", "and", "any", "are", "as", "at", "be", "been", "before", "by", "can", "do", "does", "for", "from", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "must", "no", "not", "of", "on", "or", "our", "so", "that", "the", "their", "then", "there", "these", "this", "to", "was", "we", "what", "when", "where", "which", "who", "why", "will", "with", "without", "you", "your"])
_SUFFIXES = (("ations", "at"), ("ation", "at"), ("ings", ""), ("ing", ""), ("ies", "y"), ("ied", "y"), ("es", ""), ("ed", ""), ("s", ""), ("e", ""))


def stem(word: str) -> str:
    """A crude English stemmer: enough that "migration", "migrations" and "migrated" meet (``migrat``), and
    "approve", "approves" and "approved" (``approv``), as they do in Postgres' Snowball stemmer."""
    for suffix, replacement in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + replacement
    return word


def terms(text: str) -> list[str]:
    """The searchable words of a text: lowercased, stop words dropped, stemmed."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def or_query(text: str) -> str:
    """``websearch_to_tsquery`` input that matches any of the words (Postgres does the stemming)."""
    words = [w for w in dict.fromkeys(re.findall(r"[a-z0-9]+", text.lower())) if w not in _STOP and w != "or"]
    return " or ".join(words)


class KnowledgeBase(Protocol):
    async def doc_hashes(self) -> dict[str, str]:
        """Every stored document's id and the hash of the file it was ingested from."""
        ...

    async def replace_document(self, doc: SourceDocument, doc_hash: str, chunks: Sequence[Chunk]) -> None:
        """Embed ``chunks`` and make them the document's only chunks, atomically."""
        ...

    async def delete_document(self, doc_id: str) -> None: ...

    async def search_text(self, query: str, *, limit: int, kinds: Iterable[Kind] | None = None) -> list[Chunk]:
        """Full-text matches, best first. A chunk sharing no word with the query is not returned."""
        ...

    async def search_vector(self, query: str, *, limit: int, kinds: Iterable[Kind] | None = None) -> list[Chunk]:
        """The nearest chunks by cosine distance, best first."""
        ...


# ------------------------------------------------------------------------------------------- in memory


class InMemoryKnowledgeBase:
    """For tests and offline runs. BM25 (k1 1.2, b 0.75) with the heading counted twice, like the ``A`` weight."""

    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self.chunks: dict[str, Chunk] = {}
        self.vectors: dict[str, list[float]] = {}
        self.hashes: dict[str, str] = {}
        self.embedded = 0  # texts embedded at ingestion: an unchanged document must cost nothing

    async def doc_hashes(self) -> dict[str, str]:
        return dict(self.hashes)

    async def replace_document(self, doc: SourceDocument, doc_hash: str, chunks: Sequence[Chunk]) -> None:
        vectors = await self.embeddings.aembed_documents([c.search_text for c in chunks]) if chunks else []
        self.embedded += len(chunks)
        await self.delete_document(doc.id)
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.chunks[chunk.id], self.vectors[chunk.id] = chunk, vector
        self.hashes[doc.id] = doc_hash

    async def delete_document(self, doc_id: str) -> None:
        for key in [k for k, c in self.chunks.items() if c.doc == doc_id]:
            del self.chunks[key], self.vectors[key]
        self.hashes.pop(doc_id, None)

    def _candidates(self, kinds: Iterable[Kind] | None) -> list[Chunk]:
        allowed = set(kinds) if kinds is not None else None
        return [c for c in self.chunks.values() if allowed is None or c.kind in allowed]

    async def search_text(self, query: str, *, limit: int, kinds: Iterable[Kind] | None = None) -> list[Chunk]:
        chunks = self._candidates(kinds)
        if not chunks:
            return []
        docs = {c.id: Counter(terms(c.heading) * 2 + terms(c.content)) for c in chunks}
        average = sum(sum(d.values()) for d in docs.values()) / len(docs)
        wanted = set(terms(query))
        df = {t: sum(1 for d in docs.values() if t in d) for t in wanted}
        scored = []
        for chunk in chunks:
            tf, length = docs[chunk.id], sum(docs[chunk.id].values())
            score = sum(
                math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * length / average))
                for t in wanted if tf[t]
            )
            if score > 0:
                scored.append((-score, chunk.id, chunk))
        return [c for _, _, c in sorted(scored)[:limit]]

    async def search_vector(self, query: str, *, limit: int, kinds: Iterable[Kind] | None = None) -> list[Chunk]:
        q = await self.embeddings.aembed_query(query)
        qn = math.sqrt(sum(x * x for x in q)) or 1.0

        def cosine(v: list[float]) -> float:
            return sum(a * b for a, b in zip(q, v, strict=True)) / (qn * (math.sqrt(sum(x * x for x in v)) or 1.0))

        ranked = sorted((-cosine(self.vectors[c.id]), c.id, c) for c in self._candidates(kinds))
        return [c for _, _, c in ranked[:limit]]


# ------------------------------------------------------------------------------------------- Postgres


def _vector(values: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


class PostgresKnowledgeBase:
    """``knowledge_chunks`` in the app schema, on the app's pool (P1)."""

    def __init__(self, pool: AsyncConnectionPool, schema: str, embeddings: Embeddings) -> None:
        self.pool, self.embeddings = pool, embeddings
        self.table = sql.Identifier(schema, "knowledge_chunks")

    def _q(self, query: str) -> sql.Composed:
        """``query`` with ``{table}`` as the schema-qualified table, quoted as an identifier."""
        return sql.SQL(query).format(table=self.table)  # type: ignore[arg-type]  (query is a constant of this class)

    @staticmethod
    def _chunk(row: dict) -> Chunk:
        return Chunk(doc=row["doc"], kind=row["kind"], section=row["section"], heading=row["heading"], part=row["part"], content=row["content"])

    async def doc_hashes(self) -> dict[str, str]:
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(self._q("SELECT DISTINCT doc, doc_hash FROM {table}"))).fetchall()
        return {r["doc"]: r["doc_hash"].strip() for r in rows}  # type: ignore[index, call-overload]

    async def replace_document(self, doc: SourceDocument, doc_hash: str, chunks: Sequence[Chunk]) -> None:
        vectors = await self.embeddings.aembed_documents([c.search_text for c in chunks]) if chunks else []
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(self._q("DELETE FROM {table} WHERE doc = %s"), (doc.id,))
            for chunk, vector in zip(chunks, vectors, strict=True):
                await conn.execute(
                    self._q("INSERT INTO {table} (id, doc, kind, title, version, path, section, heading, part, content, doc_hash, embedding)"
                            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)"),
                    (chunk.id, doc.id, doc.kind, doc.title, doc.version, doc.path, chunk.section, chunk.heading, chunk.part,
                     chunk.content, doc_hash, _vector(vector)),
                )

    async def delete_document(self, doc_id: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(self._q("DELETE FROM {table} WHERE doc = %s"), (doc_id,))

    async def search_text(self, query: str, *, limit: int, kinds: Iterable[Kind] | None = None) -> list[Chunk]:
        q = or_query(query)
        if not q:
            return []
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                self._q("SELECT doc, kind, section, heading, part, content FROM {table}, websearch_to_tsquery('english', %(q)s) query"
                        " WHERE tsv @@ query AND (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s))"
                        " ORDER BY ts_rank_cd(tsv, query) DESC, id LIMIT %(limit)s"),
                {"q": q, "kinds": list(kinds) if kinds is not None else None, "limit": limit},
            )).fetchall()
        return [self._chunk(r) for r in rows]  # type: ignore[arg-type]

    async def search_vector(self, query: str, *, limit: int, kinds: Iterable[Kind] | None = None) -> list[Chunk]:
        vector = _vector(await self.embeddings.aembed_query(query))
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(
                self._q("SELECT doc, kind, section, heading, part, content FROM {table}"
                        " WHERE (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s))"
                        " ORDER BY embedding <=> %(v)s::vector, id LIMIT %(limit)s"),
                {"v": vector, "kinds": list(kinds) if kinds is not None else None, "limit": limit},
            )).fetchall()
        return [self._chunk(r) for r in rows]  # type: ignore[arg-type]
