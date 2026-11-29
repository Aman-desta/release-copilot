"""Reading and writing lessons in a LangGraph store (``BaseStore``: ``InMemoryStore`` in tests, ``AsyncPostgresStore``
with a pgvector index in production).

The store embeds one field, ``text`` (``lesson_text``: the summary and when it applies), with the embeddings from F3
(``llm.get_embeddings``). ``asearch(namespace, query=...)`` returns items with a cosine ``score``. Both the
deduplication in ``remember`` and ``recall`` compare against that same field, so "similar" means one thing.
"""

from datetime import datetime
from typing import Any

from langchain_core.embeddings import Embeddings
from langgraph.store.base import BaseStore

from release_copilot.memory.model import (
    Lesson,
    RecalledLesson,
    Remembered,
    StoredLesson,
    lesson_key,
    lessons_namespace,
)
from release_copilot.risk.policy import MemoryPolicy

EMBEDDED_FIELDS = ["text"]


def memory_index(embeddings: Embeddings, dims: int) -> dict[str, Any]:
    """The store's index configuration (``InMemoryStore(index=...)``, ``AsyncPostgresStore(index=...)``)."""
    return {"dims": dims, "embed": embeddings, "fields": EMBEDDED_FIELDS}


async def recall(store: BaseStore, service: str, query: str, policy: MemoryPolicy, now: datetime) -> tuple[RecalledLesson, ...]:
    """The top ``recall_k`` lessons of this service for ``query``: similar enough, not expired, not decayed away.

    Ranked by similarity times the decayed confidence: a close match that nobody has seen for two years can lose to
    a slightly less close one that keeps happening. The vector search returns a candidate pool (4x k) first.
    """
    items = await store.asearch(lessons_namespace(service), query=query, limit=policy.recall_k * 4)
    found = []
    for item in items:
        if item.score is None or item.score < policy.min_similarity:
            continue
        lesson = StoredLesson.from_item(item.key, item.value)
        if lesson.age_days(now) > policy.ttl_days:
            continue
        weight = lesson.weight(now, policy.half_life_days)
        if weight < policy.min_weight:
            continue
        found.append(RecalledLesson(lesson=lesson, similarity=item.score, weight=weight))
    found.sort(key=lambda r: (-r.similarity * r.weight, r.lesson.key))
    return tuple(found[: policy.recall_k])


async def list_lessons(store: BaseStore, service: str, *, page: int = 100) -> list[StoredLesson]:
    """Every lesson of the service (no query: the store's own order), all pages."""
    lessons: list[StoredLesson] = []
    while True:
        items = await store.asearch(lessons_namespace(service), limit=page, offset=len(lessons))
        lessons += [StoredLesson.from_item(i.key, i.value) for i in items]
        if len(items) < page:
            return lessons


async def get_lesson(store: BaseStore, service: str, key: str) -> StoredLesson | None:
    item = await store.aget(lessons_namespace(service), key)
    return None if item is None else StoredLesson.from_item(item.key, item.value)


async def forget(store: BaseStore, service: str, key: str) -> bool:
    """Delete a lesson (an admin's decision: wrong, or poisoned). The provenance ledger keeps its entries, so a
    later bootstrap does not learn it again from the same change. False when there was no such lesson."""
    if await get_lesson(store, service, key) is None:
        return False
    await store.adelete(lessons_namespace(service), key)
    return True


async def prune(store: BaseStore, service: str, policy: MemoryPolicy, now: datetime) -> list[str]:
    """Delete the lessons past their TTL or decayed below ``min_weight``. Returns their keys."""
    removed = []
    for lesson in await list_lessons(store, service):
        if lesson.age_days(now) > policy.ttl_days or lesson.weight(now, policy.half_life_days) < policy.min_weight:
            await store.adelete(lessons_namespace(service), lesson.key)
            removed.append(lesson.key)
    return removed


# ------------------------------------------------------------------------------------------- YOUR PART


async def remember(store: BaseStore, lesson: Lesson, policy: MemoryPolicy, now: datetime) -> Remembered:
    """Store ``lesson``, unless the service already has the same lesson: then merge into it. The contract is in
    tests/test_memory.py.

    1. **Look for a duplicate in this service only**: ``store.asearch(lessons_namespace(lesson.service),
       query=lesson.text, limit=...)``. The best hit is a duplicate when its ``score`` is at least
       ``policy.duplicate_similarity``. A hit without a score (a store with no index) is never a duplicate.
    2. **Duplicate, and this source was already learned** (``lesson.source_cr`` in its ``sources``) -> nothing to
       do: return ``unchanged`` with its key, and **write nothing** (re-running bootstrap changes no row).
    3. **Duplicate from a new source** -> merge into it and return ``merged``, with its key and the score:
       - keep its ``key``, ``summary``, ``trigger``, ``text`` and ``created_at``: a citation of it stays valid, and
         its wording doesn't drift with every paraphrase;
       - ``sources`` + this source, ``evidence_ids`` + the new ones (each once, existing ones first, in order);
       - ``seen`` + 1, ``last_seen_at`` = ``now`` (seen again: its decay starts over);
       - ``confidence`` = the higher of the two (a second change confirming it doesn't make it less sure).
    4. **No duplicate** -> a new ``StoredLesson`` under ``lesson_key(service, source_cr)``: ``sources`` =
       (``source_cr``,), ``seen`` = 1, ``created_at`` = ``last_seen_at`` = ``now``, ``text`` = ``lesson.text``.
       Return ``created``.

    Write with ``store.aput(lessons_namespace(service), key, stored.value())``.
    """
    items = await store.asearch(
        lessons_namespace(lesson.service),
        query=lesson.text,
        limit=1,
    )

    if items:
        item = items[0]
        score = item.score

        if score is not None and score >= policy.duplicate_similarity:
            existing = StoredLesson.from_item(item.key, item.value)

            if lesson.source_cr in existing.sources:
                return Remembered(action="unchanged", key=existing.key)

            evidence_ids = tuple(dict.fromkeys(
                (*existing.evidence_ids, *lesson.evidence_ids)
            ))

            merged = existing.model_copy(update={
                "sources": (*existing.sources, lesson.source_cr),
                "evidence_ids": evidence_ids,
                "seen": existing.seen + 1,
                "last_seen_at": now,
                "confidence": max(existing.confidence, lesson.confidence),
            })

            await store.aput(
                lessons_namespace(lesson.service),
                merged.key,
                merged.value(),
            )

            return Remembered(action="merged", key=merged.key, similarity=score)

    key = lesson_key(lesson.service, lesson.source_cr)
    stored = StoredLesson(
        key=key,
        service=lesson.service,
        summary=lesson.summary,
        trigger=lesson.trigger,
        text=lesson.text,
        evidence_ids=lesson.evidence_ids,
        sources=(lesson.source_cr,),
        confidence=lesson.confidence,
        created_at=now,
        last_seen_at=now,
        seen=1,
    )

    await store.aput(
        lessons_namespace(lesson.service),
        stored.key,
        stored.value(),
    )

    return Remembered(action="created", key=stored.key)
