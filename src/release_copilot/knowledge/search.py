"""Hybrid search: full text and vector, fused with reciprocal rank fusion (RRF), collapsed to sections.

**Why both.** Full text finds the exact words a policy uses ("EF Core", "CONCURRENTLY", a rule id); a vector finds
the section that means the same thing in other words ("lock the table" for "blocks writes"). Each misses what the
other finds.

**Why RRF.** The two scores can't be added: ``ts_rank_cd`` and a cosine distance have unrelated scales, and either
can change with the corpus. RRF uses only the ranks: ``score = sum(1 / (rrf_k + rank))`` over the lists a chunk
appears in. A chunk ranked well in both beats one ranked first in one list only; ``rrf_k`` (60, from the RRF
paper) flattens the head so rank 1 is not worth ten times rank 10.

**Sections, not chunks.** The parts of a long section are fused separately, then a section scores as its best part
(not the sum: a long section would win just for being long) and returns that part's text.
"""

from collections.abc import Iterable, Sequence

from release_copilot.knowledge.model import Chunk, Kind, RetrievedSection
from release_copilot.knowledge.store import KnowledgeBase

POOL = 20  # candidates from each search before fusion
RRF_K = 60


def rrf_fuse(rankings: dict[str, Sequence[Chunk]], *, rrf_k: int = RRF_K) -> list[tuple[Chunk, float, dict[str, int]]]:
    """Chunks by fused score, best first (ties by id): each with its score and its rank (1-based) in each list.
    A list that repeats a chunk counts it once, at its first place, and the ranks after it close up."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    chunks: dict[str, Chunk] = {}
    for name, ranked in rankings.items():
        distinct = list({c.id: c for c in ranked}.values())  # a dict keeps each id's first place: a repeat is dropped
        for rank, chunk in enumerate(distinct, start=1):
            chunks[chunk.id] = chunk
            ranks.setdefault(chunk.id, {})[name] = rank
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)
    return [(chunks[i], scores[i], ranks[i]) for i in sorted(scores, key=lambda i: (-scores[i], i))]


async def hybrid_search(
    kb: KnowledgeBase, query: str, *, k: int = 3, kinds: Iterable[Kind] | None = None, pool: int = POOL, rrf_k: int = RRF_K,
) -> tuple[RetrievedSection, ...]:
    """The top ``k`` sections for ``query``."""
    kinds = tuple(kinds) if kinds is not None else None
    fused = rrf_fuse({
        "text": await kb.search_text(query, limit=pool, kinds=kinds),
        "vector": await kb.search_vector(query, limit=pool, kinds=kinds),
    }, rrf_k=rrf_k)
    found: dict[str, RetrievedSection] = {}
    for chunk, score, ranks in fused:  # best first: the first part seen of a section is its best
        if chunk.citation in found:
            continue
        found[chunk.citation] = RetrievedSection(
            id=chunk.citation, doc=chunk.doc, kind=chunk.kind, section=chunk.section, heading=chunk.heading,
            content=chunk.content, score=score, text_rank=ranks.get("text"), vector_rank=ranks.get("vector"),
        )
        if len(found) == k:
            break
    return tuple(found.values())
