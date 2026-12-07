# Knowledge

> **In one sentence:** the change policy, the release-notes template and the runbooks are Markdown files that are
> split by heading, embedded and stored; the risk step and the writer search them and cite the exact section a
> rule or instruction comes from.

## Why it exists

The rules in `change_policy.yaml` say *what* happens; the written policy says *why*. A CAB reading "blocked:
quality gate failed" wants to see the written rule behind it. Retrieval (RAG) lets the risk rationale and the
release notes point at that section, like `[policy:change-policy#database-migrations]`, instead of paraphrasing
from memory.

## Simple flow

1. Markdown guidance files enter the ingestion process.
2. The files are parsed into heading-aware chunks, hashed, and compared with previously indexed content.
3. New or changed chunks are embedded and stored; unchanged chunks are skipped and removed files are cleaned up.
4. At runtime, text and vector searches are combined and reduced to relevant sections with citations.
5. Those sections guide risk rationale and document writing; they do not replace code-owned decisions.

## The source files

Everything under the repo's `knowledge/` folder that has **front matter** (a README without it is ignored):

```markdown
---
id: change-policy
kind: policy
title: Change management policy
version: 2026-11-12
---
```

Today: `change-policy.md`, `release-template.md`, and runbooks (`ef-core-migrations.md`, `slot-swap.md`).

## Ingestion: cheap to run after every edit

`python -m release_copilot.knowledge ingest` (or `make ingest`):

- **Chunk by heading.** One chunk per section (`#` to `###`), with its breadcrumb (`Change management policy >
  Database migrations`) embedded together with the text, so a chunk is found by its topic even if its text never
  names it. Only a section longer than 1200 characters is split, at paragraph breaks, keeping the same section id.
  Why not fixed-size chunks? They split a rule from its exception, and "characters 2400–3600" is not a citation.
- **Skip what didn't change.** Each file is hashed. Same hash as stored: skipped, nothing embedded. Changed: all its
  chunks are replaced in one transaction, so a deleted section can't linger. File gone: removed.
- Two files with the same `id` are refused before anything is written.

## Search: two searches, fused

```text
query ─┬─▶ full-text search (Postgres tsvector, any word) ─┐
       └─▶ vector search (cosine, embeddings)           ─┴─▶ RRF ─▶ collapse to sections
```

- Each search returns its top **20**.
- **Reciprocal rank fusion (RRF):** each result scores `1 / (60 + rank)` in each list, summed. A section ranked high
  in both lists wins. It needs no tuning of how the two kinds of score compare.
- Chunks of the same section are collapsed into one result, cited as `policy:<doc>#<section>`.

`python -m release_copilot.knowledge search "your question"` tries a query by hand.

## Who uses it, and how

- **Risk:** after the rules decided, one query per rule that fired (its id and reason), over policy documents
  only; the best section for each, at most 4 in all. The rationale **must** cite each one.
- **Writer:** one query per section of the release document, over the template: what that section must contain.
  It also gets the risk's policy sections and **may** cite them.
- Models see at most 600 characters of each section.

**Retrieval comes after the decision** and nothing it returns reaches the rules: a policy section explains a
decision, it can't make one. If the knowledge base can't be read, that is a gap and the step goes on without it.

## Main connections

- Uses embeddings from [`llm`](llm.md) and storage from [`persistence`](persistence.md).
- Supplies guidance to [`risk`](risk.md) and [`documents`](documents.md).
- Search settings come from the `knowledge` section of `change_policy.yaml` ([policies](policies.md)).

## Key files

- [`ingest.py`](../src/release_copilot/knowledge/ingest.py): hash, skip, replace, remove
- [`chunking.py`](../src/release_copilot/knowledge/chunking.py): front matter, heading slugs, heading-aware chunks
- [`search.py`](../src/release_copilot/knowledge/search.py): hybrid search and RRF
- [`store.py`](../src/release_copilot/knowledge/store.py): `knowledge_chunks` in Postgres (and an in-memory version for tests)
- [`guidance.py`](../src/release_copilot/knowledge/guidance.py): what risk and the writer retrieve and how it's shown
- [`model.py`](../src/release_copilot/knowledge/model.py): a document, its chunks, a retrieved section
