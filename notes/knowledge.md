# Knowledge

## Simple flow

1. Markdown guidance files enter the ingestion process.
2. The files are parsed into heading-aware chunks, hashed, and compared with previously indexed content.
3. New or changed chunks are embedded and stored; unchanged chunks are skipped and removed files are cleaned up.
4. At runtime, text and vector searches are combined and reduced to relevant sections with citations.
5. Those sections guide risk rationale and document writing; they do not replace code-owned decisions.

## Main connections

- Uses embeddings from [`llm`](llm.md) and storage from [`persistence`](persistence.md).
- Supplies guidance to [`risk`](risk.md) and [`documents`](documents.md).

## Key files

- [`ingest.py`](../src/release_copilot/knowledge/ingest.py)
- [`chunking.py`](../src/release_copilot/knowledge/chunking.py)
- [`search.py`](../src/release_copilot/knowledge/search.py)
- [`guidance.py`](../src/release_copilot/knowledge/guidance.py)
