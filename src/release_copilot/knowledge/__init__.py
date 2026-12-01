"""Policy and template RAG (P3): the change policy, the release-document template and the runbooks, retrieved and
cited as ``policy:<doc>#<section>``.

- ``model``: documents, chunks, retrieved sections and their ids.
- ``chunking``: front matter, heading slugs, and heading-aware chunking (a section, split only when long).
- ``store``: the knowledge base: Postgres (``knowledge_chunks``: FTS + pgvector) and an in-memory double.
- ``search``: hybrid search, full text and vector fused with reciprocal rank fusion, collapsed to sections.
- ``ingest``: ``knowledge/`` -> the store, idempotent (an unchanged file is not embedded again).
- ``guidance``: what the risk node and the writer retrieve, and how a section is shown to a model.
- ``__main__``: ``python -m release_copilot.knowledge ingest|search``.
"""
