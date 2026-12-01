"""Ingestion: the ``knowledge/`` directory -> the knowledge base. Idempotent, and only what changed is embedded.

Each document is hashed (its whole file); a document whose hash is stored already is skipped without embedding
anything, a changed one has all its chunks replaced in one transaction (a section removed from the file can't
linger), and a document whose file is gone is removed. So ``make ingest`` after every policy edit is cheap and safe.
"""

import hashlib
from pathlib import Path

from release_copilot.knowledge import chunking
from release_copilot.knowledge.model import DocumentReport
from release_copilot.knowledge.store import KnowledgeBase


async def ingest_directory(kb: KnowledgeBase, root: Path, *, max_chars: int = chunking.MAX_CHARS) -> list[DocumentReport]:
    """Every ``*.md`` under ``root`` with front matter. Two files with the same id -> ``ValueError``, before any write."""
    docs = {}
    for path in sorted(root.rglob("*.md")):
        doc = chunking.parse_document(path, root)
        if doc is None:
            continue
        if doc.id in docs:
            raise ValueError(f"{doc.path} and {docs[doc.id][0].path} both have the id {doc.id!r}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        docs[doc.id] = (doc, digest, chunking.chunk_markdown(doc, max_chars=max_chars))  # through the module
    stored = await kb.doc_hashes()
    reports = []
    for doc_id, (doc, digest, chunks) in docs.items():
        if stored.get(doc_id) == digest:
            reports.append(DocumentReport(doc=doc_id, path=doc.path, action="unchanged", chunks=len(chunks)))
            continue
        await kb.replace_document(doc, digest, chunks)
        reports.append(DocumentReport(doc=doc_id, path=doc.path, action="updated" if doc_id in stored else "created", chunks=len(chunks)))
    for doc_id in sorted(stored.keys() - docs.keys()):
        await kb.delete_document(doc_id)
        reports.append(DocumentReport(doc=doc_id, path="", action="removed"))
    return reports
