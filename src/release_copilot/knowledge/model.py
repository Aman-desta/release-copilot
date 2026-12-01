"""A knowledge document, its chunks, and a retrieved section: what the writer and the risk node cite.

**Ids.** A section is cited as ``policy:<doc>#<section>``: the document's id (front matter) and the slug of the
section's heading. Every kind of document (policy, template, runbook) uses the ``policy:`` prefix: one citation
scheme for "the rules we follow". A long section is stored as several chunks (``part`` 1, 2, ...), which share the
section's citation: a reader cites the section, not a fragment of it.
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from release_copilot.evidence.model import EvidenceGap

POLICY_PREFIX = "policy:"
Kind = Literal["policy", "template", "runbook"]
DOC_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def citation(doc: str, section: str) -> str:
    return f"{POLICY_PREFIX}{doc}#{section}"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceDocument(_Frozen):
    """One Markdown file, its front matter parsed (``chunking.parse_document``)."""

    id: str = Field(pattern=DOC_ID.pattern)
    kind: Kind
    title: str = Field(min_length=1)
    version: str = ""
    path: str  # relative to the knowledge directory, for reports
    body: str  # the Markdown after the front matter


class Chunk(_Frozen):
    """A section of a document, or one part of a long section: what is embedded and searched."""

    doc: str
    kind: Kind
    section: str  # the slug of the section's own heading ("intro" for text before the first heading)
    heading: str  # the breadcrumb: "Change management policy > Database migrations"
    part: int = Field(ge=1)
    content: str  # the section's text without its heading line

    @property
    def id(self) -> str:
        return f"{self.doc}#{self.section}:{self.part}"

    @property
    def citation(self) -> str:
        return citation(self.doc, self.section)

    @property
    def search_text(self) -> str:
        """What is embedded: the breadcrumb says what the text is about, even for a part that never names it."""
        return f"{self.heading}\n\n{self.content}"


class RetrievedSection(_Frozen):
    """A section that hybrid search returned, with the scores that put it there."""

    id: str  # policy:<doc>#<section>
    doc: str
    kind: Kind
    section: str
    heading: str
    content: str  # the best-ranked chunk of the section
    score: float  # the fused (RRF) score
    text_rank: int | None = None  # the best chunk's rank in the full-text search (1 = first), None if absent
    vector_rank: int | None = None


class KnowledgeRecall(_Frozen):
    """What a node retrieved: the queries it asked and the sections it got (or the gap when the store was down)."""

    queries: tuple[str, ...] = ()
    sections: tuple[RetrievedSection, ...] = ()
    gaps: tuple[EvidenceGap, ...] = ()

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(s.id for s in self.sections)


class DocumentReport(_Frozen):
    doc: str
    path: str
    action: Literal["created", "updated", "unchanged", "removed"]
    chunks: int = 0

