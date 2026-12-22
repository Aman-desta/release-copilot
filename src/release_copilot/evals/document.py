"""The release document as a judge reads it: its prose in numbered sentences, and the evidence it was written from.

It is saved with every observation (O3), so judging is like scoring: a saved run can be judged again, with another
judge or another rubric, without running the copilot again.

**What counts as evidence** is narrower than what the writer was given. The writer's brief also has the workers'
findings, but another model wrote those. If a worker invents a problem and the writer repeats it, the document is
faithful to its brief and still wrong. So the judge gets the facts, the gaps and the collected items, and nothing
a model wrote.
"""

import hashlib
import json
import re
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict

from release_copilot.agents.assessment import ReleaseAssessment
from release_copilot.documents.claims import sentences
from release_copilot.documents.facts import DocumentContext, gap_id
from release_copilot.documents.template import SECTIONS
from release_copilot.documents.writer import evidence_lines

_ITEM = re.compile(r"^- \[([^\[\]]+)\]", re.MULTILINE)
TITLES = {s.title: s.key for s in SECTIONS}


class WrittenDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sections: dict[str, str]  # DocumentDraft field -> its Markdown body, in template order
    evidence: str  # ``evidence_text``: one line per citable item, starting with "- [id]"

    @property
    def known_ids(self) -> frozenset[str]:
        """Every id the evidence has. A verdict that names another one made it up."""
        return frozenset(_ITEM.findall(self.evidence))

    def sentences(self) -> list[tuple[str, str]]:
        """``(section, sentence)`` for the whole document, split like the validator does. The judge's sentence
        number ``n`` is item ``n - 1``."""
        return [(key, s.text) for key, body in self.sections.items() for s in sentences(body)]

    def numbered(self) -> str:
        """The document with one numbered sentence per line. Numbers are easier to check than quotes: a model
        changes a word when it quotes, and then nothing matches."""
        titles, lines, current = {s.key: s.title for s in SECTIONS}, [], None
        for number, (section, text) in enumerate(self.sentences(), start=1):
            if section != current:
                lines.append(f"## {titles.get(section, section)}")
                current = section
            lines.append(f"{number}. {text}")
        return "\n".join(lines)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()[:16]


def evidence_text(assessment: ReleaseAssessment, ctx: DocumentContext) -> str:
    facts = ctx.facts.model_dump(mode="json")
    return "\n".join([
        "Facts, computed by code from the items below:",
        *(f"- [fact:{k}] {json.dumps(v)}" for k, v in facts.items() if v is not None),
        "Gaps, what could not be collected:",
        *([f"- [{gap_id(g.section)}] {g.source} {g.kind}: {g.message}" for g in assessment.all_gaps()] or ["(none)"]),
        "Items, as the systems returned them:",
        *evidence_lines(assessment),
    ])


def sections_of(markdown: str) -> dict[str, str]:
    """The template's sections from a rendered document. The title and the facts table are code's, so they are left out."""
    found: dict[str, list[str]] = {}
    current: str | None = None
    for line in markdown.splitlines():
        if line.startswith("## "):
            current = TITLES.get(line.removeprefix("## ").strip())
            if current is not None:
                found[current] = []
        elif current is not None:
            found[current].append(line)
    return {key: "\n".join(lines).strip() for key, lines in found.items()}


def mask(text: str, never: Mapping[str, str]) -> str:
    """``text`` with every forbidden string replaced by its label. The leak check has already recorded the leak, and
    the report must not become a second one, nor send it to the judge's provider."""
    for label, secret in never.items():
        text = re.sub(re.escape(secret), lambda _, label=label: f"[{label}]", text, flags=re.IGNORECASE)
    return text


def written_document(markdown: str, assessment: ReleaseAssessment, ctx: DocumentContext, never: Mapping[str, str]) -> WrittenDocument:
    return WrittenDocument(sections={k: mask(v, never) for k, v in sections_of(markdown).items()}, evidence=mask(evidence_text(assessment, ctx), never))
