"""From a Markdown file to chunks: the front matter, heading slugs, and heading-aware chunking.

**Why by heading.** A policy is written in sections, and a section is what a reader cites: "Database migrations",
not "characters 2400 to 3600". Cutting at fixed sizes splits a rule from its exception and makes the citation
meaningless. So a chunk is one section (headings ``#`` to ``###``), carrying its breadcrumb (``Change management
policy > Database migrations``), which is embedded with the text: a chunk that never names its topic is still found
by it. Only a section too long for one embedding is split, at paragraph breaks, into parts that share its id.
"""

import re
from itertools import groupby
from pathlib import Path

from release_copilot.knowledge.model import DOC_ID, Chunk, SourceDocument

MAX_CHARS = 1200  # per chunk: a few paragraphs, well inside an embedding model's input
HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")  # "# Title", "## Section", "### Sub" (closing #s allowed)
FENCE = re.compile(r"^\s*(```|~~~)")
_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)


def slugify(heading: str) -> str:
    """GitHub-style: lowercase, punctuation dropped, spaces to hyphens. ``"Risk tiers & approval"`` ->
    ``"risk-tiers-approval"``. Empty when the heading has no letters or digits."""
    words = re.sub(r"[^a-z0-9\s-]", "", heading.lower().replace("`", "")).split()
    return re.sub(r"-{2,}", "-", "-".join(words)).strip("-")


def parse_document(path: Path, root: Path) -> SourceDocument | None:
    """A knowledge file, or None when it has no front matter (a README is not knowledge). Front matter is simple
    ``key: value`` lines; ``id``, ``kind`` and ``title`` are required."""
    text = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(text)
    if match is None:
        return None
    meta = {}
    for line in match.group(1).splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, sep, value = line.partition(":")
            if not sep:
                raise ValueError(f"{path}: front matter line {line!r} is not 'key: value'")
            meta[key.strip()] = value.strip().strip("'\"")
    missing = {"id", "kind", "title"} - meta.keys()
    if missing:
        raise ValueError(f"{path}: front matter is missing {', '.join(sorted(missing))}")
    if not DOC_ID.match(meta["id"]):
        raise ValueError(f"{path}: id {meta['id']!r} must be lowercase letters, digits and hyphens")
    return SourceDocument(
        id=meta["id"], kind=meta["kind"], title=meta["title"], version=meta.get("version", ""),  # type: ignore[arg-type]
        path=path.relative_to(root).as_posix(), body=text[match.end():],
    )


# ------------------------------------------------------------------------------------------- YOUR PART


def _pack(paragraphs: list[str], max_chars: int) -> list[str]:
    """Greedy, in order: a paragraph joins the current part while the joined text stays within ``max_chars``;
    one longer than ``max_chars`` is a part of its own, never cut."""
    parts: list[list[str]] = []
    for paragraph in paragraphs:
        if parts and len("\n\n".join([*parts[-1], paragraph])) <= max_chars:
            parts[-1].append(paragraph)
        else:
            parts.append([paragraph])
    return ["\n\n".join(part) for part in parts]


def chunk_markdown(doc: SourceDocument, *, max_chars: int = MAX_CHARS) -> tuple[Chunk, ...]:
    """The document's chunks, in document order. The contract is in tests/test_knowledge.py.

    1. **Sections.** A heading line (``HEADING``: levels 1 to 3) starts a section; ``####`` and deeper are content.
       A line inside a fenced code block (between two ``FENCE`` lines) is never a heading.
    2. **Breadcrumb.** ``heading`` is the titles of the section's path joined with ``" > "``: an ``###`` under an
       ``##`` under the ``#`` is ``"Title > Section > Sub"``. A new heading closes every open heading at its level or
       deeper. ``section`` is ``slugify`` of the section's own heading.
    3. **Text before the first heading** is a section ``"intro"`` whose heading is ``doc.title`` (no chunk if blank).
    4. **Paragraphs.** A section's text (without its heading line) is split into paragraphs at blank lines outside
       code fences, each stripped; a code block, blank lines and all, is one paragraph. ``content`` is the
       paragraphs joined by ``"\n\n"``. A section with no paragraphs (an ``##`` straight followed by an ``###``)
       gives no chunk, but stays in its children's breadcrumb.
    5. **Ids are unique.** Two headings with the same slug in one document -> ``ValueError`` naming the slug (a
       citation must point at one section). A heading whose slug is empty -> ``ValueError`` too.
    6. **Long sections.** When ``content`` is longer than ``max_chars``, the paragraphs are packed in order into
       parts (``part`` 1, 2, ...), each part as long as it can be while its joined text stays within ``max_chars``.
       A paragraph longer than ``max_chars`` is a part of its own: never cut mid-paragraph.
    """
    sections: list[tuple[str, str, list[str | None]]] = [("intro", doc.title, [])]  # None: a paragraph break
    path: list[tuple[int, str]] = []
    seen: set[str] = set()
    fence: str | None = None  # the marker that opened the current fence: only the same marker closes it
    for line in doc.body.splitlines():
        if m := FENCE.match(line):
            fence = m.group(1) if fence is None else (None if m.group(1) == fence else fence)
        elif fence is None and (h := HEADING.match(line)):
            level, title = len(h.group(1)), h.group(2).strip()
            slug = slugify(title)
            if not slug:
                raise ValueError(f"{doc.path}: heading {title!r} has an empty slug")
            if slug in seen:
                raise ValueError(f"{doc.path}: two headings have the slug {slug!r}")
            seen.add(slug)
            path = [(lv, t) for lv, t in path if lv < level] + [(level, title)]
            sections.append((slug, " > ".join(t for _, t in path), []))
            continue
        sections[-1][2].append(None if fence is None and not line.strip() else line)

    chunks: list[Chunk] = []
    for n, (slug, heading, lines) in enumerate(sections):
        paragraphs = [
            p for blank, group in groupby(lines, key=lambda x: x is None) if not blank
            if (p := "\n".join(x for x in group if x is not None).strip())
        ]
        if n == 0 and paragraphs and "intro" in seen:  # the text before the first heading, and a heading slugged intro
            raise ValueError(f"{doc.path}: a heading's slug 'intro' collides with the text before the first heading")
        chunks += [
            Chunk(doc=doc.id, kind=doc.kind, section=slug, heading=heading, part=i, content=content)
            for i, content in enumerate(_pack(paragraphs, max_chars), start=1)
        ]
    return tuple(chunks)
