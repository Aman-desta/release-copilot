"""P3: policy and template RAG: the knowledge base, chunked by heading, searched by full text and vector (RRF).

The acceptance: for 10 labelled queries the right section is in the top 3, and the risk rationale cites the
migration policy section. Plus what keeps retrieval trustworthy: a section has one stable id, ingestion is
idempotent and embeds only what changed, a store that can't be read is a gap, and retrieved policy never changes
a tier.

``chunk_markdown`` (``knowledge/chunking.py``) is YOUR PART; the tests under "chunking" are its contract.
"""

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from release_copilot.documents import validate as validation
from release_copilot.documents.facts import document_context
from release_copilot.documents.graph import DocumentResult
from release_copilot.documents.store import InMemoryDocumentStore
from release_copilot.knowledge.chunking import (
    MAX_CHARS,
    chunk_markdown,
    parse_document,
    slugify,
)
from release_copilot.knowledge.guidance import (
    policy_guidance,
    rule_query,
    template_guidance,
)
from release_copilot.knowledge.ingest import ingest_directory
from release_copilot.knowledge.model import Chunk, RetrievedSection, SourceDocument
from release_copilot.knowledge.search import hybrid_search, rrf_fuse
from release_copilot.knowledge.store import InMemoryKnowledgeBase, or_query, stem, terms
from release_copilot.llm.fake import FakeChatModel, KeywordEmbeddings
from release_copilot.risk.model import RiskAssessment
from release_copilot.risk.policy import KnowledgePolicy, load_policy
from release_copilot.risk.rationale import assess_risk, rationale_problems
from tests.integrations_support import Mocks
from tests.test_approvals import assessment
from tests.test_documents import as_answer, oracle_draft
from tests.test_evidence import IDENTITY, collect, toolbox
from tests.test_supervisor import RUN_ID, Scripted, scripts_for

KNOWLEDGE = Path(__file__).parents[1] / "knowledge"
MIGRATIONS = "policy:change-policy#database-migrations"
DIMS = 256


def doc(body: str, *, id: str = "test-doc", title: str = "Test doc", kind: str = "policy") -> SourceDocument:
    return SourceDocument(id=id, kind=kind, title=title, path=f"{id}.md", body=body)  # type: ignore[arg-type]


def chunks(body: str, **kw: Any) -> tuple[Chunk, ...]:
    return chunk_markdown(doc(body), **kw)


def shape(found: tuple[Chunk, ...]) -> list[tuple[str, str, int, str]]:
    return [(c.section, c.heading, c.part, c.content) for c in found]


def kb() -> InMemoryKnowledgeBase:
    return InMemoryKnowledgeBase(KeywordEmbeddings(DIMS))


async def ingested() -> InMemoryKnowledgeBase:
    base = kb()
    await ingest_directory(base, KNOWLEDGE)
    return base


# ============================================================================================== chunking


def test_a_chunk_per_section_with_its_breadcrumb():
    found = chunks("# Title\nIntro text.\n## A\nA text.\n### A1\nSub text.\n## B\nB text.\n")
    assert shape(found) == [
        ("title", "Title", 1, "Intro text."),
        ("a", "Title > A", 1, "A text."),
        ("a1", "Title > A > A1", 1, "Sub text."),
        ("b", "Title > B", 1, "B text."),  # B closes A and A1: a sibling, not a child
    ]


def test_a_deeper_heading_after_a_shallower_one_closes_only_what_it_should():
    found = chunks("# T\n## A\n### A1\nx\n### A2\ny\n## B\n### B1\nz\n")
    assert [c.heading for c in found] == ["T > A > A1", "T > A > A2", "T > B > B1"]


def test_level_four_and_deeper_headings_are_content():
    [only] = chunks("## Rollback\nSwap back.\n\n#### Details\nVerify health.\n")
    assert (only.section, only.content) == ("rollback", "Swap back.\n\n#### Details\nVerify health.")


def test_a_heading_inside_a_code_fence_is_not_a_heading():
    [only] = chunks("## Script\nRun this:\n\n```bash\n# not a heading\necho hi\n```\n")
    assert only.section == "script" and "# not a heading" in only.content


def test_only_the_marker_that_opened_a_fence_closes_it():
    [only] = chunks("## Script\n```\n~~~\n## Not a heading\n```\nafter\n")
    assert only.section == "script" and "## Not a heading" in only.content


def test_a_fence_does_not_break_a_paragraph_only_a_blank_line_does():
    [only] = chunks("## Rebuild\nRun this:\n```sql\nREINDEX ix;\n```\nthen check.\n")
    assert only.content == "Run this:\n```sql\nREINDEX ix;\n```\nthen check."


def test_a_heading_slugged_intro_collides_with_text_before_the_first_heading():
    with pytest.raises(ValueError, match="intro"):
        chunks("Lead text.\n\n## Intro\nbody\n")
    assert [c.section for c in chunks("## Intro\nbody\n")] == ["intro"]  # no text before it: no collision


def test_text_before_the_first_heading_is_the_intro_and_blank_text_is_not():
    found = chunks("Read this first.\n\n# Title\nBody.\n")
    assert shape(found)[0] == ("intro", "Test doc", 1, "Read this first.")
    assert [c.section for c in chunks("\n\n# Title\nBody.\n")] == ["title"]


def test_an_empty_section_gives_no_chunk_but_stays_in_the_breadcrumb():
    found = chunks("# T\n## Parent\n### Child\nText.\n")
    assert shape(found) == [("child", "T > Parent > Child", 1, "Text.")]


def test_content_is_the_paragraphs_without_the_heading_line():
    [only] = chunks("## A\n\n   First paragraph.   \n\n\n\nSecond\nparagraph.\n\n")
    assert only.content == "First paragraph.\n\nSecond\nparagraph."


@pytest.mark.parametrize("body,slug", [
    ("## Rollback\na\n## Rollback\nb\n", "rollback"),
    ("## Risks\na\n## Risks!\nb\n", "risks"),
    ("## Parent\n### Rollback\na\n## Other\n### Rollback\nb\n", "rollback"),
])
def test_two_headings_with_the_same_slug_are_refused(body, slug):
    with pytest.raises(ValueError, match=slug):
        chunks(body)


def test_a_heading_without_letters_or_digits_is_refused():
    with pytest.raises(ValueError):
        chunks("## ???\ntext\n")


def para(n: int, letter: str) -> str:
    return (letter * n)[:n]


def test_a_long_section_is_split_into_parts_at_paragraph_breaks():
    paras = [para(50, c) for c in "abcde"]
    found = chunks("## Long\n" + "\n\n".join(paras) + "\n", max_chars=120)
    assert [c.part for c in found] == [1, 2, 3] and {c.section for c in found} == {"long"}
    assert [c.content for c in found] == ["\n\n".join(paras[0:2]), "\n\n".join(paras[2:4]), paras[4]]
    assert len({c.id for c in found}) == 3 and {c.citation for c in found} == {"policy:test-doc#long"}


def test_a_part_may_be_exactly_max_chars_long():
    a, b, c = para(59, "a"), para(59, "b"), para(10, "c")  # a + "\n\n" + b is 120
    found = chunks(f"## S\n{a}\n\n{b}\n\n{c}\n", max_chars=120)
    assert [x.content for x in found] == [f"{a}\n\n{b}", c]


def test_a_section_that_fits_is_one_part():
    a, b = para(59, "a"), para(59, "b")
    assert [c.part for c in chunks(f"## S\n{a}\n\n{b}\n", max_chars=120)] == [1]


def test_a_paragraph_longer_than_max_chars_is_a_part_of_its_own_never_cut():
    long = para(300, "x")
    found = chunks(f"## S\nshort\n\n{long}\n\nafter\n", max_chars=100)
    assert [c.content for c in found] == ["short", long, "after"]


def test_a_code_block_with_blank_lines_is_one_paragraph_and_never_split():
    code = "```sql\nCREATE INDEX CONCURRENTLY ix ON captures (id);\n\n\nSET lock_timeout = '5s';\n```"
    found = chunks(f"## S\n{para(60, 'a')}\n\n{code}\n\n{para(60, 'b')}\n", max_chars=100)
    assert code in [c.content for c in found]
    assert all(c.content.count("```") % 2 == 0 for c in found)


def test_chunk_ids_and_citations():
    [only] = chunk_markdown(doc("## Database migrations\nText.\n", id="change-policy"))
    assert (only.id, only.citation) == ("change-policy#database-migrations:1", MIGRATIONS)
    assert only.search_text.startswith("Database migrations\n\n")


def test_the_knowledge_directory_chunks_cleanly():
    docs = [d for p in sorted(KNOWLEDGE.rglob("*.md")) if (d := parse_document(p, KNOWLEDGE)) is not None]
    assert {d.id for d in docs} == {"change-policy", "release-template", "runbook-slot-swap", "runbook-migrations"}
    for d in docs:
        found = chunk_markdown(d)
        assert found and len({c.id for c in found}) == len(found)
        assert all(c.content and (len(c.content) <= MAX_CHARS or "\n\n" not in c.content) for c in found)
    policy = {c.citation for c in chunk_markdown(next(d for d in docs if d.id == "change-policy"))}
    assert MIGRATIONS in policy and "policy:change-policy#risk-tiers-and-approval" in policy


# ============================================================================================== front matter, slugs


@pytest.mark.parametrize("heading,slug", [
    ("Database migrations", "database-migrations"),
    ("Risk tiers & approval", "risk-tiers-approval"),
    ("Online `CREATE INDEX`", "online-create-index"),
    ("  Lock   timeouts  ", "lock-timeouts"),
    ("Step 2 - swap", "step-2-swap"),
])
def test_slugify(heading, slug):
    assert slugify(heading) == slug


def test_a_file_without_front_matter_is_not_knowledge(tmp_path):
    (tmp_path / "README.md").write_text("# Notes\nNot knowledge.\n")
    assert parse_document(tmp_path / "README.md", tmp_path) is None


@pytest.mark.parametrize("front,error", [
    ("id: x\nkind: policy\n", "title"),
    ("id: Bad Id\nkind: policy\ntitle: T\n", "lowercase"),
    ("id: x\nkind: policy\ntitle T\n", "key: value"),
])
def test_bad_front_matter_is_refused(tmp_path, front, error):
    (tmp_path / "x.md").write_text(f"---\n{front}---\n# T\n")
    with pytest.raises(ValueError, match=error):
        parse_document(tmp_path / "x.md", tmp_path)


# ============================================================================================== search


def chunk(name: str, kind: str = "policy", part: int = 1) -> Chunk:
    return Chunk(doc="d", kind=kind, section=name, heading=name, part=part, content=name)  # type: ignore[arg-type]


def test_rrf_rewards_agreement_and_uses_only_ranks():
    a, b, c, d = chunk("a"), chunk("b"), chunk("c"), chunk("d")
    fused = rrf_fuse({"text": [a, b, c], "vector": [b, d]}, rrf_k=60)
    assert [x.section for x, _, _ in fused] == ["b", "a", "d", "c"]
    score_b, ranks_b = fused[0][1], fused[0][2]
    assert score_b == pytest.approx(1 / 62 + 1 / 61) and ranks_b == {"text": 2, "vector": 1}


def test_rrf_counts_a_repeated_chunk_once_per_list_and_breaks_ties_by_id():
    a, b = chunk("a"), chunk("b")
    fused = rrf_fuse({"text": [b, a, b], "vector": [a, b]})
    assert [x.section for x, _, _ in fused] == ["a", "b"]  # equal scores (ranks 1+2 each): by id
    assert fused[0][1] == pytest.approx(fused[1][1])


class Fixed:
    """A knowledge base that returns fixed rankings: for the fusion and collapsing in hybrid_search."""

    def __init__(self, text: list[Chunk], vector: list[Chunk]) -> None:
        self.text, self.vector = text, vector
        self.kinds: list[Any] = []

    async def search_text(self, query: str, *, limit: int, kinds=None) -> list[Chunk]:
        self.kinds.append(kinds)
        return self.text[:limit]

    async def search_vector(self, query: str, *, limit: int, kinds=None) -> list[Chunk]:
        return self.vector[:limit]


async def test_hybrid_search_returns_sections_scored_by_their_best_part():
    long1, long2, short = chunk("long", part=1), chunk("long", part=2), chunk("short")
    found = await hybrid_search(Fixed([long2, short, long1], [short, long1]), "q", k=3)  # type: ignore[arg-type]
    assert [s.section for s in found] == ["short", "long"]
    assert found[1].content == long1.content and (found[1].text_rank, found[1].vector_rank) == (3, 2)


async def test_hybrid_search_honours_k_and_passes_kinds_down():
    base = Fixed([chunk(n) for n in "abcde"], [])
    found = await hybrid_search(base, "q", k=2, kinds=["template"])  # type: ignore[arg-type]
    assert [s.section for s in found] == ["a", "b"] and base.kinds == [("template",)]


def test_full_text_terms_stem_and_drop_stop_words():
    assert terms("Who approves the migrations?") == ["approv", "migrat"]
    assert stem("migrated") == stem("migration") == stem("migrations") == "migrat"
    assert stem("approve") == stem("approved") == stem("approves") == "approv"
    assert or_query("Who approves a high risk change?") == "approves or high or risk or change"


async def test_full_text_matches_any_word_not_all_of_them():
    base = await ingested()
    found = await base.search_text("approves zebra", limit=20)
    assert "policy:change-policy#risk-tiers-and-approval" in [c.citation for c in found], "zebra matches nothing, approves still counts"
    assert all("approv" in terms(c.heading + " " + c.content) for c in found)
    assert await base.search_text("zebra unicorn", limit=5) == []


async def test_kinds_limit_the_search():
    base = await ingested()
    found = await hybrid_search(base, "rollback", k=10, kinds=("template",))
    assert found and {s.kind for s in found} == {"template"}


# ============================================================================================== ingestion


async def test_ingesting_twice_embeds_nothing_the_second_time():
    base = kb()
    first = await ingest_directory(base, KNOWLEDGE)
    embedded = base.embedded
    again = await ingest_directory(base, KNOWLEDGE)
    assert {r.action for r in first} == {"created"} and {r.action for r in again} == {"unchanged"}
    assert base.embedded == embedded and len(first) == 4


async def test_a_changed_file_replaces_its_chunks_and_a_removed_one_is_deleted(tmp_path):
    shutil.copytree(KNOWLEDGE, tmp_path / "k")
    base = kb()
    await ingest_directory(base, tmp_path / "k")
    policy = tmp_path / "k" / "change-policy.md"
    policy.write_text(policy.read_text().replace("## Untracked commits", "## Commits without review"))
    (tmp_path / "k" / "runbooks" / "slot-swap.md").unlink()
    reports = {r.doc: r.action for r in await ingest_directory(base, tmp_path / "k")}
    assert reports == {"change-policy": "updated", "release-template": "unchanged", "runbook-migrations": "unchanged", "runbook-slot-swap": "removed"}
    sections = {c.citation for c in base.chunks.values()}
    assert "policy:change-policy#commits-without-review" in sections
    assert "policy:change-policy#untracked-commits" not in sections, "a renamed section can't linger"
    assert not any(c.doc == "runbook-slot-swap" for c in base.chunks.values())


async def test_two_files_with_the_same_id_are_refused_before_anything_is_written(tmp_path):
    shutil.copytree(KNOWLEDGE, tmp_path / "k")
    shutil.copy(tmp_path / "k" / "change-policy.md", tmp_path / "k" / "copy.md")
    base = kb()
    with pytest.raises(ValueError, match="change-policy"):
        await ingest_directory(base, tmp_path / "k")
    assert base.chunks == {}


# ============================================================================================== acceptance: retrieval

LABELLED = [
    ("db migration: The release changes the database schema", MIGRATIONS),
    ("A critical security vulnerability from Dependabot is still open", "policy:change-policy#security-alerts"),
    ("Who approves a high risk change?", "policy:change-policy#risk-tiers-and-approval"),
    ("Can we deploy during the year-end freeze?", "policy:change-policy#deployment-windows-and-freezes"),
    ("A commit was pushed without a pull request", "policy:change-policy#untracked-commits"),
    ("What goes in the rollback section of the release notes?", "policy:release-template#rollback-summary"),
    ("How do I roll back a slot swap?", "policy:runbook-slot-swap#rolling-back"),
    ("Create an index without locking the table", "policy:runbook-migrations#online-index-creation"),
    ("How do I check health after the swap?", "policy:runbook-slot-swap#health-verification"),
    ("When is a change pre-approved as a standard change?", "policy:change-policy#change-types"),
]


@pytest.mark.parametrize("query,expected", LABELLED)
async def test_the_right_section_is_in_the_top_3(query, expected):
    found = await hybrid_search(await ingested(), query, k=3)
    assert expected in [s.id for s in found], [s.id for s in found]


# ============================================================================================== the risk rationale


class Down:
    """A knowledge base whose database is unreachable."""

    async def search_text(self, *a: Any, **kw: Any) -> list[Chunk]:
        raise OSError("connection refused")

    async def search_vector(self, *a: Any, **kw: Any) -> list[Chunk]:
        raise OSError("connection refused")


async def test_the_risk_rationale_cites_the_migration_policy_section(mock_env):
    """The P3 acceptance (with the code rationale: the model's answer is invalid)."""
    model = FakeChatModel(responses=["(invalid: the code rationale is used)"])
    risk = await assess_risk(await assessment(), model, load_policy(), knowledge=await ingested())
    assert "db-migration" in [f.rule_id for f in risk.factors]
    assert MIGRATIONS in [s.id for s in risk.policy_sections]
    assert f"[{MIGRATIONS}]" in (risk.rationale or "") and risk.rationale_source == "code"
    brief = model.calls[0][1].content
    assert f"[{MIGRATIONS}]" in brief and "<policy>" in brief, "the model's brief lists the sections"


async def test_a_model_rationale_must_cite_every_policy_section(mock_env):
    base, policy = await ingested(), load_policy()
    probe = await assess_risk(await assessment(), FakeChatModel(responses=["(invalid)"]), policy, knowledge=base)
    cites = " ".join(f"[{s.id}]" for s in probe.policy_sections)

    def answer(text: str) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": "RiskRationale", "args": {"rationale": text, "model_tier": probe.tier}, "id": "r"}])

    missing = await assess_risk(await assessment(), FakeChatModel(responses=[answer(f"The release proceeds under the policy [{MIGRATIONS}].")]), policy, knowledge=base)
    if len(probe.policy_sections) > 1:
        assert missing.rationale_source == "code" and any("policy sections are not cited" in p for p in missing.rationale_problems)
    used = await assess_risk(await assessment(), FakeChatModel(responses=[answer(f"The release proceeds under the policy {cites}.")]), policy, knowledge=base)
    assert used.rationale_source == "model", used.rationale_problems


def test_an_unknown_policy_citation_is_a_problem():
    empty = RiskAssessment(tier="low", score=0, decision="proceed", policy_version="t")
    problems = rationale_problems("Proceed [policy:change-policy#nope].", empty, frozenset(), policy_ids=frozenset({MIGRATIONS}))
    assert any("unknown" in p and "nope" in p for p in problems) and any("not cited" in p for p in problems)


async def test_retrieved_policy_never_changes_the_decision(mock_env):
    model = FakeChatModel(responses=["(invalid)", "(invalid)"])
    without = await assess_risk(await assessment(), model, load_policy())
    with_kb = await assess_risk(await assessment(), model, load_policy(), knowledge=await ingested())
    decided = ("tier", "score", "decision", "factors", "blockers", "conditions")
    assert [getattr(with_kb, f) for f in decided] == [getattr(without, f) for f in decided]
    assert without.policy_sections == ()


async def test_a_knowledge_base_that_is_down_is_a_gap_not_a_failed_assessment(mock_env):
    risk = await assess_risk(await assessment(), FakeChatModel(responses=["(invalid)"]), load_policy(), knowledge=Down())  # type: ignore[arg-type]
    assert risk.policy_sections == () and risk.rationale
    [gap] = [g for g in risk.gaps if g.section == "knowledge.risk"]
    assert (gap.error_type, gap.retryable) == ("OSError", True)


async def test_policy_guidance_asks_one_query_per_rule_and_caps_the_sections(mock_env):
    risk = await assess_risk(await assessment(), FakeChatModel(responses=["(invalid)"]), load_policy())
    recall = await policy_guidance(await ingested(), risk, KnowledgePolicy(max_policy_sections=1))
    assert recall.queries == tuple(rule_query(f.rule_id, f.reason) for f in risk.factors)
    assert len(recall.sections) == 1 and {s.kind for s in recall.sections} == {"policy"}


# ============================================================================================== the writer


async def test_template_guidance_finds_each_document_section():
    recall = await template_guidance(await ingested(), KnowledgePolicy())
    ids = recall.ids
    for section in ("summary", "scope", "changes-by-area", "quality-and-security", "deployment-and-migration-notes", "risks", "rollback-summary"):
        assert f"policy:release-template#{section}" in ids


async def test_a_document_may_cite_its_guidance_but_nothing_else(mock_env):
    a = await assessment()
    section = RetrievedSection(id=MIGRATIONS, doc="change-policy", kind="policy", section="database-migrations",
                               heading="Change management policy > Database migrations", content="...", score=0.03)
    ctx = document_context(a)
    ctx = ctx.model_copy(update={"guidance": (section,), "known_ids": ctx.known_ids | {MIGRATIONS}})
    draft = await oracle_draft("clean")
    cited = draft.model_copy(update={"deployment": draft.deployment + f"\nThe migrations run online before the swap [{MIGRATIONS}]."})
    assert validation.validate_document(cited, ctx).ok
    unknown = draft.model_copy(update={"deployment": draft.deployment + "\nThe policy allows it [policy:change-policy#nope]."})
    assert ("unknown_citation", "deployment") in validation.validate_document(unknown, ctx).kinds()


async def test_in_the_supervisor_the_writer_gets_the_template_and_the_risks_policy_sections(mock_env):
    from release_copilot.agents.supervisor import build_supervisor, run_supervisor

    reference = await collect(Mocks("clean"))
    scripted = Scripted(scripts_for(reference))
    scripted.by_name["risk"] = FakeChatModel(responses=["(invalid: the code rationale is used)"])
    draft = await oracle_draft("clean")
    scripted.by_name["writer"] = FakeChatModel(responses=[as_answer(draft.model_copy(update={
        "deployment": draft.deployment + f"\nIndex migrations run online before the swap [{MIGRATIONS}].",
    }))])
    async with toolbox(Mocks("clean")) as box:
        graph = build_supervisor(box, scripted.models, documents=InMemoryDocumentStore(), change_policy=load_policy(), knowledge=await ingested())
        result = await run_supervisor(graph, IDENTITY, run_id=RUN_ID)
    assert result.risk is not None and MIGRATIONS in [s.id for s in result.risk.policy_sections]
    brief = scripted["writer"].calls[0][1].content
    assert "[policy:release-template#risks]" in brief and f"[{MIGRATIONS}]" in brief
    doc: DocumentResult | None = result.document
    assert doc is not None and doc.status == "published", doc and doc.report


# ============================================================================================== Postgres

DB_URL = os.environ.get("RELEASE_COPILOT_TEST_DATABASE_URL")
postgres = pytest.mark.skipif(not DB_URL, reason="RELEASE_COPILOT_TEST_DATABASE_URL not set")


@postgres
async def test_postgres_full_text_and_pgvector_find_the_labelled_sections(app_env):
    from alembic import command
    from alembic.config import Config

    from release_copilot.config import load_settings
    from release_copilot.persistence.postgres import open_persistence

    settings = load_settings(database_url=DB_URL)
    cfg = Config(str(Path(__file__).parents[1] / "alembic.ini"))
    cfg.attributes.update(database_url=DB_URL, db_schema=settings.db_schema)
    command.upgrade(cfg, "head")
    async with open_persistence(settings, embeddings=KeywordEmbeddings(DIMS)) as p:
        try:
            first = await ingest_directory(p.knowledge, KNOWLEDGE)
            again = await ingest_directory(p.knowledge, KNOWLEDGE)
            assert {r.action for r in again} == {"unchanged"} and len(first) == 4
            missed = []
            for query, expected in LABELLED:
                found = [s.id for s in await hybrid_search(p.knowledge, query, k=3)]
                if expected not in found:
                    missed.append((query, expected, found))
            assert missed == []
        finally:
            for doc_id in await p.knowledge.doc_hashes():
                await p.knowledge.delete_document(doc_id)
