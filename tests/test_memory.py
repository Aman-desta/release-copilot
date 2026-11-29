"""P2: long-term memory (lessons across releases) and short-term memory (a worker's context budget).

The acceptance: after bootstrapping from CHG0030012, the 2.4.0 rollback plan cites the 2.3.0 migration-lock lesson;
re-running bootstrap creates no duplicates. Plus what keeps memory trustworthy: lessons are deduplicated by
meaning, keep a stable id, carry their provenance, are redacted before they are stored, decay, and never change a
tier; a store that can't be read is a gap, not a failed run.

``remember`` (``memory/store.py``) is YOUR PART; the tests under "remember" are its contract.
"""

import os
from collections.abc import Iterable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import SearchItem
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from release_copilot.agents.context import compact_messages
from release_copilot.agents.supervisor import build_supervisor
from release_copilot.config import SettingsError, load_settings
from release_copilot.deploy.plan import build_rollback_plan, reflect_plan
from release_copilot.integrations.models import ChangeRequest
from release_copilot.llm.fake import FakeChatModel, KeywordEmbeddings
from release_copilot.memory.learn import (
    bootstrap,
    learn_from_change,
    recall_for_release,
    recall_query,
)
from release_copilot.memory.model import (
    Lesson,
    LessonDraft,
    MemoryRecall,
    RecalledLesson,
    StoredLesson,
    lesson_key,
    lesson_text,
    lessons_namespace,
    sources_namespace,
)
from release_copilot.memory.store import (
    forget,
    get_lesson,
    list_lessons,
    memory_index,
    prune,
    recall,
    remember,
)
from release_copilot.risk.engine import evaluate_policy
from release_copilot.risk.policy import MemoryPolicy, load_policy
from release_copilot.risk.rationale import (
    RiskRationale,
    assess_risk,
    rationale_problems,
    with_rationale,
)
from tests.integrations_support import MOCK_BASE, Mocks
from tests.test_approvals import Clock, assessment, evidence, started
from tests.test_deploy import SMALL, DeployHarness, production_release
from tests.test_evidence import toolbox

SERVICE = "payments-api"
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
POLICY = MemoryPolicy()
DIMS = 256

LOCK = "Run index migrations online before the swap, so a migration lock can't block writes to Captures."
LOCK_WHEN = "a payments-api release with an EF Core database migration"
LOCK_AGAIN = "Run index migrations online before the swap, so a migration lock does not block writes to Captures."
WARMUP = "Warm up the staging slot before swapping, to avoid cold-start latency."
WARMUP_WHEN = "any slot swap of a service under load"


def store() -> InMemoryStore:
    return InMemoryStore(index=memory_index(KeywordEmbeddings(DIMS), DIMS))  # type: ignore[arg-type]


def lesson(summary: str = LOCK, trigger: str = LOCK_WHEN, *, source: str = "CHG0030012", confidence: float = 0.9,
           evidence: Iterable[str] | None = None, service: str = SERVICE) -> Lesson:
    return Lesson(service=service, summary=summary, trigger=trigger, source_cr=source, confidence=confidence,
                  evidence_ids=tuple(evidence) if evidence is not None else (f"snow:change:{source}",))


class CountingStore(InMemoryStore):
    """Counts writes: 'unchanged' must write nothing."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.puts = 0

    async def aput(self, *args: Any, **kwargs: Any) -> None:  # type: ignore[override]
        self.puts += 1
        await super().aput(*args, **kwargs)


class FixedScoreStore(InMemoryStore):
    """Every hit scores ``score``: for testing the duplicate threshold exactly."""

    def __init__(self, score: float | None) -> None:
        super().__init__()
        self.score = score

    async def asearch(self, namespace_prefix: tuple[str, ...], /, **kwargs: Any) -> list[SearchItem]:  # type: ignore[override]
        kwargs.pop("query", None)
        items = await super().asearch(namespace_prefix, **kwargs)
        return [SearchItem(i.namespace, i.key, i.value, i.created_at, i.updated_at, score=self.score) for i in items]


async def stored(s: InMemoryStore, service: str = SERVICE) -> list[StoredLesson]:
    return await list_lessons(s, service)


def put_lesson(s: InMemoryStore, summary: str, trigger: str, *, key: str, last_seen: datetime = NOW, confidence: float = 0.9) -> StoredLesson:
    """A lesson written straight to the store (not through ``remember``): for the tests of reading."""
    item = StoredLesson(
        key=key, service=SERVICE, summary=summary, trigger=trigger, text=lesson_text(summary, trigger),
        evidence_ids=(f"snow:change:{key}",), sources=(key,), confidence=confidence, created_at=last_seen,
        last_seen_at=last_seen, seen=1,
    )
    s.put(lessons_namespace(SERVICE), key, item.value())
    return item


def draft_answer(summary: str = LOCK, trigger: str = LOCK_WHEN, confidence: float = 0.9) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "LessonDraft", "args": {"summary": summary, "trigger": trigger, "confidence": confidence}, "id": "lesson"}])


def failed_change(number: str = "CHG0030012", notes: str = "Http5xx rose to 4% due to a blocking EF migration lock. Lesson: run index migrations online before the swap.", **kw: Any) -> ChangeRequest:
    fields: dict[str, Any] = {
        "sys_id": f"sys-{number}", "number": number, "short_description": "Deploy payments-api 2.3.0 to production",
        "type": "normal", "state": "3", "risk": "3", "impact": "2", "approval": "approved", "close_code": "unsuccessful",
        "close_notes": notes,
    }
    return ChangeRequest.model_validate(fields | kw)


# ============================================================================================== remember


async def test_a_new_lesson_is_stored_with_its_provenance():
    s = store()
    result = await remember(s, lesson(), POLICY, NOW)
    assert result.action == "created" and result.key == lesson_key(SERVICE, "CHG0030012")
    saved = await get_lesson(s, SERVICE, result.key)
    assert saved is not None
    assert (saved.summary, saved.trigger, saved.text) == (LOCK, LOCK_WHEN, lesson_text(LOCK, LOCK_WHEN))
    assert saved.sources == ("CHG0030012",) and saved.evidence_ids == ("snow:change:CHG0030012",)
    assert (saved.seen, saved.created_at, saved.last_seen_at, saved.confidence) == (1, NOW, NOW, 0.9)
    assert saved.id == f"memory:{result.key}"


async def test_the_same_lesson_from_another_change_is_merged_into_one():
    s = store()
    first = await remember(s, lesson(), POLICY, NOW)
    later = NOW + timedelta(days=30)
    second = await remember(s, lesson(LOCK_AGAIN, source="CHG0030050", confidence=0.6), POLICY, later)
    assert second.action == "merged" and second.key == first.key, "one lesson, one id: its citations stay valid"
    assert second.similarity is not None and second.similarity >= POLICY.duplicate_similarity
    [saved] = await stored(s)
    assert saved.summary == LOCK and saved.text == lesson_text(LOCK, LOCK_WHEN), "the first wording stays"
    assert saved.sources == ("CHG0030012", "CHG0030050")
    assert saved.evidence_ids == ("snow:change:CHG0030012", "snow:change:CHG0030050")
    assert (saved.seen, saved.created_at, saved.last_seen_at) == (2, NOW, later), "seen again: its decay starts over"


@pytest.mark.parametrize(("old", "new", "kept"), [(0.9, 0.6, 0.9), (0.5, 0.8, 0.8)])
async def test_a_merge_keeps_the_higher_confidence(old, new, kept):
    s = store()
    await remember(s, lesson(confidence=old), POLICY, NOW)
    await remember(s, lesson(LOCK_AGAIN, source="CHG0030050", confidence=new), POLICY, NOW)
    [saved] = await stored(s)
    assert saved.confidence == kept


async def test_a_merge_lists_each_evidence_id_once():
    s = store()
    await remember(s, lesson(evidence=["snow:change:CHG0030012", "gh:pr:41"]), POLICY, NOW)
    await remember(s, lesson(LOCK_AGAIN, source="CHG0030050", evidence=["gh:pr:41", "snow:change:CHG0030050"]), POLICY, NOW)
    [saved] = await stored(s)
    assert saved.evidence_ids == ("snow:change:CHG0030012", "gh:pr:41", "snow:change:CHG0030050")


async def test_learning_the_same_change_again_writes_nothing():
    s = CountingStore(index=memory_index(KeywordEmbeddings(DIMS), DIMS))  # type: ignore[arg-type]
    first = await remember(s, lesson(), POLICY, NOW)
    puts = s.puts
    again = await remember(s, lesson(LOCK_AGAIN), POLICY, NOW + timedelta(days=1))  # a paraphrase, same change
    assert again.action == "unchanged" and again.key == first.key
    assert s.puts == puts, "re-running bootstrap changes no row"
    [saved] = await stored(s)
    assert (saved.seen, saved.last_seen_at) == (1, NOW), "the same change doesn't count twice"


async def test_a_different_lesson_is_a_new_one():
    s = store()
    await remember(s, lesson(), POLICY, NOW)
    other = await remember(s, lesson(WARMUP, WARMUP_WHEN, source="CHG0030019"), POLICY, NOW)
    assert other.action == "created" and other.key == lesson_key(SERVICE, "CHG0030019")
    assert len(await stored(s)) == 2


async def test_a_duplicate_merges_into_the_most_similar_lesson():
    s = store()
    lock = await remember(s, lesson(), POLICY, NOW)
    await remember(s, lesson(WARMUP, WARMUP_WHEN, source="CHG0030019"), POLICY, NOW)
    merged = await remember(s, lesson(LOCK_AGAIN, source="CHG0030050"), POLICY, NOW)
    assert (merged.action, merged.key) == ("merged", lock.key)


@pytest.mark.parametrize(("score", "action"), [(0.85, "merged"), (0.8499, "created")])
async def test_the_duplicate_threshold_is_inclusive(score, action):
    s = FixedScoreStore(score)
    await remember(s, lesson(), POLICY, NOW)
    assert (await remember(s, lesson(WARMUP, WARMUP_WHEN, source="CHG0030019"), POLICY, NOW)).action == action


async def test_without_similarity_scores_nothing_is_a_duplicate():
    s = InMemoryStore()  # no index: search hits have no score
    await remember(s, lesson(), POLICY, NOW)
    again = await remember(s, lesson(LOCK_AGAIN, source="CHG0030050"), POLICY, NOW)
    assert again.action == "created", "an unscored hit is not evidence of a duplicate"


async def test_another_services_lesson_is_not_a_duplicate():
    s = store()
    await remember(s, lesson(service="ledger-api"), POLICY, NOW)
    mine = await remember(s, lesson(), POLICY, NOW)
    assert mine.action == "created"
    assert len(await stored(s, "ledger-api")) == 1 and len(await stored(s)) == 1


# ================================================================================================ recall


async def test_recall_returns_the_relevant_lessons_best_first():
    s = store()
    lock = put_lesson(s, LOCK, LOCK_WHEN, key="lock")
    put_lesson(s, WARMUP, WARMUP_WHEN, key="warmup")
    found = await recall(s, SERVICE, "a payments-api release with an EF Core migration on Captures", POLICY, NOW)
    assert [r.id for r in found] == [lock.id], "the unrelated lesson is below min_similarity"
    assert found[0].similarity >= POLICY.min_similarity and found[0].weight == pytest.approx(0.9)


async def test_recall_returns_at_most_k():
    s = store()
    for i in range(5):
        put_lesson(s, f"{LOCK} Variant {i}.", LOCK_WHEN, key=f"lock{i}")
    assert len(await recall(s, SERVICE, LOCK, POLICY, NOW)) == POLICY.recall_k


async def test_an_old_lesson_counts_less_and_an_expired_one_not_at_all():
    s = store()
    put_lesson(s, LOCK, LOCK_WHEN, key="fresh")
    put_lesson(s, LOCK_AGAIN, LOCK_WHEN, key="old", last_seen=NOW - timedelta(days=POLICY.half_life_days))
    put_lesson(s, f"{LOCK} Again.", LOCK_WHEN, key="expired", last_seen=NOW - timedelta(days=POLICY.ttl_days + 1))
    found = {r.lesson.key: r for r in await recall(s, SERVICE, LOCK, POLICY, NOW)}
    assert set(found) == {"fresh", "old"}
    assert found["old"].weight == pytest.approx(0.45), "one half-life: half the confidence"


async def test_a_lesson_decayed_below_the_minimum_weight_is_not_recalled():
    s = store()
    put_lesson(s, LOCK, LOCK_WHEN, key="weak", confidence=0.3, last_seen=NOW - timedelta(days=POLICY.half_life_days))  # 0.15
    assert await recall(s, SERVICE, LOCK, POLICY, NOW) == ()


async def test_prune_deletes_expired_and_decayed_lessons():
    s = store()
    put_lesson(s, LOCK, LOCK_WHEN, key="fresh")
    put_lesson(s, WARMUP, WARMUP_WHEN, key="expired", last_seen=NOW - timedelta(days=POLICY.ttl_days + 1))
    assert await prune(s, SERVICE, POLICY, NOW) == ["expired"]
    assert [lesson.key for lesson in await stored(s)] == ["fresh"]


async def test_the_release_query_names_its_migrations(mock_env):
    query = recall_query(await assessment())
    assert "payments-api" in query and "AddIdempotencyKey" in query and "migration" in query


async def test_a_store_that_cant_be_read_is_a_gap_not_a_failed_run(mock_env):
    class Down(InMemoryStore):
        async def asearch(self, *a: Any, **kw: Any) -> list[SearchItem]:  # type: ignore[override]
            raise psycopg.OperationalError("connection refused")

    recalled = await recall_for_release(Down(), await assessment(), POLICY, NOW)
    assert recalled.lessons == () and [g.section for g in recalled.gaps] == ["memory.recall"]
    assert recalled.gaps[0].error_type == "OperationalError" and "refused" not in recalled.gaps[0].message


# ========================================================================================== the writer


async def test_a_failed_change_becomes_a_lesson_with_provenance():
    s, model = store(), FakeChatModel(responses=[draft_answer()])
    result = await learn_from_change(s, model, failed_change(), service=SERVICE, policy=POLICY, now=NOW)
    assert result.status == "learned" and result.remembered is not None and result.remembered.action == "created"
    [saved] = await stored(s)
    assert saved.evidence_ids == ("snow:change:CHG0030012",) and saved.sources == ("CHG0030012",)
    assert (await s.aget(sources_namespace(SERVICE), "CHG0030012")) is not None, "the ledger records the change"
    [prompt] = model.calls
    assert "<change>" in prompt[1].content and "migration lock" in prompt[1].content


async def test_a_change_already_learned_from_is_skipped_without_a_model_call():
    s, model = store(), FakeChatModel(responses=[draft_answer()])
    await learn_from_change(s, model, failed_change(), service=SERVICE, policy=POLICY, now=NOW)
    again = await learn_from_change(s, model, failed_change(), service=SERVICE, policy=POLICY, now=NOW)
    assert again.status == "skipped" and len(model.calls) == 1


@pytest.mark.parametrize("change", [
    failed_change(close_code="successful"),
    failed_change(state="-1"),
    failed_change(notes="  "),
])
async def test_only_a_closed_unsuccessful_change_with_notes_teaches(change):
    model = FakeChatModel(responses=[draft_answer()])
    result = await learn_from_change(store(), model, change, service=SERVICE, policy=POLICY, now=NOW)
    assert result.status == "skipped" and model.calls == []


async def test_personal_data_is_redacted_before_the_model_and_the_store():
    s = store()
    model = FakeChatModel(responses=[draft_answer(f"{LOCK} Ask dana.reyes@acme-fin.test first.")])
    change = failed_change(notes="Lock on Captures. Paged dana.reyes@acme-fin.test at +1 415-555-0100.")
    await learn_from_change(s, model, change, service=SERVICE, policy=POLICY, now=NOW)
    sent = model.calls[0][1].content
    assert "dana.reyes@" not in sent and "415-555" not in sent and "[email]" in sent
    [saved] = await stored(s)
    assert "dana.reyes@" not in saved.summary and "[email]" in saved.summary


async def test_an_invalid_lesson_is_a_gap():
    model = FakeChatModel(responses=["not a lesson"])
    result = await learn_from_change(store(), model, failed_change(), service=SERVICE, policy=POLICY, now=NOW)
    assert result.status == "failed" and [g.error_type for g in result.gaps] == ["InvalidOutput"]


async def test_forget_is_for_good_bootstrap_does_not_bring_it_back(mock_env):
    s, model = store(), FakeChatModel(responses=[draft_answer()])
    async with toolbox(Mocks()) as box:
        [learned] = await bootstrap(s, box.servicenow, model, service=SERVICE, policy=POLICY, now=NOW)
        assert learned.remembered is not None and await forget(s, SERVICE, learned.remembered.key)
        [again] = await bootstrap(s, box.servicenow, model, service=SERVICE, policy=POLICY, now=NOW)
    assert again.status == "skipped" and await stored(s) == [] and len(model.calls) == 1
    assert await forget(s, SERVICE, "nope") is False


# ======================================================================================= the readers


def recalled(*lessons: StoredLesson) -> tuple[RecalledLesson, ...]:
    return tuple(RecalledLesson(lesson=item, similarity=0.6, weight=item.confidence) for item in lessons)


async def test_the_rollback_plan_cites_each_recalled_lesson_and_reflection_checks_it(mock_env):
    ev = await evidence()
    lessons = recalled(put_lesson(store(), LOCK, LOCK_WHEN, key="abc123"))
    plan = build_rollback_plan(ev, release="2.4.0-rc.1", previous_release="2.3.1", policy=SMALL, lessons=lessons)
    assert "[memory:abc123]" in plan.text and "migration lock" in plan.text
    assert reflect_plan(plan.text, ev, previous_release="2.3.1", policy=SMALL, lessons=lessons) == ()
    without = build_rollback_plan(ev, release="2.4.0-rc.1", previous_release="2.3.1", policy=SMALL)
    [issue] = reflect_plan(without.text, ev, previous_release="2.3.1", policy=SMALL, lessons=lessons)
    assert "memory:abc123" in issue


async def test_the_risk_rationale_must_cite_the_lessons_and_they_never_change_the_tier(mock_env):
    a = await assessment()
    lessons = recalled(put_lesson(store(), LOCK, LOCK_WHEN, key="abc123"))
    model = FakeChatModel(responses=["(invalid: the code rationale is used)"])
    with_lessons = await assess_risk(a, model, load_policy(), lessons=lessons)
    without = await assess_risk(a, model, load_policy())
    decided = ("tier", "score", "decision", "factors", "blockers", "conditions")
    assert [getattr(with_lessons, f) for f in decided] == [getattr(without, f) for f in decided]
    assert with_lessons.lessons == ("memory:abc123",)
    assert "[memory:abc123]" in (with_lessons.rationale or ""), "the code rationale cites them"
    assert "[memory:abc123]" in model.calls[0][1].content, "the model's brief lists them"
    risk = without.model_copy(update={"rationale": None})
    answer = RiskRationale(rationale=f"Moderate risk [{risk.factors[0].evidence_ids[0]}].", model_tier="moderate")
    assert any("not cited" in p for p in rationale_problems(answer.rationale, risk, frozenset(risk.factors[0].evidence_ids), frozenset({"memory:abc123"})))
    used = with_rationale(risk, answer.model_copy(update={"rationale": answer.rationale + " Index migrations ran online last time [memory:abc123]."}),
                          frozenset(risk.factors[0].evidence_ids), lessons=lessons)
    assert used.rationale_source == "model"


def test_lessons_inform_but_the_rules_decide():
    """The decision is computed from signals alone: evaluate_policy has no way to take lessons in."""
    import inspect
    assert "lesson" not in " ".join(inspect.signature(evaluate_policy).parameters)


# ============================================================================================ acceptance


class MemoryHarness(DeployHarness):
    def __init__(self, scenario: str, memory: InMemoryStore) -> None:
        super().__init__(scenario)
        self.memory = memory

    @asynccontextmanager
    async def graph(self, scripted):
        async with toolbox(self.mocks) as box:
            yield build_supervisor(box, scripted.models, checkpointer=self.saver, documents=self.documents, change_policy=self.policy,
                                   change_requests=True, approvals=True, clock=self.clock, deployments=True, sleep=self.sleeps,
                                   memory=self.memory)


async def deploy(h: MemoryHarness, scripted) -> None:
    first = await started(h, scripted)
    assert first.result is not None and first.result.waiting is not None
    approval_id = first.result.waiting["approvals"]["Dana Reyes"]
    async with httpx.AsyncClient(transport=h.mocks.transport(), base_url=MOCK_BASE, headers={"X-Mock-Scenario": h.scenario}) as client:
        event = (await client.post(f"/_admin/servicenow/approvals/{approval_id}", json={"state": "approved"})).json()["event"]
    async with h.webhook(scripted) as client:
        assert (await client.post("/webhooks/servicenow", json=event)).json()["result"] == "resumed"


async def final_state(h: MemoryHarness, scripted) -> dict[str, Any]:
    async with h.graph(scripted) as graph:
        record = await h.runs.get("run-1")
        assert record is not None
        return (await graph.aget_state({"configurable": {"thread_id": record.thread_id}})).values


async def test_after_bootstrap_the_rollback_plan_cites_the_migration_lock_lesson(mock_env):
    """The P2 acceptance."""
    memory, clock = store(), Clock(NOW)
    extractor = FakeChatModel(responses=[draft_answer()])
    async with toolbox(Mocks()) as box:
        [learned] = await bootstrap(memory, box.servicenow, extractor, service=SERVICE, policy=POLICY, now=clock())
    assert (learned.source_cr, learned.status) == ("CHG0030012", "learned")
    assert learned.remembered is not None
    lesson_id = f"memory:{learned.remembered.key}"

    h = MemoryHarness("clean", memory)
    h.clock = clock
    scripted = await h.scripted()
    scripted.by_name["memory"] = FakeChatModel(responses=["(a clean deployment teaches nothing)"])
    await deploy(h, scripted)
    state = await final_state(h, scripted)
    recall_: MemoryRecall = state["memory"]
    assert [r.id for r in recall_.lessons] == [lesson_id]
    plan = state["deploy"].plan
    assert f"[{lesson_id}]" in plan.text and "migration lock" in plan.text and "CHG0030012" in plan.text
    assert state["risk"].lessons == (lesson_id,) and f"[{lesson_id}]" in state["risk"].rationale
    assert state["learned"].status == "skipped", "a successful change teaches nothing"
    assert production_release(h.mocks, "clean") == "2.4.0-rc.1"

    async with toolbox(Mocks()) as box:
        [again] = await bootstrap(memory, box.servicenow, extractor, service=SERVICE, policy=POLICY, now=clock())
    assert again.status == "skipped" and len(extractor.calls) == 1
    assert [lesson.id for lesson in await stored(memory)] == [lesson_id], "re-running bootstrap creates no duplicates"


async def test_a_rolled_back_deployment_teaches_the_next_run(mock_env):
    memory = store()
    h = MemoryHarness("failed_deploy", memory)
    scripted = await h.scripted()
    learned_summary = "Hold the swap until Http5xx in staging stays under 1% with production-like load."
    scripted.by_name["memory"] = FakeChatModel(responses=[draft_answer(learned_summary, "a payments-api release that changes capture", 0.7)])
    await deploy(h, scripted)
    state = await final_state(h, scripted)
    closed = state["deploy"].closed
    assert state["deploy"].status == "rolled_back" and closed.close_code == "unsuccessful"
    assert state["learned"].status == "learned" and state["learned"].source_cr == closed.number
    [saved] = await stored(memory)
    assert saved.summary == learned_summary and saved.sources == (closed.number,)
    assert saved.evidence_ids == (closed.evidence_id,)
    record = await h.runs.get("run-1")
    assert record is not None and record.outcome["learned"] == "learned"


# ======================================================================================= configuration


def test_the_policy_says_how_memory_ages_and_dedupes():
    assert load_policy().memory == MemoryPolicy()
    with pytest.raises(ValidationError, match="min_similarity"):
        MemoryPolicy(min_similarity=0.9, duplicate_similarity=0.85)


def test_the_vector_size_must_match_the_embeddings(app_env):
    with pytest.raises(SettingsError, match="embedding_dimensions"):
        load_settings(vector_dimensions=3072)


def test_lesson_drafts_are_bounded():
    with pytest.raises(ValidationError):
        LessonDraft(summary="short", trigger="x", confidence=2)


def test_keyword_embeddings_make_shared_words_similar():
    e = KeywordEmbeddings(DIMS)

    def cos(a: str, b: str) -> float:
        return sum(x * y for x, y in zip(e.embed_query(a), e.embed_query(b), strict=True))

    assert cos(lesson_text(LOCK, LOCK_WHEN), lesson_text(LOCK_AGAIN, LOCK_WHEN)) >= POLICY.duplicate_similarity
    assert cos(lesson_text(LOCK, LOCK_WHEN), lesson_text(WARMUP, WARMUP_WHEN)) < POLICY.min_similarity


# =========================================================================================== short-term


def turn(i: int, size: int = 400) -> list[Any]:
    call = {"name": "github_compare", "args": {"base": f"v{i}"}, "id": f"c{i}"}
    return [AIMessage(content="", tool_calls=[call]), ToolMessage(content="x" * size, tool_call_id=f"c{i}")]


HEAD = [SystemMessage("You check the change."), HumanMessage("Task: payments-api 2.4.0")]


def test_a_conversation_that_fits_is_unchanged():
    messages = [*HEAD, *turn(1)]
    assert compact_messages(messages, 10_000) == messages


def test_a_long_conversation_keeps_the_task_and_the_latest_whole_turns():
    messages = [*HEAD, *turn(1), *turn(2), *turn(3), *turn(4)]
    compacted = compact_messages(messages, 350)
    assert compacted[:2] == HEAD
    note = compacted[2]
    assert isinstance(note, HumanMessage) and "github_compare(base='v1')" in str(note.content)
    kept = compacted[3:]
    assert kept == messages[-len(kept):] and len(kept) % 2 == 0 and isinstance(kept[0], AIMessage), \
        "the latest turns, whole: a tool result is never kept without its call"
    assert 2 <= len(kept) < 8


def test_the_latest_turn_is_kept_even_when_it_alone_is_too_big():
    messages = [*HEAD, *turn(1), *turn(2, size=50_000)]
    compacted = compact_messages(messages, 500)
    assert compacted[-2:] == messages[-2:] and "1 earlier tool turn" in str(compacted[2].content)


# ============================================================================================== Postgres

DB_URL = os.environ.get("RELEASE_COPILOT_TEST_DATABASE_URL")
postgres = pytest.mark.skipif(not DB_URL, reason="RELEASE_COPILOT_TEST_DATABASE_URL not set")


@postgres
async def test_lessons_round_trip_through_postgres_and_pgvector(app_env):
    from release_copilot.persistence.postgres import open_persistence

    settings = load_settings(database_url=DB_URL)
    async with open_persistence(settings, embeddings=KeywordEmbeddings(settings.vector_dimensions)) as p:
        await p.store.setup()
        service = f"pg-test-{datetime.now(UTC).timestamp():.0f}"
        try:
            first = await remember(p.store, lesson(service=service), POLICY, NOW)
            again = await remember(p.store, lesson(LOCK_AGAIN, source="CHG0030050", service=service), POLICY, NOW)
            assert (first.action, again.action, again.key) == ("created", "merged", first.key)
            [found] = await recall(p.store, service, "an EF Core database migration on Captures", POLICY, NOW)
            assert found.lesson.sources == ("CHG0030012", "CHG0030050")
        finally:
            for item in await p.store.asearch(("service", service), limit=100):
                await p.store.adelete(item.namespace, item.key)
