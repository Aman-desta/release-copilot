"""Online evaluation (O4): sampling, the production source, judging a window, and drift.

YOUR PART's contract is the ``drift`` tests (``detect_drift``). No real LLM: the judge is scripted.
"""

import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from release_copilot.evals.__main__ import main
from release_copilot.evals.document import WrittenDocument
from release_copilot.evals.judge import Judge, JudgeInfo, Verdict
from release_copilot.evals.online import (
    SCORE_PREFIX,
    DriftAlert,
    DriftError,
    DriftPolicy,
    OnlineRun,
    OnlineScore,
    OnlineWindow,
    StateSource,
    checkpoint_state,
    detect_drift,
    low_share,
    online_run,
    sampled,
    score_payloads,
    score_window,
)
from release_copilot.evals.report import save
from release_copilot.evals.rubrics import CRITERIA
from release_copilot.llm.fake import FakeChatModel
from release_copilot.persistence.runs import InMemoryRunStore, RunRecord

T0 = datetime(2026, 12, 22, 0, 0, tzinfo=UTC)
JUDGE = JudgeInfo(model="claude-haiku-5-5")
NAMES = [c.name for c in CRITERIA]
DOC = WrittenDocument(sections={"summary": "Ships two fixes [jira:PAY-1]."}, evidence="- [jira:PAY-1] Fix the retry")


def window(scores: dict[str, list[int]], *, judge: JudgeInfo = JUDGE) -> OnlineWindow:
    """A window with these scores per criterion; criteria left out get none."""
    rows = tuple(OnlineScore(run_id=f"r{i}", trace_id=None, criterion=c, score=s, reason="") for c, values in scores.items() for i, s in enumerate(values))
    return OnlineWindow(judge=judge, since=T0, until=T0 + timedelta(days=1), rate=0.1, finished=100, sampled=10, scores=rows)


def steady(**over: list[int]) -> OnlineWindow:
    """Every criterion at a healthy 4-5 mix, 20 samples, except those given."""
    healthy = [5, 4] * 10
    return window({c: over.get(c, healthy) for c in NAMES})


# --------------------------------------------------------------------------------------- drift: YOUR PART


def test_drift_nothing_moved_no_alert():
    assert detect_drift(steady(), steady(), DriftPolicy()) == ()


def test_drift_a_real_drop_beyond_the_margin_alerts_with_both_means():
    alerts = detect_drift(steady(), steady(faithfulness=[3, 4] * 10), DriftPolicy())
    assert [(a.criterion, a.kind) for a in alerts] == [("faithfulness", "drop")]
    assert (alerts[0].reference, alerts[0].current) == (pytest.approx(4.5), pytest.approx(3.5))


def test_drift_a_drop_within_the_margin_is_not_an_alert():
    """4.5 to 4.2 is real at 20 samples, but the policy allows 0.5."""
    assert detect_drift(steady(), steady(relevance=[5, 4, 4, 4, 4] * 4), DriftPolicy()) == ()


def test_drift_a_drop_the_noise_explains_is_not_an_alert():
    """Means 4.5 and 3.8, but with scores this spread out the bootstrap can't tell: no page at 3 a.m. for noise."""
    noisy_ref = window({c: [5, 5, 5, 5, 3] * 2 for c in NAMES})
    noisy_cur = window({c: [5, 5, 1, 5, 3] * 2 for c in NAMES})
    alerts = detect_drift(noisy_ref, noisy_cur, DriftPolicy(min_samples=10))
    assert "drop" not in {a.kind for a in alerts}


def test_drift_the_tail_is_caught_when_the_mean_hides_it():
    """Most documents got better (4 → 5), a few fell apart (→ 1): the mean barely moves, the share of bad ones does."""
    ref = steady(rollback_completeness=[4] * 20)
    cur = steady(rollback_completeness=[5] * 16 + [1] * 4)
    alerts = detect_drift(ref, cur, DriftPolicy())
    assert [(a.criterion, a.kind) for a in alerts] == [("rollback_completeness", "low_scores")]
    assert (alerts[0].reference, alerts[0].current) == (0.0, pytest.approx(0.2))


def test_drift_the_tail_is_an_increase_not_a_level():
    """Some bad documents are normal; only more of them than before is drift."""
    always_some = [5, 5, 5, 4, 2] * 4
    assert detect_drift(steady(faithfulness=always_some), steady(faithfulness=always_some), DriftPolicy()) == ()


def test_drift_the_tail_bar_includes_its_edge():
    """From 0% to exactly 15% bad is allowed; one more bad document is not."""
    policy = DriftPolicy(min_samples=20, max_low_share_increase=0.15, max_drop=5)  # the tail only
    ref = steady(faithfulness=[5] * 20)
    assert detect_drift(ref, steady(faithfulness=[5] * 17 + [2] * 3), policy) == ()
    assert [a.kind for a in detect_drift(ref, steady(faithfulness=[5] * 16 + [2] * 4), policy)] == ["low_scores"]


def test_drift_a_criterion_can_drop_and_grow_a_tail_in_that_order():
    alerts = detect_drift(steady(), steady(relevance=[3] * 10 + [1] * 10), DriftPolicy())
    assert [(a.criterion, a.kind) for a in alerts] == [("relevance", "drop"), ("relevance", "low_scores")]


def test_drift_too_few_samples_is_said_not_silent():
    """A sampler that stopped looks like a quiet week. Either window short is enough; nothing else is checked."""
    policy = DriftPolicy(min_samples=10)
    alerts = detect_drift(steady(), window({"faithfulness": [1] * 3, "relevance": [5, 4] * 10, "rollback_completeness": [5, 4] * 10}), policy)
    assert [(a.criterion, a.kind) for a in alerts] == [("faithfulness", "insufficient")]
    assert "3" in alerts[0].detail and "10" in alerts[0].detail
    short_ref = window({"faithfulness": [5] * 4, "relevance": [5, 4] * 10, "rollback_completeness": [5, 4] * 10})
    assert [(a.criterion, a.kind) for a in detect_drift(short_ref, steady(), policy)] == [("faithfulness", "insufficient")]


def test_drift_alerts_follow_the_criteria_order():
    cur = steady(faithfulness=[2] * 20, rollback_completeness=[2] * 20, relevance=[2] * 20)
    assert [a.criterion for a in detect_drift(steady(), cur, DriftPolicy()) if a.kind == "drop"] == NAMES


def test_drift_a_new_judge_is_not_the_product_drifting():
    with pytest.raises(DriftError):
        detect_drift(steady(), window({c: [5, 4] * 10 for c in NAMES}, judge=JudgeInfo(model="claude-opus-5-5")), DriftPolicy())
    other_rubric = JudgeInfo(model=JUDGE.model, rubric="0123456789abcdef")
    with pytest.raises(DriftError):
        detect_drift(steady(), window({c: [5, 4] * 10 for c in NAMES}, judge=other_rubric), DriftPolicy())


def test_drift_is_reproducible():
    ref, cur = steady(), steady(faithfulness=[4, 3, 5, 3] * 5)
    assert detect_drift(ref, cur, DriftPolicy(), seed=3) == detect_drift(ref, cur, DriftPolicy(), seed=3)


# -------------------------------------------------------------------------------------------- the policy


def test_the_drift_policy_refuses_what_cannot_work():
    with pytest.raises(ValueError):
        DriftPolicy(min_samples=2)  # the bootstrap is inconclusive below 5
    with pytest.raises(ValueError):
        DriftPolicy(low_score=5)  # every score would be "low"


def test_low_share_counts_at_or_below():
    assert low_share([1, 2, 3, 4], 2) == 0.5


# ---------------------------------------------------------------------------------------------- sampling


def test_sampling_is_deterministic_close_to_the_rate_and_nested():
    ids = [f"run-{i}" for i in range(4000)]
    at10 = {i for i in ids if sampled(i, 0.10)}
    assert at10 == {i for i in ids if sampled(i, 0.10)}, "the same runs every time: a rerun doesn't pay for a new sample"
    assert 0.08 < len(at10) / len(ids) < 0.12
    assert at10 <= {i for i in ids if sampled(i, 0.25)}, "raising the rate adds runs, never swaps them"
    assert not any(sampled(i, 0) for i in ids) and all(sampled(i, 1) for i in ids)
    with pytest.raises(ValueError):
        sampled("x", 1.5)


# ---------------------------------------------------------------------------------------- the production source


def record(run_id: str, finished: datetime | None, status: str = "succeeded") -> RunRecord:
    return RunRecord(run_id=run_id, release="payments-api@2.4.0", attempt=1, thread_id=f"t-{run_id}", status=status,  # type: ignore[arg-type]
                     finished_at=finished, trace_id=f"{run_id:0>32}"[-32:])


async def test_the_run_store_lists_what_succeeded_in_the_window():
    store = InMemoryRunStore()
    for r in (record("a", T0 + timedelta(hours=2)), record("b", T0), record("c", T0 + timedelta(days=1)), record("d", T0 + timedelta(hours=1), "failed"),
              record("e", None, "running")):
        await store.create(r)
    found = await store.finished(T0, T0 + timedelta(days=1))
    assert [r.run_id for r in found] == ["b", "a"], "since included, until excluded, oldest first, only successes"


class _Stored:
    def __init__(self, markdown: str) -> None:
        self.markdown = markdown


class _Document:
    def __init__(self, markdown: str | None) -> None:
        self.record = _Stored(markdown) if markdown is not None else None


async def test_the_state_source_reads_documents_from_the_checkpoints(mock_env):
    from tests.test_documents import assessment_for

    assessment = await assessment_for("clean")
    markdown = "# t\n\n## Summary\n\nShips two fixes [jira:PAY-102].\n"
    store = InMemoryRunStore()
    for r in (record("with", T0 + timedelta(hours=1)), record("without", T0 + timedelta(hours=2)), record("gone", T0 + timedelta(hours=3))):
        await store.create(r)
    states: dict[str, dict[str, Any] | None] = {
        "t-with": {"assessment": assessment, "document": _Document(markdown)},
        "t-without": {"assessment": assessment, "document": _Document(None)},  # the document failed to store
        "t-gone": None,  # the checkpoint was pruned
    }

    async def state(thread_id: str):
        return states[thread_id]

    runs = await StateSource(store, state).finished(T0, T0 + timedelta(days=1))
    assert [r.run_id for r in runs] == ["with"]
    assert runs[0].trace_id == record("with", None).trace_id
    assert runs[0].document.sections["summary"] == "Ships two fixes [jira:PAY-102]."
    assert "[fact:" in runs[0].document.evidence, "the judge gets the facts and the items, as offline"


async def test_checkpoint_state_reads_the_latest_channel_values():
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict

    class S(TypedDict):
        value: int

    def bump(state: S) -> S:
        return {"value": state["value"] + 1}

    graph = StateGraph(S)
    graph.add_node("bump", bump)
    graph.add_edge(START, "bump")
    graph.add_edge("bump", END)
    saver = InMemorySaver()
    await graph.compile(checkpointer=saver).ainvoke({"value": 1}, {"configurable": {"thread_id": "t1"}})
    read = checkpoint_state(saver)
    assert (await read("t1"))["value"] == 2  # type: ignore[index]
    assert await read("nope") is None


def test_a_run_without_a_document_or_an_end_is_not_judged():
    assert online_run(record("x", None), {"assessment": object(), "document": _Document("x")}) is None
    assert online_run(record("x", T0), {"assessment": None, "document": _Document("x")}) is None


# --------------------------------------------------------------------------------------------- judging


class Listed:
    def __init__(self, runs: list[OnlineRun]) -> None:
        self.runs = runs

    async def finished(self, since, until):
        return self.runs


def verdict(score: int) -> AIMessage:
    args = Verdict(score=score, reason="scripted", issues=()).model_dump(mode="json")  # type: ignore[arg-type]
    return AIMessage(content="", tool_calls=[{"name": "Verdict", "args": args, "id": "v"}])


async def test_a_window_judges_only_the_sample_and_sends_scores_to_each_trace():
    runs = [OnlineRun(run_id=f"run-{i}", trace_id=f"{i:032x}" if i % 2 else None, release="r", finished_at=T0, document=DOC) for i in range(40)]
    picked = [r for r in runs if sampled(r.run_id, 0.25)]
    judge = Judge(FakeChatModel(responses=[verdict(5)] * (len(picked) * len(CRITERIA))), name=JUDGE.model)
    w = await score_window(Listed(runs), judge, JUDGE, since=T0, until=T0 + timedelta(hours=1), rate=0.25, parallel=1)
    assert (w.finished, w.sampled) == (40, len(picked)) and 0 < len(picked) < 40
    assert len(w.scores) == len(picked) * len(CRITERIA) and {s.run_id for s in w.scores} == {r.run_id for r in picked}
    payloads = score_payloads(w)
    traced = [r for r in picked if r.trace_id is not None]
    assert len(payloads) == len(traced) * len(CRITERIA), "a run without a trace has nowhere to put a score"
    first = payloads[0]
    assert first["id"].startswith("online-run-") and first["name"].startswith(SCORE_PREFIX) and first["metadata"]["judge"] == JUDGE.model
    assert len({p["id"] for p in payloads}) == len(payloads), "stable and unique: a rerun overwrites"


async def test_an_empty_window_is_refused():
    with pytest.raises(ValueError):
        await score_window(Listed([]), Judge(FakeChatModel(responses=[]), name="j"), JUDGE, since=T0, until=T0, rate=0.1)


# --------------------------------------------------------------------------------------- the command line


def test_online_drift_on_saved_windows_is_free_and_exits_3_on_an_alert(tmp_path, app_env, capsys):
    ref, calm, bad = tmp_path / "ref.json", tmp_path / "calm.json", tmp_path / "bad.json"
    save(steady(), ref)
    save(steady(), calm)
    save(steady(faithfulness=[2, 3] * 10), bad)
    with pytest.raises(SystemExit) as exited:
        main(["online", "--saved", str(calm), "--reference", str(ref)])
    assert exited.value.code == 0
    with pytest.raises(SystemExit) as exited:
        main(["online", "--saved", str(bad), "--reference", str(ref)])
    out = capsys.readouterr().out
    assert exited.value.code == 3 and "ALERT faithfulness drop" in out


def test_drift_alerts_are_json_ready():
    alert = DriftAlert(criterion="faithfulness", kind="drop", detail="x", reference=4.5, current=3.5)
    assert json.loads(alert.model_dump_json())["kind"] == "drop"


@pytest.mark.skipif(not os.environ.get("RELEASE_COPILOT_TEST_DATABASE_URL"), reason="needs RELEASE_COPILOT_TEST_DATABASE_URL")
async def test_the_postgres_run_store_lists_the_window_too():
    from release_copilot.config import DatabaseSettings
    from release_copilot.persistence.postgres import make_pool
    from release_copilot.persistence.runs import PostgresRunStore

    settings = DatabaseSettings(database_url=os.environ["RELEASE_COPILOT_TEST_DATABASE_URL"])  # type: ignore[call-arg]
    pool = make_pool(settings)
    await pool.open(wait=True, timeout=10)
    try:
        store = PostgresRunStore(pool, settings.db_schema)
        tag = datetime.now(UTC).strftime("%H%M%S%f")
        base = datetime(2001, 1, 1, tzinfo=UTC) + timedelta(seconds=int(tag) % 86_400)  # a window nobody else uses
        rows = (("in", base, "succeeded"), ("late", base + timedelta(hours=1), "succeeded"), ("bad", base, "failed"))
        for attempt, (name, at, status) in enumerate(rows, start=1):
            r = record(f"o4-{tag}-{name}", None, "running").model_copy(
                update={"release": f"o4-{tag}@1", "thread_id": f"o4-{tag}-{name}", "attempt": attempt})
            await store.create(r)
            await store.update(r.run_id, status=status, finished_at=at)
        found = await store.finished(base, base + timedelta(hours=1))
        assert [r.run_id for r in found if r.release == f"o4-{tag}@1"] == [f"o4-{tag}-in"]
    finally:
        await pool.close()
