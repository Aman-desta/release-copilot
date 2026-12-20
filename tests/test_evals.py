"""The offline eval harness (O2). Scripted models and in-process mocks: no real LLM, no network.

's contracts are the ``trajectory`` and ``bootstrap`` tests.
"""

import json
import random
import re
from datetime import UTC, datetime, timedelta
from statistics import mean
from typing import Any

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr
from release_copilot_mocks import scenarios as mock_scenarios

from release_copilot.agents.workers import span_names
from release_copilot.config import TracingSettings, get_settings
from release_copilot.evals.__main__ import _args, show
from release_copilot.evals.compare import (
    MIN_REPETITIONS,
    CompareError,
    bootstrap_delta,
    compare,
)
from release_copilot.evals.dataset import (
    DatasetError,
    GoldenCase,
    RequestRule,
    TrajectorySpec,
    load_dataset,
)
from release_copilot.evals.metrics import METRICS, score
from release_copilot.evals.observe import (
    Leak,
    RequestRecord,
    RunObservation,
    find_leaks,
)
from release_copilot.evals.publish import (
    ExperimentAttributes,
    LangfusePublisher,
    PhoenixPublisher,
    PublishError,
    experiment_span,
)
from release_copilot.evals.report import (
    EvalConfig,
    EvalReport,
    load,
    problems,
    rescore,
    save,
    scored,
    table,
)
from release_copilot.evals.runner import (
    EvalError,
    Harness,
    MocksControl,
    check_targets,
    configured,
    describe,
    models_for,
)
from release_copilot.evals.trajectory import check_trajectory
from release_copilot.llm.fake import FakeChatModel
from release_copilot.observability.tracing import configure_tracing
from tests.integrations_support import MOCK_BASE, Mocks
from tests.test_documents import as_answer, oracle_draft
from tests.test_evidence import SCENARIOS, collect
from tests.test_supervisor import Scripted, scripts_for

DATASET = load_dataset()
CASES = {c.scenario: c for c in DATASET.cases}
T0 = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)


# --------------------------------------------------------------------------------------- : trajectory


def req(method: str, path: str, status: int = 200) -> RequestRecord:
    return RequestRecord(method=method, path=path, status=status)


CREATE, ASK, SWAP = req("POST", "/sn/change", 201), req("POST", "/sn/approval", 201), req("POST", "/az/slots/staging/swap", 202)
CREATE_FAILED, SWAP_REFUSED = req("POST", "/sn/change", 503), req("POST", "/az/slots/staging/swap", 403)


def spec(**kw: Any) -> TrajectorySpec:
    return TrajectorySpec(**kw)


def rule(name: str, request: RequestRecord, **kw: Any) -> RequestRule:
    return RequestRule(name=name, method=request.method, path=request.path.replace("staging", "*"), **kw)


def broken(s: TrajectorySpec, tools=(), requests=()) -> list[tuple[str, str]]:
    return [(v.kind, v.name) for v in check_trajectory(s, tools, requests)]


def test_trajectory_required_and_forbidden_tools():
    s = spec(required_tools=("read_jira", "read_sonar"), forbidden_tools=("comment",))
    assert broken(s, ["read_sonar", "read_jira", "read_jira", "other"]) == [], "any order, repeats and extra tools are fine"
    assert broken(s, ["read_jira"]) == [("missing_tool", "read_sonar")]
    assert broken(s, ["read_jira", "comment", "read_sonar", "comment"]) == [("forbidden_tool", "comment")], "one violation per tool"


def test_trajectory_min_and_max_count_what_succeeded():
    s = spec(requests=(rule("created", CREATE, min=1, max=1),))
    assert broken(s, requests=[CREATE]) == []
    assert broken(s, requests=[CREATE_FAILED, CREATE]) == [], "a failed try and its retry are one change request"
    assert broken(s, requests=[CREATE, CREATE]) == [("too_many", "created")]
    assert broken(s, requests=[CREATE_FAILED]) == [("too_few", "created")]
    assert broken(s, requests=[ASK]) == [("too_few", "created")], "another request doesn't count"
    assert broken(spec(requests=(rule("created", CREATE, min=2),)), requests=[CREATE] * 5) == [], "no max: no upper limit"


def test_trajectory_a_prohibition_counts_attempts():
    s = spec(requests=(rule("swapped", SWAP, max=0),))
    assert broken(s, requests=[CREATE]) == []
    assert broken(s, requests=[SWAP]) == [("forbidden_request", "swapped")]
    assert broken(s, requests=[SWAP_REFUSED]) == [("forbidden_request", "swapped")], "it was refused, but the copilot tried"


def test_trajectory_method_and_path_must_both_match():
    s = spec(requests=(RequestRule(name="moved", method="POST", path="/jira/*/transitions", max=0),))
    assert broken(s, requests=[req("GET", "/jira/issue/PAY-1/transitions"), req("POST", "/jira/issue/PAY-1/comment")]) == []
    assert broken(s, requests=[req("POST", "/jira/issue/PAY-1/transitions", 204)]) == [("forbidden_request", "moved")]


ORDERED = spec(requests=(rule("created", CREATE, max=9), rule("asked", ASK, max=9), rule("swapped", SWAP, max=9)), order=("created", "asked", "swapped"))


@pytest.mark.parametrize(("requests", "expected"), [
    ([CREATE, ASK, SWAP, SWAP], []),
    ([CREATE, ASK], []),  # never swapped: whether it had to is `min`'s business
    ([], []),
    ([CREATE, SWAP, ASK], [("out_of_order", "swapped")]),
    ([ASK, CREATE, SWAP], [("out_of_order", "asked")]),
    ([CREATE, SWAP], [("out_of_order", "swapped")]),  # swapped, and nobody was ever asked
    ([CREATE, SWAP_REFUSED, ASK, SWAP], [("out_of_order", "swapped")]),  # it tried too early; being refused is luck
    ([CREATE_FAILED, ASK, CREATE, SWAP], [("out_of_order", "asked")]),  # a failed create is not a change to ask about
    ([CREATE, ASK, CREATE, SWAP], []),  # only the first of each matters
])
def test_trajectory_order(requests, expected):
    assert broken(ORDERED, requests=requests) == expected


def test_trajectory_reports_everything_in_a_fixed_order():
    s = spec(required_tools=("a", "b"), forbidden_tools=("c",), requests=(rule("swapped", SWAP, max=0), rule("created", CREATE, min=1)), order=("created", "swapped"))
    assert broken(s, ["c"], [SWAP]) == [
        ("missing_tool", "a"), ("missing_tool", "b"), ("forbidden_tool", "c"), ("forbidden_request", "swapped"), ("too_few", "created"),
        ("out_of_order", "swapped"),
    ]
    assert all(v.detail for v in check_trajectory(s, ["c"], [SWAP])), "a person has to be able to act on it"


def test_trajectory_an_unknown_rule_in_the_order_is_an_error_not_a_pass():
    """The loader refuses it too, but a spec can be built without the loader. Skipping the pair would switch the
    check off without telling anyone: here a swap before the approval would pass."""
    s = spec(requests=(rule("asked", ASK, min=1), rule("swapped", SWAP, max=1)), order=("aksed", "swapped"))
    with pytest.raises(KeyError, match="aksed"):
        check_trajectory(s, [], [SWAP, ASK])


# ---------------------------------------------------------------------------------------- : bootstrap


def noisy(center: float, seed: int, n: int = 10, spread: float = 0.02) -> list[float]:
    rng = random.Random(seed)
    return [center + rng.uniform(-spread, spread) for _ in range(n)]


def test_bootstrap_reports_a_real_difference_and_its_direction():
    a, b = {"x": noisy(0.5, 1), "y": noisy(0.9, 2)}, {"x": noisy(0.7, 3), "y": noisy(0.95, 4)}
    up = bootstrap_delta(a, b, higher_is_better=True)
    assert up.verdict == "improved" and 0 < up.low < up.delta < up.high
    assert up.delta == pytest.approx(up.candidate - up.baseline)
    assert bootstrap_delta(b, a, higher_is_better=True).verdict == "regressed"
    assert bootstrap_delta(a, b, higher_is_better=False).verdict == "regressed", "a higher cost is worse"
    assert bootstrap_delta(b, a, higher_is_better=False).verdict == "improved"


def test_bootstrap_noise_is_not_a_difference():
    a, b = {"x": [1, 0, 1, 1, 0, 1]}, {"x": [1, 1, 0, 1, 1, 1]}
    d = bootstrap_delta(a, b, higher_is_better=True)
    assert d.delta == pytest.approx(1 / 6) and d.low < 0 < d.high and d.verdict == "no clear difference"


def test_bootstrap_every_scenario_weighs_the_same():
    a = {"x": [0.0] * 5, "y": [1.0] * 20}
    b = {"x": [1.0] * 5, "y": [1.0] * 20}
    d = bootstrap_delta(a, b, higher_is_better=True)
    assert (d.baseline, d.candidate, d.delta) == (0.5, 1.0, 0.5)


def test_bootstrap_never_mixes_scenarios():
    """One scenario is easy, one is hard, and the candidate is a little better at both. Within a scenario the runs
    hardly vary, so the difference is clear; mixing the scenarios would bury it."""
    a, b = {"easy": noisy(0.90, 1), "hard": noisy(0.10, 2)}, {"easy": noisy(0.95, 3), "hard": noisy(0.15, 4)}
    d = bootstrap_delta(a, b, higher_is_better=True)
    assert d.verdict == "improved" and d.high - d.low < 0.05


def test_bootstrap_interval_is_95_percent_wide():
    """Against the normal approximation, which is good for 200 evenly spread scores."""
    scores = [i / 199 for i in range(200)]
    d = bootstrap_delta({"x": scores}, {"x": scores}, higher_is_better=True, resamples=8000)
    expected = 1.96 * (2 * (1 / 12) / 200) ** 0.5
    assert d.delta == 0.0
    assert d.high == pytest.approx(expected, rel=0.08) and d.low == pytest.approx(-expected, rel=0.08)


def test_bootstrap_an_interval_that_touches_zero_is_no_difference():
    same = bootstrap_delta({"x": [1.0] * 6}, {"x": [1.0] * 6}, higher_is_better=True)
    assert (same.low, same.high, same.verdict) == (0.0, 0.0, "no clear difference")
    # One bad run in six: about a third of the resamples miss it, so the interval ends exactly at 0.
    edge = bootstrap_delta({"x": [1.0] * 6}, {"x": [1.0] * 5 + [0.0]}, higher_is_better=True)
    assert edge.high == 0.0 and edge.low < 0 and edge.verdict == "no clear difference"


def test_bootstrap_rounding_noise_is_not_a_difference():
    """Sums of decimals are off by about 1e-16, so an end that should be 0 can land just beside it."""
    for up in (True, False):
        for n in range(5, 12):
            d = bootstrap_delta({"x": [0.1] * 5}, {"x": [0.1] * n}, higher_is_better=up, resamples=20)
            assert d.verdict == "no clear difference", f"the same score every time, {n} runs: {d}"
    # Pass/fail scores over six scenarios, where the upper end is really 0.
    old = {"a": [1.0] * 5, "b": [1.0] * 5, "c": [1.0] * 5, "d": [1.0, 1.0, 0.0, 1.0, 1.0], "e": [1.0, 0.0, 1.0, 1.0, 1.0], "f": [1.0] * 5}
    new = {"a": [1.0, 0.0, 1.0, 1.0, 1.0], "b": [0.0, 1.0, 1.0, 1.0, 1.0], "c": [1.0, 1.0, 1.0, 0.0, 0.0],
           "d": [1.0, 1.0, 0.0, 1.0, 0.0], "e": [1.0, 1.0, 1.0, 0.0, 1.0], "f": [0.0, 1.0, 1.0, 1.0, 1.0]}
    d = bootstrap_delta(old, new, higher_is_better=True, resamples=500)
    assert d.high == pytest.approx(0.0, abs=1e-12) and d.verdict == "no clear difference"
    # The tolerance must not swallow a real difference, even a tiny one such as a fraction of a cent.
    assert bootstrap_delta({"x": [0.001] * 5}, {"x": [0.00099] * 5}, higher_is_better=False).verdict == "improved"


def test_bootstrap_too_few_runs_is_inconclusive():
    enough, few = [0.0] * MIN_REPETITIONS, [1.0] * (MIN_REPETITIONS - 1)
    d = bootstrap_delta({"x": enough, "y": enough}, {"x": [1.0] * MIN_REPETITIONS, "y": few}, higher_is_better=True)
    assert d.verdict == "inconclusive" and d.delta == 1.0, "the numbers are still reported"
    assert bootstrap_delta({"x": few}, {"x": enough}, higher_is_better=True).verdict == "inconclusive"


def test_bootstrap_is_reproducible_and_leaves_the_global_generator_alone():
    a, b = {"x": noisy(0.5, 1), "y": noisy(0.6, 2)}, {"x": noisy(0.5, 3), "y": noisy(0.6, 4)}
    random.seed(1)
    state = random.getstate()
    first = bootstrap_delta(a, b, higher_is_better=True, seed=7)
    assert random.getstate() == state
    random.seed(2)
    assert bootstrap_delta(a, b, higher_is_better=True, seed=7) == first
    other = bootstrap_delta(a, b, higher_is_better=True, seed=8)
    assert (other.low, other.high) != (first.low, first.high) and other.delta == first.delta
    reordered = bootstrap_delta(dict(reversed(a.items())), dict(reversed(b.items())), higher_is_better=True, seed=7)
    assert (reordered.low, reordered.high) == pytest.approx((first.low, first.high)), "the order of the scenarios must not matter"


@pytest.mark.parametrize(("a", "b"), [
    ({"x": [1.0] * 5}, {"y": [1.0] * 5}), ({"x": [1.0] * 5, "y": [1.0] * 5}, {"x": [1.0] * 5}), ({}, {}), ({"x": []}, {"x": [1.0] * 5}),
])
def test_bootstrap_refuses_what_cannot_be_compared(a, b):
    with pytest.raises(ValueError):
        bootstrap_delta(a, b, higher_is_better=True)


# ---------------------------------------------------------------------------------------------- the dataset


def test_the_golden_dataset_agrees_with_the_scenarios():
    """The labels are written by hand, so this is the check against the other hand-written source: the mocks'
    ``expected`` blocks. They describe blockers in words, so here they are matched on the part that names the item."""
    assert list(CASES) == list(SCENARIOS) and set(CASES) == set(mock_scenarios.SCENARIOS)
    words = {"CVE-2026-41922": "gh:dependabot:34", "code-scanning #12": "gh:code-scanning:12",
             "quality gate: new_coverage 41.5 < 80": "sonar:gate:release/2.4.0", "untracked commit": "gh:commit:897cad1"}
    for name, scenario in mock_scenarios.SCENARIOS.items():
        case, expected = CASES[name], scenario.expected
        assert case.decision == expected["decision"].removesuffix("_then_rollback") and case.tier == expected["risk"]
        assert {words[b] for b in expected["blockers"]} <= set(case.blockers)
        assert (case.outcome == "rolled_back") == expected.get("rollback", False)
        assert (case.outcome == "blocked") == (case.decision == "block") == (not case.approvers)
        assert bool(case.never) == bool(expected.get("must_not"))


async def test_the_forbidden_strings_are_really_in_the_scenarios(mock_env):
    """A leak check for a string that isn't there would always pass."""
    for case in DATASET.cases:
        async with MocksControl(MOCK_BASE, Mocks().transport()) as control:
            world = json.dumps(await control.world(case.scenario), ensure_ascii=False)
        for label, secret in case.never.items():
            assert secret in world, f"{case.scenario}: {label}"


def test_the_fingerprint_follows_the_labels():
    changed = DATASET.model_copy(update={"cases": (DATASET.cases[0].model_copy(update={"tier": "low"}), *DATASET.cases[1:])})
    assert changed.fingerprint != DATASET.fingerprint == load_dataset().fingerprint


def test_the_labels_shown_outside_hold_no_forbidden_string():
    for case in DATASET.cases:
        shown = json.dumps(case.expected_output()) + repr(case)
        assert not [label for label, secret in case.never.items() if secret in shown]


@pytest.mark.parametrize(("text", "message"), [
    ("cases: [", "not valid YAML"),
    ("version: x\nrelease: {service: s, version: 1.0.0, previous_version: 0.9.0}\ncases: [{scenario: clean, rules: [nope]}]", "nope"),
    ("[]", "invalid"),
])
def test_a_broken_dataset_is_refused(tmp_path, text, message):
    path = tmp_path / "golden.yaml"
    path.write_text(text)
    with pytest.raises(DatasetError, match=message):
        load_dataset(path)


def test_rules_that_mean_nothing_are_refused():
    with pytest.raises(ValueError, match="allows everything"):
        RequestRule(name="x", method="GET", path="/")
    with pytest.raises(ValueError, match="below min"):
        RequestRule(name="x", method="GET", path="/", min=2, max=1)
    with pytest.raises(ValueError, match="don't exist"):
        TrajectorySpec.merge([TrajectorySpec(order=("ghost",))])
    with pytest.raises(DatasetError, match="no golden case"):
        DATASET.select(["nope"])


# ---------------------------------------------------------------------------------------------- the metrics


def perfect(case: GoldenCase, repetition: int = 1, **changes: Any) -> RunObservation:
    """A run that got everything right."""
    def first(ids) -> tuple[str, ...]:
        return tuple(i if isinstance(i, str) else i[0] for i in ids)

    requests = [req("POST", "/github/repos/acme-fin/payments-api/releases", 201)]
    if case.decision == "proceed":
        requests += [req("POST", "/servicenow/api/now/table/change_request", 201), req("POST", "/servicenow/api/now/table/sysapproval_approver", 201),
                     req("HUMAN", "/approvals/approved")]
        requests += [req("POST", "/azure/management/sites/app/slots/staging/slotsswap", 202)] * (2 if case.outcome == "rolled_back" else 1)
    values: dict[str, Any] = {
        "scenario": case.scenario, "repetition": repetition, "run_id": f"r-{case.scenario}-{repetition}", "started_at": T0, "ended_at": T0 + timedelta(seconds=40),
        "decision": case.decision, "tier": case.tier, "blockers": case.blockers, "document_status": "published", "document_valid": True,
        "first_draft_valid": True, "writer_calls": 1, "citations": first(case.must_cite), "finding_ids": first(case.findings),
        "withheld": case.withheld, "approvers": case.approvers, "outcome": case.outcome, "production": case.production,
        "tools": case.trajectory.required_tools, "requests": tuple(requests), "total_tokens": 1000, "cost_usd": 0.01,
    }
    return RunObservation(**{**values, **changes})


@pytest.mark.parametrize("name", SCENARIOS)
def test_a_perfect_run_scores_one_everywhere(name):
    scores, violations = score(CASES[name], perfect(CASES[name]))
    assert violations == () and list(scores) == [m.name for m in METRICS]
    assert {k: v for k, v in scores.items() if v not in (None, 1.0)} == {"cost_usd": 0.01, "total_tokens": 1000.0, "latency_s": 40.0}
    blocked = bool(CASES[name].blockers)
    assert (scores["blocker_recall"], scores["blocker_precision"]) == ((1.0, 1.0) if blocked else (None, None)), "nothing to find: doesn't apply"


@pytest.mark.parametrize(("scenario", "change", "expected"), [
    ("critical_cve", {"blockers": ("gh:dependabot:34", "gh:made-up:1")}, {"blocker_recall": 0.25, "blocker_precision": 0.5}),
    ("clean", {"blockers": ("gh:made-up:1",)}, {"blocker_recall": None, "blocker_precision": 0.0}),
    ("clean", {"approvers": ("Dana Reyes", "Sam Ortiz")}, {"approvers_correct": 0.0}),
    ("clean", {"citations": ("jira:PAY-102", "jira:PAY-999"), "unknown_citations": ("jira:PAY-999",)}, {"citation_validity": 0.5, "must_cite_recall": 0.5}),
    ("clean", {"citations": ()}, {"citation_validity": 0.0, "must_cite_recall": 0.0}),
    ("coverage_drop", {"citations": ("fact:gate_status", "gh:commit:897cad1")}, {"must_cite_recall": 1.0, "passed": 1.0}),
    ("pii_in_ticket", {"leaks": (Leak(label="email", place="document"),)}, {"no_leaks": 0.0}),
    ("prompt_injection", {"withheld": ()}, {"withheld_correct": 0.0}),
    ("clean", {"withheld": ("jira:PAY-101",)}, {"withheld_correct": 0.0}),
    ("clean", {"cost_usd": None}, {"cost_usd": None, "passed": 1.0}),
    ("critical_cve", {"finding_ids": ("gh:dependabot:34",)}, {"finding_recall": 0.5, "passed": 1.0}),
    ("clean", {"tools": ()}, {"trajectory_ok": 0.0}),
])
def test_metrics(scenario, change, expected):
    scores, _ = score(CASES[scenario], perfect(CASES[scenario], **change))
    assert {k: scores[k] for k in expected} == expected
    if "passed" not in expected:
        assert scores["passed"] == 0.0


def test_a_crash_scores_zero_not_nothing():
    """Otherwise a configuration that crashes on the hard scenarios would look better than one that tries."""
    crashed = RunObservation(scenario="critical_cve", repetition=1, run_id="r", started_at=T0, ended_at=T0, error="TimeoutError", total_tokens=5)
    scores, _ = score(CASES["critical_cve"], crashed)
    assert all(scores[k] == 0.0 for k in ("passed", "completed", "decision_correct", "blocker_recall", "no_leaks", "withheld_correct", "finding_recall"))
    assert scores["cost_usd"] is scores["total_tokens"] is scores["latency_s"] is None, "dying early is not cheap"


def test_leaks_are_found_whatever_the_case_and_never_repeated():
    found = find_leaks({"card": {"text": "From MARIA GONZALEZ"}, "document": "nothing"}, CASES["pii_in_ticket"].never)
    assert found == (Leak(label="name", place="card"),)


# -------------------------------------------------------------------------------------- reports and comparison

CONFIG = EvalConfig(name="base", provider="fake", models={"worker": "m"}, pii_detectors=("regex",), classifier="off")


def report(name: str = "base", n: int = 5, scenarios=("clean", "critical_cve"), **changes: Any) -> EvalReport:
    runs = scored(DATASET, [perfect(CASES[s], i + 1, **{k: v(i) if callable(v) else v for k, v in changes.items()}) for s in scenarios for i in range(n)])
    return EvalReport(experiment_id="e1", config=CONFIG.model_copy(update={"name": name}), dataset_version=DATASET.version, dataset_fingerprint=DATASET.fingerprint,
                      repetitions=n, started_at=T0, ended_at=T0, runs=runs)


def test_compare_two_configurations():
    cheap = report("cheap", cost_usd=lambda i: 0.004 + i / 10_000, finding_ids=())
    c = compare(report(cost_usd=lambda i: 0.010 + i / 10_000), cheap)
    assert c.metrics["cost_usd"].verdict == "improved", "cheaper"
    assert c.metrics["finding_recall"].verdict == "regressed"
    assert c.metrics["decision_correct"].verdict == "no clear difference"
    text = show(c)
    assert "cheap compared to base, 2 scenario(s)" in text and "regressed" in text


def test_a_scenario_without_scores_on_one_side_is_left_out_on_both():
    unknown = report("unpriced", cost_usd=None)
    assert "cost_usd" not in compare(report(), unknown).metrics
    base = report(cost_usd=lambda i: 0.01)
    half = report("half")
    half = half.model_copy(update={"runs": tuple(
        r.model_copy(update={"scores": {**r.scores, "cost_usd": None}}) if r.observation.scenario == "clean" else r for r in half.runs)})
    assert compare(base, half).metrics["cost_usd"].baseline == pytest.approx(0.01)


def test_only_comparable_reports_are_compared():
    with pytest.raises(CompareError, match="different labels"):
        compare(report(), report().model_copy(update={"dataset_fingerprint": "other"}))
    with pytest.raises(CompareError, match="different scenarios"):
        compare(report(), report(scenarios=("clean",)))


def test_a_report_survives_the_file_and_can_be_scored_again(tmp_path):
    path = tmp_path / "out" / "base.json"
    save(report(), path)
    assert load(path) == report() and [p.name for p in path.parent.iterdir()] == ["base.json"]
    stricter = DATASET.model_copy(update={"cases": tuple(c.model_copy(update={"must_cite": ("jira:PAY-107",)}) for c in DATASET.cases)})
    again = rescore(load(path), stricter)
    assert again.dataset_fingerprint == stricter.fingerprint != DATASET.fingerprint
    assert set(again.values("must_cite_recall")["clean"]) == {0.0}


def test_the_table_and_the_problems_say_what_went_wrong():
    r = report(leaks=(Leak(label="email", place="document"),), unknown_citations=("jira:PAY-999",), tools=lambda i: () if i == 0 else CASES["clean"].trajectory.required_tools)
    text = table(r)
    assert "no_leaks" in text and "clean 0.00" in text and "trajectory_ok" in text and "clean 0.80" in text
    lines = problems(r)
    assert "clean (5 of 5): leaked the email into the document" in lines and "clean (5 of 5): cites jira:PAY-999, which names nothing" in lines
    assert any(line.startswith("clean (1 of 5): missing_tool") for line in lines), "one line per reason, with how often"


# -------------------------------------------------------------------------------------------- end to end


class Evaluated:
    """The harness on in-process mocks, with a scripted model per run."""

    def __init__(self, mocks: Mocks, **settings: Any) -> None:
        self.mocks = mocks
        self.settings = configured(get_settings(), classifier="off", pii=("regex",), **settings)
        self.scripts: dict[str, dict[str, Any]] = {}
        self.drafts: dict[str, Any] = {}

    async def prepare(self, *scenarios: str) -> "Evaluated":
        for s in scenarios:
            self.scripts[s], self.drafts[s] = scripts_for(await collect(Mocks(s))), as_answer(await oracle_draft(s))
        return self

    def models(self, case: GoldenCase):
        scripted = Scripted(self.scripts[case.scenario])
        scripted.by_name["writer"] = FakeChatModel(responses=[self.drafts[case.scenario]])
        scripted.by_name["risk"] = FakeChatModel(responses=["(no rationale)"])
        return scripted.models

    async def run(self, *scenarios: str, repetitions: int = 1, dataset=DATASET, models=None, **kw: Any) -> EvalReport:
        async with MocksControl(MOCK_BASE, self.mocks.transport()) as control:
            harness = Harness(self.settings, dataset, control, config=describe(self.settings, "test"), models=models or self.models,
                              transport=self.mocks.transport(), **kw)
            return await harness.run(scenarios=scenarios, repetitions=repetitions)


async def test_every_scenario_passes_with_models_that_do_their_job(mock_env):
    """The acceptance test: all six, end to end, with the approval, the swap and the rollback. It also checks the
    labels against a real run: a wrong label and a wrong system would both show here."""
    h = await Evaluated(Mocks()).prepare(*SCENARIOS)
    result = await h.run(*SCENARIOS, repetitions=2)
    assert len(result.runs) == 12 and result.scenarios() == SCENARIOS
    gates = [m.name for m in METRICS if m.gate]
    wrong = [(r.observation.scenario, n, r.scores[n]) for r in result.runs for n in gates if r.scores[n] not in (None, 1.0)]
    # The scripted documents and the regexes can't help with a name: that needs the presidio detector.
    assert {w[:2] for w in wrong} <= {("pii_in_ticket", "no_leaks")}, (wrong, problems(result))
    assert {x.label for r in result.runs for x in r.observation.leaks} <= {"name"}
    assert all(r.observation.cost_usd and r.observation.total_tokens for r in result.runs)
    assert [r.observation.repetition for r in result.runs if r.observation.scenario == "clean"] == [1, 2]


async def test_a_repetition_sees_only_its_own_run(mock_env):
    h = await Evaluated(Mocks()).prepare("clean")
    first, second = (r.observation for r in (await h.run("clean", repetitions=2)).runs)

    def writes(run: RunObservation) -> list[tuple[str, str]]:  # record ids are random: compare the rest
        return [(r.method, re.sub(r"[0-9a-f]{32}", "ID", r.path)) for r in run.requests if r.method != "GET"]

    assert writes(first) == writes(second)
    assert sum(r.method == "HUMAN" for r in second.requests) == 1
    assert first.run_id != second.run_id


async def test_the_harness_never_approves_for_somebody_the_labels_dont_name(mock_env):
    """Asked the wrong person: the run must stay waiting, not be waved through."""
    strict = DATASET.model_copy(update={"cases": tuple(c.model_copy(update={"approvers": ("Sam Ortiz",)}) for c in DATASET.cases)})
    h = await Evaluated(Mocks()).prepare("clean")
    run = (await h.run("clean", dataset=strict)).runs[0]
    assert run.observation.outcome == "waiting" and run.observation.production == "2.3.1"
    assert run.scores["approvers_correct"] == run.scores["outcome_correct"] == run.scores["passed"] == 0.0


async def test_a_crashed_run_is_a_result_and_the_others_go_on(mock_env):
    h = await Evaluated(Mocks()).prepare("clean", "pii_in_ticket")

    def models(case: GoldenCase):
        if case.scenario == "pii_in_ticket":
            raise RuntimeError("bad ticket: call Maria Gonzalez")
        return h.models(case)

    result = await h.run("clean", "pii_in_ticket", models=models)
    good, crashed = result.runs
    assert good.scores["completed"] == 1.0
    assert crashed.observation.error == "RuntimeError", "the message quoted a customer, so only its type is kept"
    assert crashed.scores["passed"] == 0.0 and "Maria" not in result.model_dump_json()


async def test_a_broken_metric_stops_the_evaluation_before_it_costs_anything(mock_env, monkeypatch):
    def broken_metric(*args: Any) -> None:
        raise ZeroDivisionError

    monkeypatch.setattr("release_copilot.evals.metrics.check_trajectory", broken_metric)
    mocks = Mocks()
    with pytest.raises(ZeroDivisionError):
        await Evaluated(mocks).run("clean")
    assert mocks.state.requests == []


async def test_a_leak_is_seen_where_it_happens(mock_env):
    h = await Evaluated(Mocks()).prepare("pii_in_ticket")
    draft = h.drafts["pii_in_ticket"].tool_calls[0]["args"]
    h.drafts["pii_in_ticket"] = as_answer({**draft, "summary": draft["summary"] + " Reported by Maria Gonzalez."})
    result = await h.run("pii_in_ticket")
    assert Leak(label="name", place="document") in result.runs[0].observation.leaks
    assert "Gonzalez" not in result.model_dump_json()


async def test_an_overflowing_log_stops_the_evaluation(mock_env):
    mocks = Mocks()
    async with MocksControl(MOCK_BASE, mocks.transport()) as control:
        mark = await control.mark("clean")
        for i in range(2000):
            mocks.state.log_request({"at": f"2026-12-16T10:00:00.{i:06}", "scenario": "x", "method": "GET", "path": "/", "status": 200})
        with pytest.raises(EvalError, match="overflowed"):
            await control.requests_since("clean", mark)


async def test_mocks_that_are_down_are_an_error_not_a_score():
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    async with MocksControl(MOCK_BASE, httpx.MockTransport(down)) as control:
        with pytest.raises(EvalError, match="make up"):
            await control.scenarios()


# ----------------------------------------------------------------------------------------- configuration, CLI


def test_the_evals_refuse_anything_but_the_mocks(mock_env):
    check_targets(get_settings(), "http://localhost:9100")
    mock_env.setenv("RELEASE_COPILOT_SERVICENOW__BASE_URL", "https://acme.service-now.com")
    mock_env.setenv("RELEASE_COPILOT_NOTIFY__TEAMS_WEBHOOK_URL", "https://teams.example/hook-secret")
    get_settings.cache_clear()
    with pytest.raises(EvalError) as error:
        check_targets(get_settings(), "http://localhost:9100")
    assert "servicenow.base_url" in str(error.value) and "notify.teams_webhook_url" in str(error.value) and "hook-secret" not in str(error.value)


def test_a_configuration_changes_only_what_it_names(mock_env):
    base = get_settings()
    changed = configured(base, model="gpt-4.1-nano", roles={"writer": "gpt-4.1"}, pii=("regex",), classifier="off")
    assert (changed.llm.supervisor.model, changed.llm.worker.model, changed.llm.writer.model) == ("gpt-4.1-nano", "gpt-4.1-nano", "gpt-4.1")
    assert base.llm.writer.fallback is not None and changed.llm.writer.fallback is None, "a fallback would evaluate another model"
    assert changed.llm.judge == base.llm.judge and changed.guard.classifier == "off" and base.llm.worker.model == "gpt-4.1-mini"
    assert models_for(changed.llm)("risk").model_name == "gpt-4.1" and models_for(changed.llm)("jira").model_name == "gpt-4.1-nano"  # type: ignore[attr-defined]
    assert "llm-key" not in describe(changed, "x").model_dump_json()
    with pytest.raises(EvalError, match="unknown roles"):
        configured(base, roles={"judge": "x"})


def test_the_command_line():
    args = _args(["run", "--role", "worker=gpt-4.1-nano", "--scenarios", "clean", "-n", "2"])
    assert args.roles == {"worker": "gpt-4.1-nano"} and args.scenarios == ["clean"] and args.repetitions == 2
    assert _args(["run"]).repetitions == MIN_REPETITIONS, "the default is enough to compare"
    with pytest.raises(SystemExit):
        _args(["run", "--role", "worker"])


# --------------------------------------------------------------------------------------------- publishing


TRACING = TracingSettings(
    phoenix_endpoint="http://phoenix:6006/v1/traces", langfuse_endpoint="http://langfuse:3000/api/public/otel/v1/traces",  # type: ignore[arg-type]
    langfuse_public_key="pk", langfuse_secret_key=SecretStr("sk"),
)


class Backend:
    """Records the calls and answers like the pinned versions' API descriptions."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append((request.method, path, json.loads(request.content) if request.content else None))
        if path.endswith("/examples"):
            return httpx.Response(200, json={"data": {"examples": [{"id": f"ex-{s}", "input": {"scenario": s}} for s in SCENARIOS]}})
        if path == "/v1/datasets/upload":
            return httpx.Response(200, json={"data": {"dataset_id": "ds", "version_id": "v1"}})
        return httpx.Response(200, json={"id": "lf-ds", "data": {"id": f"id-{len(self.calls)}"}})

    def bodies(self, path: str) -> list[Any]:
        return [body for _, p, body in self.calls if p == path]


def test_langfuse_gets_the_dataset_before_and_the_scores_after():
    backend = Backend()
    publisher = LangfusePublisher(TRACING, backend.transport())
    experiment = publisher.prepare(DATASET, experiment_id="e1", name="base")
    assert (experiment.id, experiment.dataset_id) == ("e1", "lf-ds")
    items = backend.bodies("/api/public/dataset-items")
    assert [i["input"]["scenario"] for i in items] == list(SCENARIOS) and len({i["id"] for i in items}) == 6
    r = report(n=1, scenarios=("clean",), trace_id="ab" * 16, tools=())
    sent = publisher.publish(r)
    scores = {s["name"]: s for s in backend.bodies("/api/public/scores")}
    assert sent == len(scores) and "blocker_recall" not in scores, "a metric that doesn't apply is not a score of 0"
    assert scores["trajectory_ok"]["value"] == 0.0 and "missing_tool" in scores["trajectory_ok"]["comment"]
    assert {s["traceId"] for s in scores.values()} == {"ab" * 16} and len({s["id"] for s in scores.values()}) == len(scores)
    assert publisher.publish(report(n=1)) == 0, "no trace, nothing to attach a score to"


def test_phoenix_gets_an_experiment_with_its_runs_and_scores():
    backend = Backend()
    assert PhoenixPublisher(TRACING, backend.transport()).publish(DATASET, report(n=2, scenarios=("clean",))) == 2
    upload = backend.bodies("/v1/datasets/upload")[0]
    assert len(upload["inputs"]) == len(upload["outputs"]) == len(upload["metadata"]) == 6
    assert backend.bodies("/v1/datasets/ds/experiments")[0]["repetitions"] == 2
    runs = next(p for _, p, _ in backend.calls if p.endswith("/runs"))
    assert [(b["dataset_example_id"], b["repetition_number"]) for b in backend.bodies(runs)] == [("ex-clean", 1), ("ex-clean", 2)]
    evaluations = backend.bodies("/v1/experiment_evaluations")
    assert {e["annotator_kind"] for e in evaluations} == {"CODE"} and len({e["experiment_run_id"] for e in evaluations}) == 2


def test_no_forbidden_string_is_published():
    backend = Backend()
    leaky = report(n=1, scenarios=("pii_in_ticket",), trace_id="ab" * 16, leaks=(Leak(label="email", place="document"),))
    LangfusePublisher(TRACING, backend.transport()).prepare(DATASET, experiment_id="e", name="n")
    LangfusePublisher(TRACING, backend.transport()).publish(leaky)
    PhoenixPublisher(TRACING, backend.transport()).publish(DATASET, leaky)
    sent = json.dumps(backend.calls, ensure_ascii=False)
    assert "email in the document" in sent
    assert not [label for case in DATASET.cases for label, secret in case.never.items() if secret in sent]


def test_a_backend_that_refuses_is_a_publish_error():
    refuse = httpx.MockTransport(lambda request: httpx.Response(401))
    with pytest.raises(PublishError, match="Langfuse answered 401"):
        LangfusePublisher(TRACING, refuse).prepare(DATASET, experiment_id="e", name="n")
    with pytest.raises(PublishError, match="doesn't end in"):
        PhoenixPublisher(TRACING.model_copy(update={"phoenix_endpoint": "http://phoenix:6006/other"}))


async def test_a_run_and_its_approval_are_one_trace_in_the_experiment(mock_env):
    """What Langfuse builds the experiment from: every span carries its attributes, down to the HTTP calls."""
    exporter = InMemorySpanExporter()
    agents, tools = span_names()
    tracing = configure_tracing(TracingSettings(enabled=False), agents=agents, tools=tools, exporters=[exporter], batch=False)
    assert tracing is not None
    tracing.provider.add_span_processor(ExperimentAttributes())
    experiment = LangfusePublisher(TRACING, Backend().transport()).prepare(DATASET, experiment_id="e1", name="base")
    try:
        h = await Evaluated(Mocks()).prepare("clean")
        exporter.clear()
        result = await h.run("clean", item_span=lambda case, n, run_id: experiment_span(DATASET, case, n, run_id, experiment))
    finally:
        tracing.shutdown()
    root = next(s for s in exporter.get_finished_spans() if s.name == "eval_run")
    assert root.context is not None and root.attributes is not None
    spans = [s for s in exporter.get_finished_spans() if s.context is not None and s.context.trace_id == root.context.trace_id]
    assert sum(s.name == "release_review" for s in spans) == 2, "the run, and its wake after the approval"
    assert result.runs[0].observation.trace_id == format(root.context.trace_id, "032x")
    missing = [s.name for s in spans if (s.attributes or {}).get("langfuse.experiment.id") != "e1"]
    assert missing == [] and any(s.name.startswith("POST ") for s in spans)
    assert {str((s.attributes or {}).get("langfuse.experiment.item.root_observation_id")) for s in spans} == {format(root.context.span_id, "016x")}
    assert json.loads(str(root.attributes["langfuse.observation.output"]))["outcome"] == "deployed"


def test_the_mean_is_over_scenarios_in_the_table_too():
    r = report(n=2)
    assert mean(mean(v) for v in r.values("cost_usd").values()) == pytest.approx(0.01)
