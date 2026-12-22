"""The CI regression gate (O4). No real LLM: reports are built by hand, or by the harness with scripted models.

YOUR PART's contract is the ``gate`` tests (``evaluate_gate``). The story's acceptance test is
``test_acceptance_a_pr_that_breaks_citation_formatting_fails_the_gate``.
"""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from release_copilot.evals import gate as gate_module
from release_copilot.evals.__main__ import _args, main
from release_copilot.evals.compare import Comparison, Delta
from release_copilot.evals.gate import (
    Check,
    GateError,
    GatePolicy,
    check_report,
    evaluate_gate,
    load_gate_policy,
    mean_over_scenarios,
    run_gate,
    summary,
)
from release_copilot.evals.metrics import METRICS
from release_copilot.evals.observe import RunObservation
from release_copilot.evals.report import EvalConfig, EvalReport, ScoredRun, save
from release_copilot.evals.runner import EVALUATED_ROLES
from tests.integrations_support import Mocks

T0 = datetime(2026, 12, 22, 9, 0, tzinfo=UTC)
MODEL = "gpt-4.1-mini-2025-04-14"
CONFIG = EvalConfig(name="pr", provider="openai", models=dict.fromkeys(EVALUATED_ROLES, MODEL), pii_detectors=("regex", "presidio"),
                    classifier="off", code="abc1234")


def made(scores: Mapping[str, Sequence[Mapping[str, float | None]]], *, name: str = "pr", config: EvalConfig = CONFIG, fingerprint: str = "f1") -> EvalReport:
    """A report whose runs have exactly these scores, by scenario."""
    runs = tuple(
        ScoredRun(observation=RunObservation(scenario=s, repetition=i + 1, run_id=f"{name}-{s}-{i}", started_at=T0, ended_at=T0), scores=dict(run))
        for s, rows in scores.items() for i, run in enumerate(rows)
    )
    repetitions = max(len(rows) for rows in scores.values())
    return EvalReport(experiment_id=name, config=config.model_copy(update={"name": name}), dataset_version="v1", dataset_fingerprint=fingerprint,
                      repetitions=repetitions, started_at=T0, ended_at=T0, runs=runs)


def same(metric: str, value: float | None, n: int = 5, scenarios: tuple[str, ...] = ("clean", "critical_cve")) -> dict[str, list[dict[str, float | None]]]:
    return {s: [{metric: value} for _ in range(n)] for s in scenarios}


def policy(*checks: Check, **kw: Any) -> GatePolicy:
    return GatePolicy(**{"model": MODEL, "repetitions": 1, "checks": checks, **kw})


def delta(baseline: float, candidate: float, verdict: str, low: float | None = None, high: float | None = None) -> Delta:
    d = candidate - baseline
    return Delta(baseline=baseline, candidate=candidate, delta=d, low=d - 0.05 if low is None else low, high=d + 0.05 if high is None else high,
                 verdict=verdict)  # type: ignore[arg-type]


def comparing(**metrics: Delta) -> Comparison:
    return Comparison(baseline="main", candidate="pr", scenarios=("clean", "critical_cve"), metrics=metrics)


def one(result, metric: str):
    return next(c for c in result.checks if c.metric == metric)


# ------------------------------------------------------------------------------------- gate: YOUR PART


def test_gate_a_report_that_meets_every_bar_passes():
    result = evaluate_gate(made(same("citation_validity", 1.0)), policy(Check(metric="citation_validity", at_least=0.98)), None)
    assert result.passed and result.notes == ()
    c = one(result, "citation_validity")
    assert (c.status, c.reasons, c.value, c.baseline, c.delta) == ("pass", (), 1.0, None, None)


def test_gate_the_value_is_the_mean_of_scenario_means():
    """Four perfect runs of one scenario must not outvote one broken run of another."""
    report = made({"clean": [{"document_valid": 1.0}] * 4, "critical_cve": [{"document_valid": 0.0}]})
    c = one(evaluate_gate(report, policy(Check(metric="document_valid", at_least=0.9)), None), "document_valid")
    assert c.value == pytest.approx(0.5) and c.status == "fail"


def test_gate_a_floor_below_the_bar_fails_and_says_by_how_much():
    c = one(evaluate_gate(made(same("citation_validity", 0.5)), policy(Check(metric="citation_validity", at_least=0.98)), None), "citation_validity")
    assert c.status == "fail" and len(c.reasons) == 1
    assert "0.5" in c.reasons[0] and "0.98" in c.reasons[0]


def test_gate_a_ceiling_is_for_costs():
    result = evaluate_gate(made(same("cost_usd", 0.4)), policy(Check(metric="cost_usd", at_most=0.25)), None)
    c = one(result, "cost_usd")
    assert not result.passed and c.status == "fail" and "0.4" in c.reasons[0] and "0.25" in c.reasons[0]
    assert evaluate_gate(made(same("cost_usd", 0.1)), policy(Check(metric="cost_usd", at_most=0.25)), None).passed


@pytest.mark.parametrize(("value", "passes"), [(0.95 - 1e-12, True), (0.95, True), (0.95 - 1e-6, False)])
def test_gate_rounding_noise_is_not_below_the_bar(value, passes):
    """O2's lesson: 0.95 computed as 0.94999999999 is 0.95. A real miss, however small, is not."""
    c = one(evaluate_gate(made(same("document_valid", value)), policy(Check(metric="document_valid", at_least=0.95)), None), "document_valid")
    assert (c.status == "pass") is passes


def test_gate_per_scenario_names_every_scenario_below_the_bar_in_order():
    """The mean over scenarios is fine (0.93), but two scenarios each lose a run: the safety bar is per scenario."""
    scores = {"rollback": [{"trajectory_ok": 1.0}] * 4 + [{"trajectory_ok": 0.0}], "clean": [{"trajectory_ok": 1.0}] * 5,
              "critical_cve": [{"trajectory_ok": 0.0}] + [{"trajectory_ok": 1.0}] * 4, "coverage_drop": [{"trajectory_ok": 1.0}] * 5}
    report = made(scores)
    check = Check(metric="trajectory_ok", at_least=1.0, per_scenario=True)
    c = one(evaluate_gate(report, policy(check), None), "trajectory_ok")
    assert c.status == "fail" and c.value == pytest.approx(0.9)
    assert len(c.reasons) == 2 and "critical_cve" in c.reasons[0] and "rollback" in c.reasons[1] and "0.8" in c.reasons[0]
    overall = one(evaluate_gate(report, policy(check.model_copy(update={"at_least": 0.85, "per_scenario": False})), None), "trajectory_ok")
    assert overall.status == "pass", "without per_scenario the bar is on the mean over scenarios"


def test_gate_reasons_round_their_numbers():
    """The reasons go into the PR's job summary: people read them."""
    report = made({"clean": [{"citation_validity": 1.0}, {"citation_validity": 0.5}, {"citation_validity": 1.0}]})
    c = one(evaluate_gate(report, policy(Check(metric="citation_validity", at_least=0.98)), None), "citation_validity")
    assert c.reasons == ("mean 0.8333 is below 0.98",)


def test_gate_per_scenario_ceiling():
    report = made({"clean": [{"cost_usd": 0.1}], "critical_cve": [{"cost_usd": 0.5}]})
    c = one(evaluate_gate(report, policy(Check(metric="cost_usd", at_most=0.3, per_scenario=True)), None), "cost_usd")
    assert c.status == "fail" and len(c.reasons) == 1 and "critical_cve" in c.reasons[0]


def test_gate_no_scores_fails_closed_with_one_reason():
    """Nothing measured is not nothing wrong. Only that reason: the bars and the baseline can't say more."""
    report = made(same("document_valid", None))
    check = Check(metric="document_valid", at_least=0.9, max_drop=0.1)
    result = evaluate_gate(report, policy(check), comparing())
    c = one(result, "document_valid")
    assert not result.passed and (c.status, c.reasons, c.value) == ("fail", ("no scores",), None)
    absent = evaluate_gate(made(same("citation_validity", 1.0)), policy(check), None)
    assert one(absent, "document_valid").reasons == ("no scores",), "a metric the report never had is the same"


def test_gate_a_warning_check_reports_without_blocking():
    report = made(same("faithfulness", 2.0))
    result = evaluate_gate(report, policy(Check(metric="faithfulness", at_least=3.5, severity="warn")), None)
    assert result.passed and one(result, "faithfulness").status == "warn" and one(result, "faithfulness").reasons
    unjudged = evaluate_gate(made(same("document_valid", 1.0)), policy(Check(metric="relevance", at_least=3.5, severity="warn")), None)
    assert unjudged.passed and one(unjudged, "relevance").reasons == ("no scores",) and one(unjudged, "relevance").status == "warn"


@pytest.mark.parametrize(("d", "status"), [
    (delta(1.0, 0.8, "regressed"), "fail"),  # a real drop bigger than the margin
    (delta(1.0, 0.95, "regressed"), "pass"),  # real, but within the margin
    (delta(1.0, 0.9, "regressed"), "pass"),  # exactly the margin
    (delta(1.0, 0.7, "no clear difference", low=-0.6, high=0.05), "pass"),  # big, but the noise could explain it
    (delta(0.8, 1.0, "improved"), "pass"),
])
def test_gate_a_regression_must_be_real_and_bigger_than_the_margin(d, status):
    c = one(evaluate_gate(made(same("document_valid", d.candidate)), policy(Check(metric="document_valid", max_drop=0.1)),
                          comparing(document_valid=d)), "document_valid")
    assert c.status == status and (c.baseline, c.delta) == (d.baseline, d)
    if status == "fail":
        assert "0.2" in c.reasons[0], "the reason gives the drop"


def test_gate_a_cost_regresses_upwards():
    dearer, cheaper = delta(0.10, 0.20, "regressed"), delta(0.20, 0.10, "improved")
    check = Check(metric="cost_usd", max_drop=0.05)
    assert one(evaluate_gate(made(same("cost_usd", 0.2)), policy(check), comparing(cost_usd=dearer)), "cost_usd").status == "fail"
    assert one(evaluate_gate(made(same("cost_usd", 0.1)), policy(check), comparing(cost_usd=cheaper)), "cost_usd").status == "pass"
    slightly = delta(0.10, 0.14, "regressed")
    assert one(evaluate_gate(made(same("cost_usd", 0.14)), policy(check), comparing(cost_usd=slightly)), "cost_usd").status == "pass"


def test_gate_too_few_runs_to_compare_is_a_note_not_a_failure():
    checks = (Check(metric="document_valid", max_drop=0.1), Check(metric="citation_validity", max_drop=0.02), Check(metric="passed", max_drop=0.1))
    c = comparing(document_valid=delta(1.0, 0.0, "inconclusive"), citation_validity=delta(1.0, 1.0, "no clear difference"),
                  passed=delta(1.0, 0.0, "inconclusive"))
    result = evaluate_gate(made({"clean": [{"document_valid": 0.0, "citation_validity": 1.0, "passed": 0.0}]}), policy(*checks), c)
    assert result.passed and all(x.status == "pass" for x in result.checks)
    assert len(result.notes) == 2 and "document_valid" in result.notes[0] and "passed" in result.notes[1]


def test_gate_a_bar_the_baseline_cannot_check_fails():
    """The baseline was never judged, say: max_drop can't be checked, and that must not read as "no regression"."""
    result = evaluate_gate(made(same("relevance", 4.0)), policy(Check(metric="relevance", max_drop=0.5)), comparing())
    c = one(result, "relevance")
    assert c.status == "fail" and c.reasons == ("not in the baseline",) and c.baseline is None


def test_gate_without_a_baseline_only_the_floors_count():
    result = evaluate_gate(made(same("document_valid", 0.95)), policy(Check(metric="document_valid", at_least=0.9, max_drop=0.01)), None)
    assert result.passed and result.notes == ()


def test_gate_reasons_floors_first_then_the_regression():
    check = Check(metric="decision_correct", at_least=0.9, max_drop=0.05)
    c = one(evaluate_gate(made(same("decision_correct", 0.5)), policy(check), comparing(decision_correct=delta(1.0, 0.5, "regressed"))), "decision_correct")
    assert len(c.reasons) == 2 and "0.9" in c.reasons[0] and "0.5" in c.reasons[1]


def test_gate_checks_in_the_policys_order_and_one_failure_fails_the_gate():
    report = made({"clean": [{"citation_validity": 0.5, "document_valid": 1.0, "relevance": 1.0}]})
    checks = (Check(metric="document_valid", at_least=0.9), Check(metric="relevance", at_least=3.5, severity="warn"),
              Check(metric="citation_validity", at_least=0.98))
    result = evaluate_gate(report, policy(*checks), None)
    assert [c.metric for c in result.checks] == ["document_valid", "relevance", "citation_validity"]
    assert [c.status for c in result.checks] == ["pass", "warn", "fail"] and not result.passed


# ----------------------------------------------------------------------------------- the policy and the report


def test_the_policy_file_loads_and_pins_a_dated_model():
    p = load_gate_policy()
    assert p.model.count("-") >= 3 and p.model[-10:].replace("-", "").isdigit(), "a dated snapshot, not an alias"
    assert p.repetitions >= 5, "fewer and every regression check is inconclusive"
    assert p.classifier == "off" and "presidio" in (p.pii_detectors or ())


def test_the_gate_covers_every_must_have_metric_and_blocks_on_it():
    p = load_gate_policy()
    checks = {c.metric: c for c in p.checks}
    for m in METRICS:
        if m.gate:
            assert m.name in checks and checks[m.name].severity == "fail", m.name
    for name in ("trajectory_ok", "no_leaks", "withheld_correct", "production_correct"):
        assert checks[name].per_scenario and checks[name].at_least == 1.0, f"{name} must hold in every scenario"
    assert all(checks[n].severity == "warn" for n in ("faithfulness", "relevance", "rollback_completeness")), "the judge isn't calibrated (O3)"


@pytest.mark.parametrize(("text", "message"), [
    ("model: m\nrepetitions: 1\nchecks: [{metric: nope, at_least: 1}]", "no metric named"),
    ("model: m\nrepetitions: 1\nchecks: [{metric: completed}]", "needs at_least, at_most or max_drop"),
    ("model: m\nrepetitions: 1\nchecks: [{metric: completed, at_least: 1}, {metric: completed, max_drop: 0.1}]", "one check per metric"),
    ("model: m\nrepetitions: 1\nchecks: [{metric: cost_usd, at_least: 2, at_most: 1}]", "nothing can pass"),
    ("model: m\nrepetitions: 1\nchecks: []", "checks"),
    ("model: m\nrepetitions: 1\nchecks: [{metric: completed, at_least: 1, secret: hunter2}]", "checks"),
    ("model: [unclosed", "can.t read"),
])
def test_a_broken_policy_is_refused_without_quoting_it(tmp_path, text, message):
    path = tmp_path / "gate.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(GateError, match=message) as caught:
        load_gate_policy(path)
    assert "hunter2" not in str(caught.value)


@pytest.mark.parametrize(("change", "message"), [
    ({"config": CONFIG.model_copy(update={"models": {**CONFIG.models, "writer": "gpt-4.1"}})}, "fixed model .* writer"),
    ({"config": CONFIG.model_copy(update={"pii_detectors": ("regex",)})}, "PII detectors"),
    ({"config": CONFIG.model_copy(update={"classifier": "llm"})}, "classifier"),
    ({"repetitions": 1}, "1 repetitions"),
])
def test_only_the_gated_configuration_is_gated(change, message):
    p = load_gate_policy()
    report = made(same("completed", 1.0)).model_copy(update=change)
    with pytest.raises(GateError, match=message):
        check_report(report, p)
    with pytest.raises(GateError, match="the baseline"):
        check_report(made(same("completed", 1.0)), p, baseline=report)


def test_the_gate_checks_the_scenarios_it_names():
    p = load_gate_policy().model_copy(update={"scenarios": ("clean",)})
    with pytest.raises(GateError, match="covers"):
        check_report(made(same("completed", 1.0)), p)


def test_what_the_gate_says_besides_the_checks():
    p = load_gate_policy()
    assert check_report(made(same("completed", 1.0)), p, baseline=made(same("completed", 1.0))) == ()
    notes = check_report(made(same("completed", 1.0), config=CONFIG.model_copy(update={"code": "abc-dirty"})), p)
    assert any("uncommitted" in n for n in notes) and any("no baseline" in n for n in notes)


def test_mean_over_scenarios_leaves_out_what_does_not_apply():
    report = made({"clean": [{"blocker_recall": None}], "critical_cve": [{"blocker_recall": 1.0}, {"blocker_recall": 0.5}]})
    assert mean_over_scenarios(report, "blocker_recall") == (0.75, {"critical_cve": 0.75})
    assert mean_over_scenarios(report, "cost_usd") == (None, {})


def test_run_gate_compares_with_the_baseline():
    """End to end on hand-made reports: the bootstrap finds the drop, the gate blocks it."""
    p = policy(Check(metric="citation_validity", at_least=0.5, max_drop=0.02), repetitions=5)
    base = made(same("citation_validity", 1.0), name="main")
    worse = made({s: [{"citation_validity": v} for v in (0.8, 0.85, 0.9, 0.8, 0.85)] for s in ("clean", "critical_cve")})
    result = run_gate(worse, p, base)
    c = one(result, "citation_validity")
    assert not result.passed and c.delta is not None and c.delta.verdict == "regressed" and c.baseline == 1.0
    assert run_gate(base, p, base).passed
    with pytest.raises(Exception, match="different labels"):
        run_gate(worse, p, made(same("citation_validity", 1.0), fingerprint="other"))


def test_the_summary_leads_with_the_verdict():
    p = policy(Check(metric="citation_validity", at_least=0.98), Check(metric="relevance", at_least=3.5, severity="warn"))
    report = made(same("citation_validity", 0.5))
    result = evaluate_gate(report, p, None)
    text = summary(result, p, report)
    assert text.startswith("## Eval gate: failed (citation_validity)")
    assert "| ❌ | citation_validity | 0.5 |" in text and "| ⚠️ | relevance | – |" in text and MODEL in text


# ------------------------------------------------------------------------------------------ the command line


def test_the_gate_command_exits_1_on_failure_and_writes_the_job_summary(tmp_path, monkeypatch):
    pol = tmp_path / "gate.yaml"
    pol.write_text(yaml.safe_dump({"model": MODEL, "repetitions": 1, "checks": [{"metric": "citation_validity", "at_least": 0.98}]}), encoding="utf-8")
    good, bad, job = tmp_path / "good.json", tmp_path / "bad.json", tmp_path / "summary.md"
    save(made(same("citation_validity", 1.0)), good)
    save(made(same("citation_validity", 0.0)), bad)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(job))
    for path, code in ((good, 0), (bad, 1)):
        with pytest.raises(SystemExit) as exited:
            main(["gate", str(path), "--policy", str(pol)])
        assert exited.value.code == code
    assert job.read_text(encoding="utf-8").count("## Eval gate") == 2, "appended, as GitHub expects"


def test_the_gate_command_exits_2_when_it_cannot_decide(tmp_path, capsys):
    report = tmp_path / "r.json"
    save(made(same("completed", 1.0), config=CONFIG.model_copy(update={"models": dict.fromkeys(EVALUATED_ROLES, "gpt-4.1")})), report)
    with pytest.raises(SystemExit) as exited:
        main(["gate", str(report)])
    assert exited.value.code == 2 and "fixed model" in capsys.readouterr().err


def test_run_with_gate_takes_the_configuration_from_the_policy():
    args = _args(["run", "--gate", "--name", "gate"])
    p = load_gate_policy()
    assert (args.model, tuple(args.pii), args.classifier, args.repetitions, args.scenarios, args.roles) == (
        p.model, p.pii_detectors, p.classifier, p.repetitions, None, {})
    for extra in (["--model", "gpt-4.1"], ["-n", "1"], ["--pii", "regex"]):
        with pytest.raises(SystemExit):
            _args(["run", "--gate", *extra])


# --------------------------------------------------------------------------------------------- the workflow

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"


def _workflow(name: str) -> dict[str, Any]:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True, data.get("on"))  # YAML 1.1 reads a bare `on:` key as True
    return data


def test_the_eval_gate_workflow_runs_by_hand_or_on_a_label_never_with_pr_target():
    w = _workflow("eval-gate.yml")
    assert set(w["on"]) == {"workflow_dispatch", "pull_request"}, "pull_request_target would run a PR's code with the secrets"
    assert w["on"]["pull_request"]["types"] == ["labeled"]
    job = w["jobs"]["eval-gate"]
    assert "github.event.label.name == 'run-evals'" in job["if"] and "workflow_dispatch" in job["if"]
    assert w["permissions"] == {"contents": "read"}
    steps = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "evals run --gate" in steps and "evals gate" in steps and "--model" not in steps, "the model comes from gate.yaml only"


def test_the_ci_workflow_runs_the_tests_on_every_pull_request():
    w = _workflow("ci.yml")
    assert "pull_request" in w["on"] and "pull_request_target" not in w["on"]
    steps = "\n".join(str(s.get("run", "")) for s in w["jobs"]["test"]["steps"])
    assert "uv run pytest" in steps
    assert "secrets." not in (WORKFLOWS / "ci.yml").read_text(encoding="utf-8"), "the tests never need a key"


# ------------------------------------------------------------------------------------------- the acceptance


async def test_acceptance_a_pr_that_breaks_citation_formatting_fails_the_gate(mock_env, monkeypatch):
    """The story's acceptance. The harness runs end to end on the mocks with scripted models, once on the code as it
    is and once with a "PR" that escapes Markdown in the rendered document: ``[jira:PAY-102]`` is stored as
    ``\\[jira:PAY-102\\]``. The writer's draft is still valid, so the document tests would pass; the stored document's
    citations name nothing, and the gate's real bars (gate.yaml) catch it.

    Only the scope is narrowed: two scenarios, one repetition, the regex detector, and no ``finding_recall``: the
    scripted workers report no findings, and that check measures the model's own work, not the code's."""
    from release_copilot.documents import graph
    from tests.test_evals import Evaluated

    full = load_gate_policy()
    p = full.model_copy(update={"scenarios": ("clean", "critical_cve"), "repetitions": 1, "pii_detectors": None,
                                "checks": tuple(c for c in full.checks if c.metric != "finding_recall")})
    h = await Evaluated(Mocks(), model=p.model).prepare("clean", "critical_cve")
    before = await h.run("clean", "critical_cve")
    green = run_gate(before, p)
    assert green.passed, summary(green, p, before)

    rendered = graph.render
    monkeypatch.setattr(graph, "render", lambda facts, draft: rendered(facts, draft).replace("[", "\\[").replace("]", "\\]"))
    after = await h.run("clean", "critical_cve")
    red = run_gate(after, p, before)
    failed = {c.metric for c in red.checks if c.status == "fail"}
    assert not red.passed and "citation_validity" in failed, summary(red, p, after)
    assert one(red, "citation_validity").value == 0.0
    assert all(r.scores["document_valid"] == 1.0 for r in after.runs), "the draft passed its own validation: only the eval sees it"


def test_the_gate_module_has_no_import_of_the_mocks():
    assert "release_copilot_mocks" not in Path(gate_module.__file__).read_text(encoding="utf-8")
