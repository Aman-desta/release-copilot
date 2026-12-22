"""The CI regression gate (O4): one eval report in, pass or fail out, with every reason.

The gate is O2's harness run against a **fixed model** (a dated snapshot, every evaluated role). A fixed model
means that a change in the scores comes from the change under review: the code, a prompt, a policy, the labels.
Not from the provider quietly updating the model, and not from somebody evaluating with a cheaper one.

Two kinds of check, in ``gate.yaml``:

- **Floors** (``at_least`` / ``at_most``): an absolute bar on the mean over scenarios, or on every scenario's own
  mean. They need no baseline, and they catch the big breaks: a PR that breaks citation formatting takes
  ``citation_validity`` from 1.0 to 0.
- **Regressions** (``max_drop``): compared with a baseline report through O2's bootstrap. A check fails only
  when the bootstrap says "regressed" *and* the drop is bigger than ``max_drop``. A gate that fails on noise gets
  switched off; so a drop the noise could explain, or a real one too small to matter, passes.

A check can be ``warn`` instead of ``fail``: the judge's scores (O3) are reported but don't block, because the judge
is not calibrated against people yet.

The gate fails closed: a metric with no scores at all fails its check. A crash already scores 0 (O2); a metric that
is simply absent means something upstream didn't run, and "nothing measured" must not read as "nothing wrong".
"""

from pathlib import Path
from statistics import mean
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from release_copilot.evals.compare import ROUNDING, Comparison, Delta, compare
from release_copilot.evals.metrics import ALL_METRICS
from release_copilot.evals.report import EvalReport
from release_copilot.evals.runner import EVALUATED_ROLES

GATE_FILE = Path(__file__).with_name("gate.yaml")
METRICS = {m.name: m for m in ALL_METRICS}


class GateError(ValueError):
    """The gate can't decide: a broken policy, or a report that isn't the gated configuration. Never a failed check."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Check(_Frozen):
    """One metric's bars. At least one of ``at_least``, ``at_most`` and ``max_drop`` is set."""

    metric: str
    at_least: float | None = None  # the mean must not be below this
    at_most: float | None = None  # the mean must not be above this (costs)
    per_scenario: bool = False  # the bars apply to every scenario's mean instead of the mean over scenarios
    max_drop: float | None = Field(default=None, ge=0)  # vs the baseline, in the metric's own units, in its bad direction
    severity: Literal["fail", "warn"] = "fail"
    why: str = ""  # for people reading gate.yaml and the summary

    @model_validator(mode="after")
    def _meaningful(self) -> "Check":
        if self.metric not in METRICS:
            raise ValueError(f"no metric named {self.metric!r}")
        if self.at_least is None and self.at_most is None and self.max_drop is None:
            raise ValueError(f"{self.metric}: a check needs at_least, at_most or max_drop")
        if self.at_least is not None and self.at_most is not None and self.at_least > self.at_most:
            raise ValueError(f"{self.metric}: at_least is above at_most, nothing can pass")
        return self


class GatePolicy(_Frozen):
    version: int = 1
    model: str  # the fixed model, for every evaluated role: a dated snapshot, never an alias
    pii_detectors: tuple[str, ...] | None = None  # None: whatever the report used
    classifier: Literal["llm", "off"] | None = None
    scenarios: tuple[str, ...] | None = None  # None: every scenario in the golden dataset
    repetitions: int = Field(ge=1)
    checks: tuple[Check, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_check_per_metric(self) -> "GatePolicy":
        names = [c.metric for c in self.checks]
        if len(names) != len(set(names)):
            raise ValueError("one check per metric: put every bar for a metric in one check")
        return self


class CheckResult(_Frozen):
    metric: str
    status: Literal["pass", "fail", "warn"]  # warn: a ``warn`` check whose bars were not met
    reasons: tuple[str, ...] = ()  # why it didn't pass; empty when it passed
    value: float | None = None  # the mean over scenarios; None: no scores
    baseline: float | None = None  # the baseline's mean, when there is a baseline with scores for it
    delta: Delta | None = None  # the bootstrap comparison, when there is one


class GateResult(_Frozen):
    passed: bool  # no check has status "fail"
    checks: tuple[CheckResult, ...]  # in the policy's order
    notes: tuple[str, ...] = ()  # what the reader should know that isn't a failure: no baseline, too few runs


def load_gate_policy(path: Path = GATE_FILE) -> GatePolicy:
    """The policy, checked. Errors name the field, never quote the file's values."""
    try:
        return GatePolicy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError) as exc:
        raise GateError(f"can't read the gate policy {path.name}: {type(exc).__name__}") from exc
    except ValidationError as exc:
        where = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False))
        raise GateError(f"the gate policy {path.name} is invalid: {where}") from exc


def check_report(report: EvalReport, policy: GatePolicy, baseline: EvalReport | None = None) -> tuple[str, ...]:
    """Refuse a report that isn't the gated configuration; return notes about what is allowed but worth saying.

    A report from another model, other scenarios or fewer repetitions would pass or fail for the wrong reason."""
    for which, r in (("report", report), ("baseline", baseline)):
        if r is None:
            continue
        models = {role: r.config.models.get(role) for role in EVALUATED_ROLES}
        wrong = sorted(role for role, model in models.items() if model != policy.model)
        if wrong:
            raise GateError(f"the {which} didn't run the gate's fixed model {policy.model} for: {', '.join(wrong)}")
        if policy.pii_detectors is not None and set(r.config.pii_detectors) != set(policy.pii_detectors):
            raise GateError(f"the {which} used the PII detectors {list(r.config.pii_detectors)}, the gate needs {list(policy.pii_detectors)}")
        if policy.classifier is not None and r.config.classifier != policy.classifier:
            raise GateError(f"the {which} ran the injection classifier {r.config.classifier!r}, the gate needs {policy.classifier!r}")
        if policy.scenarios is not None and set(r.scenarios()) != set(policy.scenarios):
            raise GateError(f"the {which} covers {sorted(r.scenarios())}, the gate needs {sorted(policy.scenarios)}")
        if r.repetitions < policy.repetitions:
            raise GateError(f"the {which} has {r.repetitions} repetitions, the gate needs at least {policy.repetitions}")
    notes = []
    if report.config.code is None or report.config.code.endswith("-dirty"):
        notes.append(f"the report ran on uncommitted code ({report.config.code or 'unknown commit'}): it can't be reproduced")
    if baseline is None:
        notes.append("no baseline: only the floors were checked")
    return tuple(notes)


def mean_over_scenarios(report: EvalReport, metric: str) -> tuple[float | None, dict[str, float]]:
    """The mean of the per-scenario means (every scenario weighs the same, as in ``table`` and ``compare``), and
    each scenario's mean. Scenarios without scores are left out; no scores at all gives ``(None, {})``."""
    by_scenario = {s: mean(v) for s, v in report.values(metric).items() if v}
    return (mean(by_scenario.values()) if by_scenario else None), by_scenario


def evaluate_gate(report: EvalReport, policy: GatePolicy, comparison: Comparison | None) -> GateResult:
    """Every check of ``policy`` on ``report``. ``comparison`` is ``compare(baseline, report)``, or None without a
    baseline. The contract is in tests/test_gate.py (the ``gate`` tests).

    - One ``CheckResult`` per check, in the policy's order. ``value`` is ``mean_over_scenarios``'s mean.
    - **No scores at all** for the metric: one reason, ``"no scores"``, and nothing else is checked. Fail closed.
      A scenario without scores is not a failure: ``None`` means the metric doesn't apply there (blocker recall
      for a release without blockers). The configuration that decides what gets measured is ``check_report``'s job.
    - **Floors.** ``at_least``: the mean (or, with ``per_scenario``, each scenario's mean) must not be below it;
      ``at_most``: must not be above it. Give or take ``ROUNDING``: 0.95 stored as 0.9499999999 is 0.95. One reason
      per broken bar, naming the scenario when ``per_scenario`` (scenarios in sorted order), e.g.
      ``"mean 0.5 is below 0.98"`` or ``"clean: mean 0.5 is below 0.98"``. The words are free; tests look for the
      scenario's name and the numbers.
    - **Regression** (only when ``max_drop`` is set and there is a comparison):
      - the comparison has no ``Delta`` for the metric: reason ``"not in the baseline"``. A bar that can't be
        checked must not pass.
      - verdict ``regressed`` and the drop is bigger than ``max_drop`` (+ ``ROUNDING``): a reason that gives the
        drop. The drop is in the metric's bad direction: ``-delta`` when higher is better, ``delta`` for a cost.
      - verdict ``inconclusive``: not a failure, but a note for the whole gate naming the metric (too few runs to
        tell). ``improved`` and ``no clear difference`` pass.
    - Reasons in this order: the floors (``at_least``, then ``at_most``), then the regression.
    - ``baseline`` and ``delta`` come from the comparison's ``Delta`` when it has one, else None.
    - ``status``: no reasons → ``pass``; reasons → the check's ``severity`` (``fail`` or ``warn``).
    - ``passed``: no check has status ``fail``. ``notes``: the inconclusive notes, in check order.
    """
    checks: list[CheckResult] = []
    notes: list[str] = []

    for check in policy.checks:
        value, by_scenario = mean_over_scenarios(report, check.metric)
        delta = comparison.metrics.get(check.metric) if comparison is not None else None
        reasons: list[str] = []

        baseline = delta.baseline if delta is not None else None

        if value is None:
            reasons.append("no scores")
        else:
            if check.at_least is not None:
                if check.per_scenario:
                    for scenario in sorted(by_scenario):
                        scenario_value = by_scenario[scenario]
                        if scenario_value + ROUNDING < check.at_least:
                            reasons.append(
                                f"{scenario}: mean {scenario_value:.4g} is below {check.at_least}"
                            )
                elif value + ROUNDING < check.at_least:
                    reasons.append(f"mean {value:.4g} is below {check.at_least}")

            if check.at_most is not None:
                if check.per_scenario:
                    for scenario in sorted(by_scenario):
                        scenario_value = by_scenario[scenario]
                        if scenario_value - ROUNDING > check.at_most:
                            reasons.append(
                                f"{scenario}: mean {scenario_value:.4g} is above {check.at_most}"
                            )
                elif value - ROUNDING > check.at_most:
                    reasons.append(f"mean {value:.4g} is above {check.at_most}")

            if check.max_drop is not None and comparison is not None:
                if delta is None:
                    reasons.append("not in the baseline")
                elif delta.verdict == "inconclusive":
                    notes.append(
                        f"{check.metric}: too few runs to tell"
                    )
                elif delta.verdict == "regressed":
                    metric = METRICS[check.metric]
                    bad_drop = -delta.delta if metric.higher_is_better else delta.delta
                    if bad_drop > check.max_drop + ROUNDING:
                        reasons.append(
                            f"drop {bad_drop:.4g} exceeds allowed drop {check.max_drop}"
                        )

        status = "pass"
        if reasons:
            status = check.severity

        checks.append(CheckResult(
            metric=check.metric,
            status=status,
            reasons=tuple(reasons),
            value=value,
            baseline=baseline,
            delta=delta,
        ))

    passed = not any(check.status == "fail" for check in checks)
    return GateResult(passed=passed, checks=tuple(checks), notes=tuple(notes))


def run_gate(report: EvalReport, policy: GatePolicy, baseline: EvalReport | None = None, *, seed: int = 0) -> GateResult:
    """Check the configuration, compare with the baseline (if any), evaluate the checks."""
    notes = check_report(report, policy, baseline)
    comparison = compare(baseline, report, seed=seed) if baseline is not None else None
    result = evaluate_gate(report, policy, comparison)
    return result.model_copy(update={"notes": (*notes, *result.notes)})


_ICON = {"pass": "✅", "fail": "❌", "warn": "⚠️"}


def summary(result: GateResult, policy: GatePolicy, report: EvalReport) -> str:
    """Markdown for the job summary ($GITHUB_STEP_SUMMARY) and the terminal: the verdict first, then every check."""
    failed = [c.metric for c in result.checks if c.status == "fail"]
    head = "## Eval gate: passed" if result.passed else f"## Eval gate: failed ({', '.join(failed)})"
    lines = [head, "", (f"`{report.config.name}` on `{policy.model}`, {len(report.scenarios())} scenario(s) × {report.repetitions}, "
                        f"code `{report.config.code or 'unknown'}`, labels {report.dataset_version}"), ""]
    lines += ["| | metric | mean | baseline | delta (95% interval) | why not |", "|---|---|---|---|---|---|"]
    for c in result.checks:
        value = "–" if c.value is None else f"{c.value:.4g}"
        base = "–" if c.baseline is None else f"{c.baseline:.4g}"
        delta = "–" if c.delta is None else f"{c.delta.delta:+.3g} [{c.delta.low:+.3g}, {c.delta.high:+.3g}] {c.delta.verdict}"
        why = "; ".join(c.reasons).replace("|", "\\|")
        lines.append(f"| {_ICON[c.status]} | {c.metric} | {value} | {base} | {delta} | {why} |")
    if result.notes:
        lines += ["", *(f"- {n}" for n in result.notes)]
    return "\n".join(lines) + "\n"
