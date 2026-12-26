"""Run and compare evaluations. Needs ``make up`` (the mocks) and a real LLM in .env: every run costs money.

    uv run python -m release_copilot.evals run                                     # every scenario, 5 times each
    uv run python -m release_copilot.evals run --scenarios clean critical_cve -n 1  # a quick look
    uv run python -m release_copilot.evals run --model gpt-4.1 --name big           # every evaluated role
    uv run python -m release_copilot.evals run --role worker=gpt-4.1-nano --name nano-workers
    uv run python -m release_copilot.evals run --pii regex --name regex-only
    uv run python -m release_copilot.evals compare data/evals/base.json data/evals/nano-workers.json
    uv run python -m release_copilot.evals score data/evals/base.json               # new labels or metrics, old runs: free

The judge (O3). ``judge`` and ``calibrate`` call a real LLM too, but not the mocks or the copilot:

    uv run python -m release_copilot.evals label                                    # you score 20 documents, 1 to 5
    uv run python -m release_copilot.evals calibrate                                # can this judge be trusted?
    uv run python -m release_copilot.evals calibrate --saved                        # the same answers, newer labels: free
    uv run python -m release_copilot.evals calibrate --model M --against claude-opus-5-5   # a cheaper judge against Opus
    uv run python -m release_copilot.evals judge data/evals/base.json               # judge a saved report's documents

The gate and online evaluation (O4):

    uv run python -m release_copilot.evals gate data/evals/gate.json --baseline evals-baseline/gate.json  # exit 1: failed
    uv run python -m release_copilot.evals online --hours 24 --rate 0.1 --reference data/evals/online/reference.json
    uv run python -m release_copilot.evals online --saved data/evals/online/W.json --reference R.json  # drift again: free
"""

import argparse
import asyncio
import os
import sys
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

from release_copilot.agents.workers import span_names
from release_copilot.config import LLMSettings, get_settings
from release_copilot.evals.calibration import (
    Calibration,
    CalibrationError,
    calibrate,
    calls_needed,
    current,
    disagreements,
    evaluate,
    label_documents,
    load_documents,
    load_labels,
    load_seeded,
    reference_labels,
    save_labels,
    written_by,
)
from release_copilot.evals.calibration import show as show_calibration
from release_copilot.evals.compare import (
    MIN_REPETITIONS,
    CompareError,
    Comparison,
    compare,
)
from release_copilot.evals.dataset import DatasetError, load_dataset
from release_copilot.evals.deepeval_metrics import DeepEvalMissing, library_scores
from release_copilot.evals.gate import (
    GATE_FILE,
    GateError,
    load_gate_policy,
    run_gate,
    summary,
)
from release_copilot.evals.judge import (
    Judge,
    JudgeInfo,
    Judges,
    family_problem,
    judge_all,
    routed_name,
)
from release_copilot.evals.observe import RunObservation
from release_copilot.evals.online import (
    DriftError,
    DriftPolicy,
    OnlineWindow,
    StateSource,
    checkpoint_state,
    describe_window,
    detect_drift,
    score_payloads,
    score_window,
)
from release_copilot.evals.publish import (
    ExperimentAttributes,
    LangfusePublisher,
    PhoenixPublisher,
    PublishError,
    experiment_span,
)
from release_copilot.evals.report import judged, load, problems, rescore, save, table
from release_copilot.evals.rubrics import BY_NAME, CRITERIA
from release_copilot.evals.runner import (
    EvalError,
    Harness,
    MocksControl,
    check_targets,
    configured,
    describe,
)
from release_copilot.guard.sanitizer import Sanitizer
from release_copilot.llm import UsageTracker, build_chat_model
from release_copilot.llm.factory import PROVIDER_ERRORS
from release_copilot.observability.tracing import configure_tracing
from release_copilot.persistence.postgres import open_persistence

OUT = Path("data/evals")


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m release_copilot.evals", description="Offline evaluation against the mocks.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run scenarios end to end and score them (calls a real LLM)")
    run.add_argument("--scenarios", nargs="+", default=None, help="default: all")
    run.add_argument("-n", "--repetitions", type=int, default=MIN_REPETITIONS)
    run.add_argument("--name", default="base", help="the configuration's name: the report file and the experiment")
    run.add_argument("--model", help="the model for the supervisor, the workers and the writer")
    run.add_argument("--role", action="append", default=[], metavar="ROLE=MODEL", help="one role's model; wins over --model")
    run.add_argument("--pii", nargs="+", choices=("regex", "presidio"), help="the PII detectors")
    run.add_argument("--classifier", choices=("llm", "off"), help="the prompt-injection classifier")
    run.add_argument("--tools", choices=("direct", "mcp"), help="how the workers reach their tools (M2); mcp: in-process servers")
    run.add_argument("--parallel", type=int, default=3, help="scenarios at a time")
    run.add_argument("--mocks", default="http://localhost:9100", help="where the mocks run")
    run.add_argument("--out", type=Path, help="default: data/evals/<name>.json")
    run.add_argument("--no-publish", action="store_true", help="don't send the results to Phoenix and Langfuse")
    run.add_argument("--gate", type=Path, nargs="?", const=GATE_FILE, metavar="POLICY",
                     help="run what the gate checks: its model, detectors, classifier, scenarios and repetitions (default policy: gate.yaml)")
    comparing = commands.add_parser("compare", help="which differences between two reports are real")
    comparing.add_argument("baseline", type=Path)
    comparing.add_argument("candidate", type=Path)
    comparing.add_argument("--out", type=Path, help="also write the comparison as JSON")
    scoring = commands.add_parser("score", help="score a saved report again with the current labels and metrics")
    scoring.add_argument("report", type=Path)
    labelling = commands.add_parser("label", help="score the calibration documents yourself, one by one")
    labelling.add_argument("--redo", nargs="+", default=(), metavar="DOCUMENT", help="score these again, e.g. doc-01 doc-02")
    judging = commands.add_parser("judge", help="judge the documents of a saved report (calls a real LLM)")
    judging.add_argument("report", type=Path)
    judging.add_argument("--deepeval", action="store_true", help="DeepEval's metrics too")
    judging.add_argument("--no-publish", action="store_true", help="don't send the scores to Langfuse")
    calibrating = commands.add_parser("calibrate", help="compare the judge with your labels (calls a real LLM)")
    calibrating.add_argument("--saved", action="store_true", help="use the judge's saved answers: free")
    calibrating.add_argument("--against", metavar="MODEL", help="compare with this model's saved calibration instead of your labels")
    gating = commands.add_parser("gate", help="pass or fail a report against gate.yaml (exit 1: failed, 2: can't decide)")
    gating.add_argument("report", type=Path)
    gating.add_argument("--baseline", type=Path, help="a report of the same configuration to compare with; without it, floors only")
    gating.add_argument("--policy", type=Path, default=GATE_FILE)
    gating.add_argument("--summary", type=Path, help="append the Markdown summary here; default: $GITHUB_STEP_SUMMARY when set")
    online = commands.add_parser("online", help="judge a sample of finished production runs and check drift (calls a real LLM)")
    online.add_argument("--hours", type=float, default=24, help="the window: this many hours before --until")
    online.add_argument("--until", type=datetime.fromisoformat, help="the window's end, ISO 8601 with a time zone; default: now")
    online.add_argument("--rate", type=float, default=0.1, help="the share of runs to judge, 0 to 1")
    online.add_argument("--reference", type=Path, help="a saved window to check drift against")
    online.add_argument("--saved", type=Path, help="don't judge: check this saved window's drift (free)")
    online.add_argument("--out", type=Path, help="default: data/evals/online/<until>.json")
    online.add_argument("--no-publish", action="store_true", help="don't send the scores to Langfuse")
    for command in (judging, calibrating, online):
        command.add_argument("--model", help="the judge; default: the judge role's model")
        command.add_argument("--parallel", type=int, default=4, help="calls at a time")
        command.add_argument("--same-family", action="store_true", help="accept a judge from the writer's model family")
    args = parser.parse_args(argv)
    if args.command == "run" and args.gate is not None:
        chosen = [f"--{n}" for n in ("scenarios", "model", "role", "pii", "classifier") if getattr(args, n)]
        if chosen or args.repetitions != MIN_REPETITIONS:
            parser.error(f"--gate sets the configuration itself: drop {', '.join(chosen) or '-n'}")
        try:
            policy = load_gate_policy(args.gate)
        except GateError as exc:
            parser.error(str(exc))
        args.model, args.pii, args.classifier, args.repetitions = policy.model, policy.pii_detectors, policy.classifier, policy.repetitions
        args.scenarios = list(policy.scenarios) if policy.scenarios is not None else None
    if args.command == "run":
        pairs = [r.partition("=") for r in args.role]
        if not all(role and model for role, _, model in pairs):
            parser.error("--role takes ROLE=MODEL, e.g. worker=gpt-4.1-mini")
        args.roles = {role: model for role, _, model in pairs}
    return args


def _progress(o: RunObservation) -> None:
    cost = "cost unknown" if o.cost_usd is None else f"${o.cost_usd:.4f}"
    print(f"  {o.scenario} #{o.repetition}: {o.error or o.outcome} ({o.latency_s:.0f}s, {cost})", flush=True)


async def _run(args: argparse.Namespace) -> None:
    dataset = load_dataset()
    settings = configured(get_settings(), model=args.model, roles=args.roles, pii=tuple(args.pii) if args.pii else None, classifier=args.classifier,
                          tools=args.tools)
    check_targets(settings, args.mocks)
    config, out = describe(settings, args.name), args.out or OUT / f"{args.name}.json"
    experiment_id = uuid.uuid4().hex[:16]
    agents, tools = span_names()
    tracing = configure_tracing(settings.tracing, env=settings.env, agents=agents, tools=tools,
                                redact=Sanitizer.from_settings(settings.guard).redact, set_global=True)
    publish = tracing is not None and not args.no_publish
    langfuse = experiment = None
    if tracing is not None:
        tracing.provider.add_span_processor(ExperimentAttributes())
    if publish and settings.tracing.langfuse_endpoint is not None:
        try:
            langfuse = LangfusePublisher(settings.tracing)
            experiment = langfuse.prepare(dataset, experiment_id=experiment_id, name=args.name)
        except PublishError as exc:
            langfuse = None
            print(f"not publishing to Langfuse: {exc}")
    print(f"{config.name}: {config.models}, pii {config.pii_detectors}, classifier {config.classifier}, code {config.code}")
    try:
        async with MocksControl(args.mocks) as control:
            harness = Harness(settings, dataset, control, config=config, experiment_id=experiment_id, progress=_progress,
                              item_span=lambda case, n, run_id: experiment_span(dataset, case, n, run_id, experiment))
            report = await harness.run(scenarios=args.scenarios, repetitions=args.repetitions, parallel=args.parallel)
    finally:
        if tracing is not None:
            tracing.shutdown()  # the traces go out first: scores refer to them
    save(report, out)
    print(f"\n{table(report)}")
    for line in problems(report):
        print(f"! {line}")
    print(f"\nreport: {out}")
    if langfuse is not None:
        _publish("Langfuse", partial(langfuse.publish, report), "scores")
    if publish and settings.tracing.phoenix_endpoint is not None:
        _publish("Phoenix", lambda: PhoenixPublisher(settings.tracing).publish(dataset, report), "runs")


def _publish(name: str, send, what: str) -> None:
    try:
        print(f"{name}: {send()} {what}")
    except PublishError as exc:
        print(f"{name}: not published: {exc}")


def _judge_settings(model: str | None) -> LLMSettings:
    """The judge's settings. ``--model`` is one model for every criterion: it replaces ``judge_by_criterion`` too."""
    llm = get_settings().llm
    if model:
        llm = llm.model_copy(update={"judge": llm.judge.model_copy(update={"model": model}), "judge_by_criterion": {}})
    unknown = sorted(set(llm.judge_by_criterion) - set(BY_NAME))
    if unknown:  # before anything is built or spent
        raise EvalError(f"judge_by_criterion names no such criterion: {', '.join(unknown)} (there are {', '.join(BY_NAME)})")
    return llm


def _judge_name(model: str | None) -> str:
    llm = _judge_settings(model)
    return routed_name(llm.judge.model, llm.judge_by_criterion)


def _judge(model: str | None, writers: set[str], *, same_family: bool) -> tuple[Judge, UsageTracker]:
    """The judge role's models, after checking that none grades its own family's work."""
    llm = _judge_settings(model)
    names = sorted({llm.judge.model, *llm.judge_by_criterion.values()})
    found = [p for p in (family_problem(n, w) for n in names for w in sorted(writers)) if p]
    if found and not same_family:
        raise EvalError(f"{'; '.join(found)}. Choose another judge (--model; a claude- model goes to Anthropic, see notes/judge.md) or accept it with --same-family")
    for problem in found:
        print(f"! {problem}: its scores may be too kind")
    usage = UsageTracker()

    def one(name: str) -> Judge:
        settings = llm.model_copy(update={"judge": llm.judge.model_copy(update={"model": name})})
        return Judge(build_chat_model("judge", settings), name=name, callbacks=[usage])

    default = one(llm.judge.model)
    routes = {c: one(m) for c, m in llm.judge_by_criterion.items() if m != llm.judge.model}
    return (Judges(default, routes) if routes else default), usage


def _spent(usage: UsageTracker) -> str:
    cost = usage.total_cost_usd
    return f"{usage.total_tokens} tokens, " + ("cost unknown" if cost is None else f"${cost:.4f}")


async def _judge_report(args: argparse.Namespace) -> None:
    report = load(args.report)
    documents = {r.observation.run_id: r.observation.document for r in report.runs if r.observation.document is not None}
    if not documents:
        raise EvalError("no run in this report has a saved document: it was made before O3, or every run crashed")
    judge, usage = _judge(args.model, {report.config.models["writer"]}, same_family=args.same_family)
    print(f"{judge.name} judges {len(documents)} documents: {len(documents) * len(CRITERIA)} calls")
    library = {}
    if args.deepeval:  # first: if it isn't installed, say so before spending anything
        library = {run_id: await library_scores(judge.model, judge.name, d) for run_id, d in documents.items()}
    done, failed = await judge_all(judge, documents, parallel=args.parallel)
    by_run = {run_id: tuple(done[run_id, c.name] for c in CRITERIA if (run_id, c.name) in done) for run_id in documents}
    report = judged(report, JudgeInfo(model=judge.name), by_run, library)
    save(report, args.report)
    print(f"\n{table(report)}\n")
    for (run_id, _), why in failed.items():
        print(f"! {run_id}: {why}")
    print(f"{_spent(usage)}\nreport: {args.report}")
    tracing = get_settings().tracing
    if tracing.langfuse_endpoint is not None and not args.no_publish:
        _publish("Langfuse", lambda: LangfusePublisher(tracing).publish(report), "scores")


async def _calibrate(args: argparse.Namespace) -> None:
    documents, seeded = load_documents(), load_seeded()
    name = _judge_name(args.model)
    path = OUT / f"calibration-{name.replace('/', '_')}.json"
    if args.against:  # everything is checked before the money is spent
        if args.against == name:
            raise CalibrationError(f"{name} can't be its own reference: it would agree with itself")
        reference = OUT / f"calibration-{args.against.replace('/', '_')}.json"
        if not reference.exists():
            raise CalibrationError(f"{args.against} has no saved calibration: run `evals calibrate --model {args.against}` first")
        labels = reference_labels(Calibration.model_validate_json(reference.read_text(encoding="utf-8")), documents)
    else:
        labels = load_labels()
        labelled = len(current(labels, documents))
        if labelled < len(documents):
            raise CalibrationError(f"{labelled} of {len(documents)} documents have a current label: run `evals label` first")
    if args.saved:
        run = Calibration.model_validate_json(path.read_text(encoding="utf-8"))
    else:
        judge, usage = _judge(args.model, {get_settings().llm.writer.model, written_by()}, same_family=args.same_family)
        print(f"{judge.name}: {calls_needed(len(documents), len(seeded))} calls")
        run = await calibrate(judge, documents, seeded, parallel=args.parallel)
        save(run, path)
        print(f"{_spent(usage)}\nsaved: {path}\n")
    print(show_calibration(evaluate(run, documents, labels, seeded, reference=args.against)))
    for line in disagreements(run, labels, who=args.against or "you"):
        print(f"? {line}")


def _label(redo: Sequence[str] = ()) -> None:
    documents = load_documents()
    labels = label_documents(documents, load_labels(), ask=input, say=print, save=save_labels, redo=redo)
    print(f"\n{len(current(labels, documents))} of {len(documents)} documents labelled")


def _gate(args: argparse.Namespace) -> bool:
    policy = load_gate_policy(args.policy)
    report = load(args.report)
    result = run_gate(report, policy, load(args.baseline) if args.baseline else None)
    text = summary(result, policy, report)
    print(text)
    target = args.summary or (Path(os.environ["GITHUB_STEP_SUMMARY"]) if os.environ.get("GITHUB_STEP_SUMMARY") else None)
    if target is not None:
        with target.open("a", encoding="utf-8") as out:
            out.write(text)
    return result.passed


async def _online(args: argparse.Namespace) -> int:
    """0: no drift; 3: an alert (the scheduler's failure is the page). A missing reference only judges and saves."""
    settings = get_settings()
    if args.saved:
        window = OnlineWindow.model_validate_json(args.saved.read_text(encoding="utf-8"))
    else:
        until = args.until or datetime.now(UTC)
        if until.tzinfo is None:
            raise EvalError("--until needs a time zone, e.g. 2026-12-22T06:00+00:00")
        judge, usage = _judge(args.model, {settings.llm.writer.model}, same_family=args.same_family)
        async with open_persistence(settings) as p:
            source = StateSource(p.runs, checkpoint_state(p.checkpointer))
            window = await score_window(source, judge, JudgeInfo(model=judge.name), since=until - timedelta(hours=args.hours),
                                        until=until, rate=args.rate, parallel=args.parallel)
        out = args.out or OUT / "online" / f"{until:%Y%m%dT%H%M}.json"
        save(window, out)
        print(f"{_spent(usage)}\nsaved: {out}")
        if settings.tracing.langfuse_endpoint is not None and not args.no_publish:
            _publish("Langfuse", partial(_send_scores, LangfusePublisher(settings.tracing), window), "scores")
    print(describe_window(window))
    if args.reference is None:
        return 0
    reference = OnlineWindow.model_validate_json(args.reference.read_text(encoding="utf-8"))
    alerts = detect_drift(reference, window, DriftPolicy())
    for alert in alerts:
        print(f"ALERT {alert.criterion} {alert.kind}: {alert.detail}")
    return 3 if alerts else 0


def _send_scores(publisher: LangfusePublisher, window: OnlineWindow) -> int:
    payloads = score_payloads(window)
    for body in payloads:
        publisher.api.call("POST", "/api/public/scores", json=body)
    return len(payloads)


def show(c: Comparison) -> str:
    lines = [f"{c.candidate} compared to {c.baseline}, {len(c.scenarios)} scenario(s)", "",
             f"{'metric':<20}{c.baseline[:11]:>12}{c.candidate[:11]:>12}{'delta':>11}  {'95% interval':<24}verdict"]
    for name, d in c.metrics.items():
        interval = f"[{d.low:+.4g}, {d.high:+.4g}]"
        lines.append(f"{name:<20}{d.baseline:>12.4g}{d.candidate:>12.4g}{d.delta:>+11.4g}  {interval:<24}{d.verdict}")
    lines += ["", f"With {len(c.metrics)} metrics at 95%, about one in twenty looks different by chance alone: confirm a surprise with a new run."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = _args(argv)
    try:
        if args.command == "run":
            asyncio.run(_run(args))
        elif args.command == "judge":
            asyncio.run(_judge_report(args))
        elif args.command == "calibrate":
            asyncio.run(_calibrate(args))
        elif args.command == "gate":
            try:
                passed = _gate(args)
            except GateError as exc:
                print(f"error: {exc}", file=sys.stderr)
                sys.exit(2)
            sys.exit(0 if passed else 1)
        elif args.command == "online":
            sys.exit(asyncio.run(_online(args)))
        elif args.command == "label":
            _label(args.redo)
        elif args.command == "compare":
            comparison = compare(load(args.baseline), load(args.candidate))
            print(show(comparison))
            if args.out:
                save(comparison, args.out)
        else:
            report = rescore(load(args.report), load_dataset())
            save(report, args.report)
            print(table(report))
            for line in problems(report):
                print(f"! {line}")
    except (EvalError, DatasetError, CompareError, CalibrationError, DeepEvalMissing, DriftError, OSError) as exc:
        sys.exit(f"error: {exc}")
    except PROVIDER_ERRORS as exc:  # a wrong key or model: the type says enough, the message can quote the key
        sys.exit(f"error: the judge's provider refused the call ({type(exc).__name__})")


if __name__ == "__main__":
    main()
