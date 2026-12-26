"""Review one release from the command line, traced (O1). The services come from settings (.env).

    uv run python -m release_copilot.review --scenario clean
    uv run python -m release_copilot.review --service payments-api --version 2.4.0 --previous 2.3.1
    uv run python -m release_copilot.review --scenario critical_cve --document   # A4: also write the release document
    uv run python -m release_copilot.review --durable --document                 # P1: checkpointed in Postgres, audited
    uv run python -m release_copilot.review --durable --rerun                    # P1: a new attempt of a finished release
    uv run python -m release_copilot.review --history                            # P1: the latest run's checkpoints
    uv run python -m release_copilot.review --replay <checkpoint_id> --document  # P1: re-run from a checkpoint
    uv run python -m release_copilot.review --durable --document --change        # A6: also raise the change request
    uv run python -m release_copilot.review --durable --document --change --approvals   # A7: ask, then wait for approval
    uv run python -m release_copilot.review --wake                               # A7: the SLA timer's wake (a cron runs it)
    uv run python -m release_copilot.review --durable --document --change --approvals --deploy --scenario failed_deploy  # A8
    uv run python -m release_copilot.memory bootstrap                            # P2: learn from past failed changes
    uv run python -m release_copilot.review --durable --document --change --approvals --deploy --memory  # P2: cite them
    uv run python -m release_copilot.knowledge ingest                            # P3: embed knowledge/
    uv run python -m release_copilot.review --durable --document --knowledge     # P3: cite the policy sections
    uv run python -m release_copilot.review --scenario prompt_injection --document  # G1: PAY-109's text is withheld

With the mocks running (``make up``) and the tracing backends (``make obs-up``), it prints the trace id: the same
trace in Phoenix and Langfuse. ``--scenario`` sends ``X-Mock-Scenario`` with every request (refused in production).
This is a developer entry point; the API service (S1) and the event trigger (S2) come later.
"""

import argparse
import asyncio
import uuid

from release_copilot.agents.supervisor import (
    SupervisorRun,
    build_supervisor,
    run_supervisor,
)
from release_copilot.agents.workers import span_names
from release_copilot.config import Settings, get_settings
from release_copilot.documents.store import PostgresDocumentStore
from release_copilot.evidence.model import ReleaseIdentity
from release_copilot.guard.injection import injection_classifier
from release_copilot.guard.sanitizer import Sanitizer
from release_copilot.llm import get_embeddings
from release_copilot.mcp_client import open_tools
from release_copilot.observability.tracing import configure_tracing
from release_copilot.persistence.durable import run_release, wake_release
from release_copilot.persistence.history import checkpoints, replay
from release_copilot.persistence.postgres import open_persistence
from release_copilot.risk.policy import load_policy
from release_copilot.tools.toolbox import Toolbox


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m release_copilot.review", description="Review one release, traced.")
    parser.add_argument("--service", default="payments-api")
    parser.add_argument("--version", default="2.4.0")
    parser.add_argument("--previous", default="2.3.1", help="the version production runs now")
    parser.add_argument("--scenario", default=None, help="mock scenario (evals and demos only)")
    parser.add_argument("--run-id", default=None, help="default: a new random id")
    parser.add_argument("--document", action="store_true", help="also write, store (Postgres) and publish the release document")
    parser.add_argument("--durable", action="store_true", help="checkpoint in Postgres, record the run and audit its writes (P1)")
    parser.add_argument("--rerun", action="store_true", help="with --durable: start a new attempt even if the release finished")
    parser.add_argument("--history", action="store_true", help="list the latest run's checkpoints and exit")
    parser.add_argument("--replay", metavar="CHECKPOINT_ID", help="re-run the latest run from this checkpoint (durable)")
    parser.add_argument("--change", action="store_true", help="with --document: raise the ServiceNow change request, link it from Jira (A6)")
    parser.add_argument("--approvals", action="store_true", help="with --change: ask the tier's approvers and wait for them (A7)")
    parser.add_argument("--deploy", action="store_true", help="with --approvals: once approved, swap, watch and roll back on a breach (A8)")
    parser.add_argument("--memory", action="store_true", help="with --durable: recall lessons for the risk and the rollback plan, learn from a failed deployment (P2)")
    parser.add_argument("--knowledge", action="store_true", help="with --durable: the risk rationale and the writer retrieve and cite policy and template sections (P3)")
    parser.add_argument("--wake", action="store_true", help="wake the release's waiting run (the SLA timer): it re-reads the approvals. Add --deploy and --memory if the run was started with them")
    args = parser.parse_args()
    if args.change and not args.document:
        parser.error("--change needs --document: the change request's plans come from the release document")
    if args.approvals and not args.change:
        parser.error("--approvals needs --change: the approvers approve the change request")
    if args.approvals and not args.durable:
        parser.error("--approvals needs --durable: a run that waits for people has to be checkpointed")
    if args.deploy and not args.approvals:
        parser.error("--deploy needs --approvals: only an approved change is deployed")
    if args.memory and not args.durable:
        parser.error("--memory needs --durable: the lessons live in Postgres")
    if args.knowledge and not args.durable:
        parser.error("--knowledge needs --durable: the knowledge base lives in Postgres")
    if args.wake:
        args.durable = args.document = args.change = args.approvals = True  # the graph the waiting run was built with
    return args


async def main() -> None:
    args = _args()
    settings = get_settings()
    agents, tools = span_names()
    # G1: trace content goes through the same PII detectors as the data itself (a second layer: tools and evidence
    # are already sanitized where the data enters).
    redact = Sanitizer.from_settings(settings.guard).redact
    tracing = configure_tracing(settings.tracing, env=settings.env, agents=agents, tools=tools, redact=redact, set_global=True)
    identity = ReleaseIdentity(service=args.service, version=args.version, previous_version=args.previous)
    run_id = args.run_id or f"run-{uuid.uuid4().hex[:12]}"
    try:
        if args.durable or args.history or args.replay:
            result = await _durable(args, settings, identity)
            if result is None:
                return
            run_id = result.assessment.run.run_id
        else:
            async with Toolbox.from_settings(settings, classifier=injection_classifier(settings.guard)) as box, open_tools(settings, box) as tools:
                store = PostgresDocumentStore(settings.database_conninfo(), settings.db_schema) if args.document else None
                graph = build_supervisor(box, documents=store, change_policy=load_policy(), change_requests=args.change, tools=tools)
                result = await run_supervisor(graph, identity, run_id=run_id, scenario=args.scenario)
    finally:
        if tracing is not None:
            tracing.shutdown()  # flushes the last spans before the process exits

    a = result.assessment
    print(f"run {run_id}: coverage {a.coverage.status}, {len(a.findings)} findings, {len(a.all_gaps())} gaps")
    for f in a.findings:
        print(f"  [{f.finding.severity}] {f.worker}: {f.finding.title}{'' if f.verified else '  (unverified)'}")
    for w in a.evidence.withheld:
        print(f"  withheld {w.subject} {w.field}: suspected prompt injection (score {w.score:.2f}, {w.classifier}; {', '.join(w.signals) or 'no signals'})")
    if (risk := result.risk) is not None:
        print(f"risk: {risk.decision}, tier {risk.tier} (score {risk.score}); rationale by {risk.rationale_source}")
        for b in risk.blockers:
            print(f"  blocker {b.rule_id}: {', '.join(b.evidence_ids)}")
        for section in risk.policy_sections:
            print(f"  policy [{section.id}] {section.heading}")
    if (doc := result.document) is not None:
        version = f" v{doc.record.version}" if doc.record else ""
        print(f"document: {doc.status}{version} after {doc.writer_calls} writer call(s)" + (f", draft {doc.release.url}" if doc.release else ""))
        for issue in doc.report.issues if doc.report else ():
            print(f"  [{issue.kind}] {issue.section}: {issue.detail}")
        for gap in doc.gaps:
            print(f"  gap {gap.error_type}: {gap.message}")
    if (change := result.change) is not None:
        fields = f" ({', '.join(change.updated_fields)})" if change.updated_fields else ""
        print(f"change request: {change.status}{fields}: {change.reason}")
        if change.commented:
            print(f"  linked from {', '.join(change.commented)}")
        for gap in change.gaps:
            print(f"  gap {gap.error_type}: {gap.message}")
    if (approval := result.approval) is not None:
        print(f"approval: {approval.status}{' (escalated)' if approval.escalated else ''}: {approval.reason}")
        for comment in approval.decision.comments if approval.decision else ():
            print(f"  {comment}")
        for gap in approval.gaps:
            print(f"  gap {gap.error_type}: {gap.message}")
    elif (waiting := result.waiting) is not None:
        print(f"waiting for approval of {waiting['change']}: {', '.join(waiting['pending'])} (due {waiting['due_at']})")
        print("  the process can exit: an approval in ServiceNow wakes the run (webhook), or --wake")
    if (deploy := result.deploy) is not None:
        print(f"deploy: {deploy.status}: {deploy.reason}")
        for check in deploy.checks if deploy.status in ("breached", "rolled_back", "rollback_failed", "unverified") else ():
            print(f"  {check.at:%H:%M:%S} {check.verdict}: {'; '.join(check.reasons) or 'ok'}")
        for gap in deploy.gaps:
            print(f"  gap {gap.error_type}: {gap.message}")
    if (recalled := result.memory) is not None:
        print(f"memory: {len(recalled.lessons)} lesson(s) recalled")
        for r in recalled.lessons:
            print(f"  [{r.id}] {r.lesson.summary} (similarity {r.similarity:.2f}, weight {r.weight:.2f})")
        for gap in recalled.gaps:
            print(f"  gap {gap.error_type}: {gap.message}")
    if (learned := result.learned) is not None:
        print(f"learned: {learned.status}: {learned.reason}")
    print(f"usage: {result.usage['total_tokens']} tokens, ${result.usage['total_cost_usd']}")
    if result.trace_id is None:
        print("tracing is off (RELEASE_COPILOT_TRACING__ENABLED=true to turn it on)")
        return
    print(f"trace {result.trace_id}")
    if settings.tracing.phoenix_endpoint is not None:
        print("  Phoenix:  http://localhost:6006  (project release-copilot; search the trace id)")
    if settings.tracing.langfuse_endpoint is not None:
        print(f"  Langfuse: http://localhost:3000/project/release-copilot/traces/{result.trace_id}")


async def _durable(args: argparse.Namespace, settings: Settings, identity: ReleaseIdentity) -> SupervisorRun | None:
    """P1: the run goes through ``run_release`` (or ``replay``) on Postgres. None when nothing ran."""
    embeddings = get_embeddings() if args.memory or args.knowledge else None
    classifier = injection_classifier(settings.guard)
    async with (
        open_persistence(settings, embeddings=embeddings) as p,
        Toolbox.from_settings(settings, classifier=classifier) as box,
        open_tools(settings, box) as tools,
    ):
        graph = build_supervisor(
            box, tools=tools, checkpointer=p.checkpointer, documents=p.documents if args.document else None, change_policy=load_policy(),
            change_requests=args.change, approvals=args.approvals, deployments=args.deploy,
            memory=p.store if args.memory else None, knowledge=p.knowledge if args.knowledge else None,
        )
        if args.history:
            latest = await p.runs.latest(identity.correlation_id)
            if latest is None:
                print(f"{identity.correlation_id} has no runs")
                return None
            print(f"run {latest.run_id} (attempt {latest.attempt}, {latest.status}), thread {latest.thread_id}:")
            for c in await checkpoints(graph, latest.thread_id):
                print(f"  {c.checkpoint_id}  step {c.step:>2}  {c.source:<6} wrote {','.join(c.wrote) or '-':<24} next {','.join(c.next) or 'END'}")
            return None
        if args.wake:
            woke = await wake_release(graph, identity.correlation_id, runs=p.runs, wake={"source": "sla"}, audit=p.audit)
            print(f"wake: {woke.action}: {woke.reason}")
            return woke.result
        if args.replay:
            done = await replay(graph, identity, args.replay, runs=p.runs, audit=p.audit)
        else:
            done = await run_release(graph, identity, runs=p.runs, audit=p.audit, rerun=args.rerun, scenario=args.scenario, run_id=args.run_id)
        print(f"{done.plan.action}: {done.plan.reason} (run {done.plan.run_id}, thread {done.plan.thread_id})")
        if done.record is not None:
            print(f"  status {done.record.status}, resumes {done.record.resumes}, {done.record.total_tokens} tokens in total")
        if done.result is not None:
            for e in await p.audit.events(done.plan.run_id):
                if e.phase != "started":
                    print(f"  audit {e.tool} {e.phase} writes={e.writes} by {e.actor}")
        return done.result


if __name__ == "__main__":
    asyncio.run(main())
