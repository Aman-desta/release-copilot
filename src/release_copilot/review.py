"""Review one release from the command line, traced (O1). The services come from settings (.env).

    uv run python -m release_copilot.review --scenario clean
    uv run python -m release_copilot.review --service payments-api --version 2.4.0 --previous 2.3.1
    uv run python -m release_copilot.review --scenario critical_cve --document   # A4: also write the release document
    uv run python -m release_copilot.review --durable --document                 # P1: checkpointed in Postgres, audited
    uv run python -m release_copilot.review --durable --rerun                    # P1: a new attempt of a finished release
    uv run python -m release_copilot.review --history                            # P1: the latest run's checkpoints
    uv run python -m release_copilot.review --replay <checkpoint_id> --document  # P1: re-run from a checkpoint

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
from release_copilot.observability.tracing import configure_tracing
from release_copilot.persistence.durable import run_release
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
    return parser.parse_args()


async def main() -> None:
    args = _args()
    settings = get_settings()
    agents, tools = span_names()
    tracing = configure_tracing(settings.tracing, env=settings.env, agents=agents, tools=tools, set_global=True)
    identity = ReleaseIdentity(service=args.service, version=args.version, previous_version=args.previous)
    run_id = args.run_id or f"run-{uuid.uuid4().hex[:12]}"
    try:
        if args.durable or args.history or args.replay:
            result = await _durable(args, settings, identity)
            if result is None:
                return
            run_id = result.assessment.run.run_id
        else:
            async with Toolbox.from_settings(settings) as box:
                store = PostgresDocumentStore(settings.database_conninfo(), settings.db_schema) if args.document else None
                result = await run_supervisor(build_supervisor(box, documents=store, change_policy=load_policy()), identity, run_id=run_id, scenario=args.scenario)
    finally:
        if tracing is not None:
            tracing.shutdown()  # flushes the last spans before the process exits

    a = result.assessment
    print(f"run {run_id}: coverage {a.coverage.status}, {len(a.findings)} findings, {len(a.all_gaps())} gaps")
    for f in a.findings:
        print(f"  [{f.finding.severity}] {f.worker}: {f.finding.title}{'' if f.verified else '  (unverified)'}")
    if (risk := result.risk) is not None:
        print(f"risk: {risk.decision}, tier {risk.tier} (score {risk.score}); rationale by {risk.rationale_source}")
        for b in risk.blockers:
            print(f"  blocker {b.rule_id}: {', '.join(b.evidence_ids)}")
    if (doc := result.document) is not None:
        version = f" v{doc.record.version}" if doc.record else ""
        print(f"document: {doc.status}{version} after {doc.writer_calls} writer call(s)" + (f", draft {doc.release.url}" if doc.release else ""))
        for issue in doc.report.issues if doc.report else ():
            print(f"  [{issue.kind}] {issue.section}: {issue.detail}")
        for gap in doc.gaps:
            print(f"  gap {gap.error_type}: {gap.message}")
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
    async with open_persistence(settings) as p, Toolbox.from_settings(settings) as box:
        graph = build_supervisor(box, checkpointer=p.checkpointer, documents=p.documents if args.document else None, change_policy=load_policy())
        if args.history:
            latest = await p.runs.latest(identity.correlation_id)
            if latest is None:
                print(f"{identity.correlation_id} has no runs")
                return None
            print(f"run {latest.run_id} (attempt {latest.attempt}, {latest.status}), thread {latest.thread_id}:")
            for c in await checkpoints(graph, latest.thread_id):
                print(f"  {c.checkpoint_id}  step {c.step:>2}  {c.source:<6} wrote {','.join(c.wrote) or '-':<24} next {','.join(c.next) or 'END'}")
            return None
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
