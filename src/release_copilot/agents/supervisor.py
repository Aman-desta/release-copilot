"""The supervisor: collect the facts, fan out to the workers in parallel, ask follow-ups, and assess the result.

    START -> collect -> plan --Send x N--> worker (parallel) -> review --Send--> worker (follow-ups) -> review
                           \\                                       \\
                            `--(no workers)--> review               `--> finalize -> [document] -> END

- **collect**: the deterministic evidence (A1). Facts come from code, so the record the document cites, and the
  policy reads, doesn't depend on what a model chose to look at.
- **plan**: which workers run, decided in code: a worker whose every evidence section is unknown (its sources are
  down) is skipped with a gap instead of spending its budget on errors.
- **worker**: one A2 worker subgraph per ``Send``, in parallel. Each returns only a report; the ``reports`` reducer
  merges the parallel results. Its messages and raw tool output stay private (context isolation).
- **review**: after a round, a model may propose follow-ups (judgment); code checks them (``accept_follow_ups``)
  and hands the accepted ones to workers with ``Command(goto=[Send(...)], update=...)``. One follow-up round at most.
- **finalize**: the ``ReleaseAssessment``: evidence, findings with verified citations, and coverage by the policy.
- **document** (A4, when a document store is given): the release document subgraph (``documents/graph.py``):
  write, validate citations, revise once, store, publish the GitHub draft.
- **change** (A6) and **approval** (A7, a subgraph: ``approvals/flow.py``): raise the change request, ask the
  tier's approvers, and wait for them with ``interrupt()``. A waiting run's invocation returns; a wake
  (``durable.wake_release``) resumes the thread.
- **deploy** (A8, a subgraph: ``deploy/flow.py``): once approved, the rollback plan, the slot swap, the health
  watch, an automatic rollback on a breach, and the change request closed with what happened.
- **recall** and **learn** (P2, when built with a long-term ``memory`` store): ``recall`` runs right after
  ``finalize`` and reads the service's lessons for this release once (checkpointed: the risk rationale and the
  rollback plan cite the same ``memory:<id>``s, even after a resume); ``learn`` runs last and turns the change this
  run closed unsuccessfully into a lesson (``memory/learn.py``).
- **knowledge** (P3, when built with a ``knowledge`` base): no node of its own. ``risk`` retrieves the policy
  section behind each rule that fired and its rationale must cite them (``policy:<doc>#<section>``); the document's
  ``write`` retrieves the template's description of each section and gets the risk's policy sections, citable.

Budgets: each worker has its own (A2); the run has a global token and cost budget (``budget.BudgetGuard``), and a
``recursion_limit`` per graph. Running out is a gap, never a crash.
"""

import asyncio
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    Literal,
    NotRequired,
    TypedDict,
    cast,
    get_args,
    get_origin,
)

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command, Send
from pydantic import BaseModel

from release_copilot.agents.assessment import (
    AttributedFinding,
    ReleaseAssessment,
    TaskReport,
)
from release_copilot.agents.budget import BudgetExceeded, BudgetGuard, RunBudget
from release_copilot.agents.factory import build_worker
from release_copilot.agents.findings import (
    Severity,
    WorkerReport,
    WorkerStatus,
)
from release_copilot.agents.followups import (
    MAX_FOLLOW_UPS,
    SUPERVISOR_PROMPT,
    FollowUpPlan,
    RejectedFollowUp,
    WorkerTask,
    accept_follow_ups,
    follow_up_brief,
    needs_follow_up,
)
from release_copilot.agents.policy import (
    DEFAULT_POLICY,
    EvidencePolicy,
    assess_coverage,
    section_value,
)
from release_copilot.agents.run import (
    release_thread_id,
    run_config,
    run_context,
    run_info,
)
from release_copilot.agents.workers import WORKERS, WorkerSpec
from release_copilot.approvals.flow import Clock, build_approval_graph, utc_now
from release_copilot.approvals.model import ApprovalResult
from release_copilot.changes.flow import ChangeResult, raise_change_request
from release_copilot.deploy.flow import Sleep, build_deploy_graph
from release_copilot.deploy.model import DeployResult
from release_copilot.documents.facts import DocumentContext
from release_copilot.documents.graph import DocumentResult, build_document_graph
from release_copilot.documents.store import DocumentStore
from release_copilot.documents.template import DocumentDraft
from release_copilot.evidence.collect import collect_release_evidence
from release_copilot.evidence.index import EvidenceIndex
from release_copilot.evidence.model import EvidenceGap, ReleaseEvidence, ReleaseIdentity
from release_copilot.integrations.audit import AuditSink
from release_copilot.knowledge.store import KnowledgeBase
from release_copilot.llm.factory import get_chat_model
from release_copilot.llm.usage import UsageTracker
from release_copilot.memory.learn import (
    STORE_ERRORS,
    learn_from_change,
    recall_for_release,
)
from release_copilot.memory.model import LearnResult, MemoryRecall
from release_copilot.observability.tracing import run_span, trace_id_of
from release_copilot.risk.model import RiskAssessment
from release_copilot.risk.policy import ChangePolicy
from release_copilot.risk.rationale import assess_risk
from release_copilot.tools.toolbox import Toolbox, ToolSource

MAX_ROUNDS = 2  # the workers' own round, then at most one follow-up round
DEFAULT_BUDGET = RunBudget()
SEVERITY_RANK: dict[Severity, int] = {s: i for i, s in enumerate(get_args(Severity))}  # info=0 ... critical=4

# Which model each part of the run uses, by name: "supervisor", or a worker's name. Tests give each worker its own
# scripted model, so parallel workers don't race for one script.
Models = Callable[[str], BaseChatModel]


def default_models(name: str) -> BaseChatModel:
    """"supervisor" and "writer" are roles; "risk" (the rationale) is written by the writer role; the rest are workers."""
    if name in ("risk", "memory"):  # the risk rationale (A5) and the lesson extraction (P2)
        return get_chat_model("writer")
    return get_chat_model(name if name in ("supervisor", "writer") else "worker")


# ------------------------------------------------------------------------------------------------ state


class SupervisorInput(TypedDict):
    identity: ReleaseIdentity


class SupervisorOutput(TypedDict):
    assessment: ReleaseAssessment
    document: NotRequired[DocumentResult]  # only when the supervisor was built with a document store (A4)
    risk: NotRequired[RiskAssessment]  # only when the supervisor was built with a change policy (A5)
    change: NotRequired[ChangeResult]  # only when built with change_requests=True (A6)
    approval: NotRequired[ApprovalResult]  # only when built with approvals=True (A7), once the step has finished
    deploy: NotRequired[DeployResult]  # only when built with deployments=True (A8), once the step has finished
    memory: NotRequired[MemoryRecall]  # only when built with a memory store (P2): the lessons this run recalled
    learned: NotRequired[LearnResult]  # only with memory and deployments (P2): what the run's outcome taught


class SupervisorState(TypedDict):
    identity: ReleaseIdentity
    evidence: ReleaseEvidence
    skipped: list[str]
    round: int
    # Reducers: parallel workers write in the same step, so these channels merge their updates (operator.add
    # concatenates) instead of rejecting them. A channel without a reducer accepts one write per step.
    reports: Annotated[list[TaskReport], operator.add]
    gaps: Annotated[list[EvidenceGap], operator.add]
    follow_ups: Annotated[list[WorkerTask], operator.add]
    rejected: Annotated[list[RejectedFollowUp], operator.add]
    assessment: ReleaseAssessment
    document: DocumentResult
    risk: RiskAssessment
    change: ChangeResult
    approval: ApprovalResult
    deploy: DeployResult
    memory: MemoryRecall
    learned: LearnResult


class WorkerJob(TypedDict):
    """What a ``Send`` hands the worker node: not the supervisor's state, only what that worker needs."""

    identity: ReleaseIdentity
    task: WorkerTask


# ------------------------------------------------------------------------------------------------ graph


def plan_workers(evidence: ReleaseEvidence, specs: Mapping[str, WorkerSpec]) -> tuple[list[WorkerTask], list[str]]:
    """The first round: every worker, except one whose evidence sections are all unknown (its sources are down)."""
    tasks, skipped = [], []
    for name, spec in specs.items():
        if spec.reads and all(section_value(evidence, s) is None for s in spec.reads):
            skipped.append(name)
        else:
            tasks.append(WorkerTask(worker=name))
    return tasks, skipped


def worker_recursion_limit(spec: WorkerSpec) -> int:
    """A worker graph's steps: start, an agent and a tools step per model call, the answer and the report."""
    return 2 * spec.max_model_calls + 5


def build_supervisor(
    box: Toolbox,
    models: Models = default_models,
    *,
    specs: Mapping[str, WorkerSpec] = WORKERS,
    policy: EvidencePolicy = DEFAULT_POLICY,
    checkpointer: BaseCheckpointSaver | None = None,
    documents: DocumentStore | None = None,
    change_policy: ChangePolicy | None = None,
    change_requests: bool = False,
    approvals: bool = False,
    clock: Clock = utc_now,
    deployments: bool = False,
    sleep: Sleep = asyncio.sleep,
    memory: BaseStore | None = None,
    knowledge: KnowledgeBase | None = None,
    tools: ToolSource | None = None,
) -> CompiledStateGraph:
    """``tools`` is where the workers get their tools (M2: ``open_tools``, direct or over MCP); None means ``box``.
    Everything that isn't a worker's tool call (collection, change requests, approvals, deployment) uses ``box``."""
    source: ToolSource = tools if tools is not None else box
    if change_requests and (change_policy is None or documents is None):
        raise ValueError("change_requests needs a change_policy (the risk) and a document store (the plans)")
    if approvals and not change_requests:
        raise ValueError("approvals needs change_requests: the approvers approve the change request")
    if deployments and not approvals:
        raise ValueError("deployments needs approvals: only an approved change is deployed")
    if memory is not None and change_policy is None:
        raise ValueError("memory needs a change_policy: its lessons feed the risk rationale, under the policy's memory rules")
    planner = models("supervisor").with_structured_output(FollowUpPlan, include_raw=True)

    def known_ids(state: SupervisorState) -> set[str]:
        return set(EvidenceIndex.from_evidence(state["evidence"]).ids) | {i for r in state["reports"] for i in r.collected}

    def job(state: SupervisorState, task: WorkerTask) -> Send:
        return Send("worker", WorkerJob(identity=state["identity"], task=task))

    async def collect(state: SupervisorState, config: RunnableConfig) -> dict:
        with run_context(config):
            evidence = await collect_release_evidence(box, state["identity"])
        return {"evidence": evidence, "round": 1}

    async def plan(state: SupervisorState, config: RunnableConfig) -> Command[Literal["worker", "review"]]:
        tasks, skipped = plan_workers(state["evidence"], specs)
        gaps = [_skipped_gap(specs[name], state["evidence"]) for name in skipped]
        update = {"skipped": skipped, "gaps": gaps}
        if not tasks:
            return Command(goto="review", update=update)
        return Command(goto=[job(state, t) for t in tasks], update=update)

    async def worker(job: WorkerJob, config: RunnableConfig) -> dict:
        task = job["task"]
        spec = specs[task.worker]
        graph = build_worker(spec, source, models(task.worker))
        child: RunnableConfig = {**config, "recursion_limit": worker_recursion_limit(spec)}
        with run_context(config):
            try:
                out = await graph.ainvoke({"identity": job["identity"], "question": task.question, "about": task.about}, child)
                report: WorkerReport = out["report"]
            except BudgetExceeded as exc:  # the run's budget, not the worker's: its partial work is lost
                report = WorkerReport(
                    worker=spec.name, status="exhausted", model_calls=0, tool_calls=0,
                    gaps=(_agent_gap(spec.name, "exhausted", "BudgetExhausted", str(exc)),),
                )
        return {"reports": [TaskReport.of(task, report)]}

    async def review(state: SupervisorState, config: RunnableConfig) -> Command[Literal["worker", "finalize"]]:
        current = state["round"]
        latest = [r.report for r in state["reports"] if r.task.round == current]
        if current >= MAX_ROUNDS or not needs_follow_up(latest):
            return Command(goto="finalize")

        ran = [specs[name] for name in specs if name not in state["skipped"]]
        messages = [
            SystemMessage(SUPERVISOR_PROMPT.format(limit=MAX_FOLLOW_UPS)),
            HumanMessage(follow_up_brief(state["identity"], latest, ran)),
        ]
        with run_context(config):
            try:
                result = cast(dict, await planner.ainvoke(messages, config))  # include_raw=True: {"raw", "parsed", "parsing_error"}
            except BudgetExceeded as exc:
                return Command(goto="finalize", update={"gaps": [_agent_gap("supervisor.follow_ups", "exhausted", "BudgetExhausted", str(exc))]})
        plan: FollowUpPlan | None = result["parsed"]  # None also when the model answered in text, without the tool call
        if plan is None or result["parsing_error"] is not None:
            gap = _agent_gap("supervisor.follow_ups", "unavailable", "InvalidOutput", "the supervisor's follow-up answer was invalid, so no follow-ups ran")
            return Command(goto="finalize", update={"gaps": [gap]})

        decision = accept_follow_ups(plan, known_ids=known_ids(state), available=[s.name for s in ran], round=current + 1)
        update: dict[str, Any] = {"follow_ups": list(decision.accepted), "rejected": list(decision.rejected)}
        if not decision.accepted:
            return Command(goto="finalize", update=update)
        return Command(goto=[job(state, t) for t in decision.accepted], update={**update, "round": current + 1})

    async def finalize(state: SupervisorState, config: RunnableConfig) -> dict:
        order = {name: i for i, name in enumerate(specs)}
        reports = sorted(state["reports"], key=lambda r: (r.task.round, order[r.task.worker]))
        known = known_ids(state)
        findings = [
            AttributedFinding(worker=r.task.worker, round=r.task.round, finding=f, verified=all(i in known for i in f.evidence_ids))
            for r in reports
            for f in r.report.findings
        ]
        findings.sort(key=lambda a: SEVERITY_RANK[a.finding.severity], reverse=True)  # stable: ties keep report order
        statuses: dict[str, WorkerStatus | None] = {name: None for name in specs}
        statuses |= {r.task.worker: r.report.status for r in reports if r.task.round == 1}
        assessment = ReleaseAssessment(
            run=run_info(config),
            identity=state["identity"],
            evidence=state["evidence"],
            coverage=assess_coverage(state["evidence"], statuses, policy),
            findings=tuple(findings),
            reports=tuple(reports),
            follow_ups=tuple(state.get("follow_ups", ())),
            rejected_follow_ups=tuple(state.get("rejected", ())),
            gaps=tuple(state.get("gaps", ())),
        )
        return {"assessment": assessment}

    graph = StateGraph(SupervisorState, input_schema=SupervisorInput, output_schema=SupervisorOutput)
    graph.add_node("collect", collect)
    graph.add_node("plan", plan, destinations=("worker", "review"))
    # Its input is a Send's payload, not the supervisor's state; add_node's types only know the state.
    graph.add_node("worker", worker, input_schema=WorkerJob)  # type: ignore[call-overload]
    graph.add_node("review", review, destinations=("worker", "finalize"))
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "collect")
    graph.add_edge("collect", "plan")
    graph.add_edge("worker", "review")  # fan-in: review runs once, after every worker of the step has finished
    # The steps after the assessment, each optional, in order: risk (A5), then the document (A4).
    tail = ["finalize"]
    if memory is not None:
        assert change_policy is not None  # checked above

        async def recall(state: SupervisorState, config: RunnableConfig) -> dict:
            # Read once, before anything cites a lesson: the result is checkpointed (P2).
            with run_context(config):
                return {"memory": await recall_for_release(memory, state["assessment"], change_policy.memory, clock())}

        graph.add_node("recall", recall)
        tail.append("recall")
    if change_policy is not None:
        rationale_model = models("risk")

        async def risk(state: SupervisorState, config: RunnableConfig) -> dict:
            # The rules decide before the model is called; the model only writes the rationale (risk/rationale.py).
            recalled = state.get("memory")
            lessons = recalled.lessons if recalled is not None else ()
            return {"risk": await assess_risk(state["assessment"], rationale_model, change_policy, config, lessons=lessons, knowledge=knowledge)}

        graph.add_node("risk", risk)
        tail.append("risk")
    if documents is not None:
        # A compiled subgraph as a node: it reads the "assessment" key and writes "document", both shared with
        # the supervisor's state, so no wrapper is needed and its nodes show up in the same trace.
        graph.add_node("document", build_document_graph(
            models("writer"), documents, box.github, knowledge=knowledge,
            knowledge_policy=change_policy.knowledge if change_policy is not None else None,
        ))
        tail.append("document")
    if change_requests:
        # A deterministic step, not a tool: the rules and the document decide, no model (A6).
        async def change(state: SupervisorState, config: RunnableConfig) -> dict:
            return {"change": await raise_change_request(box, state["assessment"], state["risk"], state["document"], config)}

        graph.add_node("change", change)
        tail.append("change")
    if approvals:
        assert change_policy is not None  # checked above, with change_requests
        # A subgraph that may interrupt(): the run stops there until a wake resumes the thread (A7).
        graph.add_node("approval", build_approval_graph(box, change_policy.approvals, clock=clock))
        tail.append("approval")
    if deployments:
        assert change_policy is not None
        # After an approval (or a standard change): plan, swap, watch, roll back on a breach, close (A8).
        graph.add_node("deploy", build_deploy_graph(box, change_policy.deployment, clock=clock, sleep=sleep))
        tail.append("deploy")
    if memory is not None and deployments:
        assert change_policy is not None
        lesson_model = models("memory")

        async def learn(state: SupervisorState, config: RunnableConfig) -> dict:
            # Last, after the change is closed: a failed deployment's close notes become a lesson for the next one.
            with run_context(config):
                deploy = state.get("deploy")
                closed = deploy.closed if deploy is not None else None
                if closed is None:
                    return {"learned": LearnResult(status="skipped", source_cr="", reason="this run closed no change request")}
                try:
                    learned = await learn_from_change(
                        memory, lesson_model, closed, service=state["identity"].service, policy=change_policy.memory,
                        now=clock(), config=config,
                    )
                except STORE_ERRORS as exc:
                    message = f"remembering what {closed.number} taught failed: {type(exc).__name__}"
                    gap = _agent_gap("memory.learn", "unavailable", type(exc).__name__, message)
                    learned = LearnResult(status="failed", source_cr=closed.number, reason=message, gaps=(gap,))
                return {"learned": learned}

        graph.add_node("learn", learn)
        tail.append("learn")
    for a, b in zip(tail, [*tail[1:], END], strict=True):
        graph.add_edge(a, b)
    return graph.compile(name="supervisor", checkpointer=checkpointer)


@dataclass(frozen=True)
class SupervisorRun:
    assessment: ReleaseAssessment
    usage: dict[str, Any]  # UsageTracker.summary(): tokens and cost by role and model
    trace_id: str | None = None  # the OTel trace id (32 hex digits), the same in Phoenix and Langfuse; None when tracing is off
    document: DocumentResult | None = None  # A4: when the supervisor was built with a document store
    risk: RiskAssessment | None = None  # A5: when the supervisor was built with a change policy
    change: ChangeResult | None = None  # A6: when the supervisor was built with change_requests=True
    approval: ApprovalResult | None = None  # A7: once the approval step finished (None while it waits)
    waiting: dict[str, Any] | None = None  # A7: what the run waits for (the interrupt's payload), when it stopped to wait
    deploy: DeployResult | None = None  # A8: when built with deployments=True and the run got past the approval
    memory: MemoryRecall | None = None  # P2: the lessons recalled, when built with a memory store
    learned: LearnResult | None = None  # P2: what the run's outcome taught, with memory and deployments


async def run_supervisor(
    supervisor: CompiledStateGraph,
    identity: ReleaseIdentity,
    *,
    run_id: str,
    thread_id: str | None = None,
    scenario: str | None = None,
    budget: RunBudget = DEFAULT_BUDGET,
    callbacks: list[Any] | None = None,
    resume: bool = False,
    audit: AuditSink | None = None,
    checkpoint_id: str | None = None,
    wake: Mapping[str, Any] | None = None,
) -> SupervisorRun:
    """One invocation of the supervisor. ``resume=True`` continues the thread from its last checkpoint (P1: the
    input is ``None``, so LangGraph runs only what didn't finish); it needs a checkpointer and the run's own
    ``run_id`` and ``thread_id``. ``usage`` counts this invocation only. ``audit`` receives every write (P1).
    ``checkpoint_id`` (with ``resume``) replays from that checkpoint instead of the latest: time travel, a fork.
    ``wake`` resumes a thread stopped at an ``interrupt()`` (A7): ``Command(resume=wake)``. It must not be empty:
    LangGraph treats a falsy resume value as no resume, and the node would just wait again."""
    tracker = UsageTracker()
    thread_id = thread_id or release_thread_id(identity, run_id)
    config = run_config(
        run_id,
        thread_id,
        scenario=scenario,
        callbacks=[tracker, BudgetGuard(budget, tracker), *(callbacks or [])],
        audit=audit,
    )
    if wake is not None and (not wake or resume or checkpoint_id is not None):
        raise ValueError("a wake is a non-empty mapping, on its own (not with resume or a checkpoint_id)")
    if checkpoint_id is not None:
        if not resume:
            raise ValueError("a checkpoint_id is a replay: it needs resume=True")
        config = cast(RunnableConfig, {**config, "configurable": {**config.get("configurable", {}), "checkpoint_id": checkpoint_id}})
    with run_span(run_id=run_id, thread_id=thread_id, release=identity.correlation_id, scenario=scenario) as span:
        command = Command(resume=dict(wake)) if wake is not None else None if resume else SupervisorInput(identity=identity)
        out = await supervisor.ainvoke(command, config)
        assessment: ReleaseAssessment = out["assessment"]
        usage = tracker.summary()
        # The run's totals and outcome on the root, so runs can be compared and filtered without opening them.
        span.set_attributes({
            "release_copilot.usage.total_tokens": usage["total_tokens"],
            "release_copilot.coverage": assessment.coverage.status,
            "release_copilot.findings": len(assessment.findings),
        })
        document: DocumentResult | None = out.get("document")
        if document is not None:
            span.set_attribute("release_copilot.document", document.status)
        risk: RiskAssessment | None = out.get("risk")
        if risk is not None:
            span.set_attributes({"release_copilot.risk.tier": risk.tier, "release_copilot.risk.decision": risk.decision})
        change: ChangeResult | None = out.get("change")
        if change is not None:
            span.set_attribute("release_copilot.change", change.status)
            if change.number is not None:
                span.set_attribute("release_copilot.change.number", change.number)
        approval: ApprovalResult | None = out.get("approval")
        interrupts = out.get("__interrupt__") or ()
        waiting: dict[str, Any] | None = interrupts[0].value if interrupts else None
        if approval is not None or waiting is not None:
            span.set_attribute("release_copilot.approval", approval.status if approval is not None else "waiting")
        deploy: DeployResult | None = out.get("deploy")
        if deploy is not None:
            span.set_attribute("release_copilot.deploy", deploy.status)
        recalled: MemoryRecall | None = out.get("memory")
        if recalled is not None:
            span.set_attribute("release_copilot.memory.recalled", len(recalled.lessons))
        learned: LearnResult | None = out.get("learned")
        if learned is not None:
            span.set_attribute("release_copilot.memory.learned", learned.status)
        if usage["total_cost_usd"] is not None:
            span.set_attribute("release_copilot.usage.cost_usd", usage["total_cost_usd"])
    return SupervisorRun(
        assessment=assessment, usage=usage, trace_id=trace_id_of(span), document=document, risk=risk, change=change,
        approval=approval, waiting=waiting, deploy=deploy, memory=recalled, learned=learned,
    )


# ---------------------------------------------------------------------------------------------- helpers


def _agent_gap(section: str, kind: Literal["exhausted", "unavailable", "blocked"], error_type: str, message: str) -> EvidenceGap:
    return EvidenceGap(source="agent", section=section, kind=kind, error_type=error_type, message=message)


def _skipped_gap(spec: WorkerSpec, evidence: ReleaseEvidence) -> EvidenceGap:
    causes = [g for s in spec.reads for g in evidence.gaps_for(s)]
    return EvidenceGap(
        source="agent", section=spec.name, kind="blocked", error_type="Blocked",
        message=f"the {spec.name} worker didn't run: every evidence section it reads is unavailable ({', '.join(spec.reads)})",
        retryable=any(g.retryable for g in causes),
    )


def checkpoint_serializer() -> JsonPlusSerializer:
    """A serializer that restores the supervisor's state types from a checkpoint, and nothing else (strict).

    LangGraph's default restores any class a checkpoint names (with a warning), which a future version blocks; an
    allowlist is the safe form. It is built from the state's types, so a new model in the state is covered.
    """
    roots = (ReleaseIdentity, ReleaseEvidence, TaskReport, EvidenceGap, WorkerTask, RejectedFollowUp, ReleaseAssessment,
             DocumentResult, DocumentContext, DocumentDraft, RiskAssessment, ChangeResult, ApprovalResult, DeployResult,
             MemoryRecall, LearnResult)  # the document subgraph's state is checkpointed too
    return JsonPlusSerializer(allowed_msgpack_modules=sorted((t.__module__, t.__name__) for t in _model_types(roots)))


def _model_types(roots: tuple[type[BaseModel], ...]) -> set[type[BaseModel]]:
    found: set[type[BaseModel]] = set()

    def visit(annotation: Any) -> None:
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            if annotation in found:
                return
            found.add(annotation)
            for field in annotation.model_fields.values():
                visit(field.annotation)
        for arg in get_args(annotation) if get_origin(annotation) is not None else ():
            visit(arg)

    for root in roots:
        visit(root)
    return found
