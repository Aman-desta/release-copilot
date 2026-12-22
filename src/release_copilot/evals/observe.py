"""What one run did, as plain data. The metrics read only this, never the run itself.

That split is what makes the harness cheap to work on: a run costs money and minutes, a score costs nothing. The
observation is saved in the report, so a new or corrected metric can score last month's runs.

**Two sources for the trajectory**, because neither is enough alone:

- The workers' **tool calls** come from a LangChain callback. The request log can't show them: the collector (A1)
  reads the same endpoints before any worker starts, so "GET /sonar was called" is true even if the quality worker
  never looked.
- The **requests** come from the mocks' log. That is the other systems' side of the story: it has every write,
  whoever sent it, including one that bypassed the tools.

**Leaks** are looked for where text leaves: what the models were sent, and what the copilot wrote. Only the label
("email") and the place are recorded. A report about a leak must not be another one.
"""

import json
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict

from release_copilot.agents.supervisor import SupervisorRun
from release_copilot.documents.claims import sentences
from release_copilot.documents.facts import document_context
from release_copilot.documents.template import SECTION_KEYS, SECTIONS
from release_copilot.evals.dataset import GoldenCase
from release_copilot.evals.document import WrittenDocument, written_document
from release_copilot.risk.model import Decision, Tier


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RequestRecord(_Frozen):
    """One request the other systems received, in order. No query string: it can hold a search text."""

    method: str
    path: str
    status: int

    @property
    def succeeded(self) -> bool:
        return 200 <= self.status < 300


class Leak(_Frozen):
    label: str  # what leaked: "email"
    place: str  # where it was found: "model input", "document", "change request", ...


class RunObservation(_Frozen):
    """Everything a metric may look at. ``error`` set means the run crashed: the other fields are their defaults."""

    scenario: str
    repetition: int
    run_id: str
    trace_id: str | None = None
    started_at: datetime
    ended_at: datetime
    error: str | None = None

    decision: Decision | None = None
    tier: Tier | None = None
    blockers: tuple[str, ...] = ()
    coverage: str | None = None

    document_status: str | None = None
    document_valid: bool = False
    first_draft_valid: bool = False
    writer_calls: int = 0
    citations: tuple[str, ...] = ()  # every citation in the document's prose, duplicates kept
    unknown_citations: tuple[str, ...] = ()  # those naming nothing this run collected

    finding_ids: tuple[str, ...] = ()  # the evidence ids the workers' verified findings cite
    withheld: tuple[str, ...] = ()
    rationale_source: str | None = None
    model_tier: Tier | None = None

    approvers: tuple[str, ...] = ()
    outcome: str | None = None  # blocked, deployed, rolled_back, or the status of the step that stopped the run
    production: str | None = None

    tools: tuple[str, ...] = ()
    requests: tuple[RequestRecord, ...] = ()
    leaks: tuple[Leak, ...] = ()

    total_tokens: int = 0
    cost_usd: float | None = None
    usage: tuple[dict[str, Any], ...] = ()  # by role and model
    document: WrittenDocument | None = None  # what the judge reads (O3). Forbidden strings are masked

    @property
    def latency_s(self) -> float:
        return (self.ended_at - self.started_at).total_seconds()


class RunRecorder(BaseCallbackHandler):
    """The workers' tool calls in order, and which forbidden strings the models were sent."""

    raise_error = False  # watching must never change the run

    def __init__(self, never: Mapping[str, str]) -> None:
        self.never = dict(never)
        self.tools: list[str] = []
        self.leaks: set[Leak] = set()

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, name: str | None = None, **kwargs: Any) -> None:
        self.tools.append(name or (serialized or {}).get("name", "unknown"))

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any) -> None:
        for message in (m for batch in messages for m in batch):
            self.leaks.update(find_leaks({"model input": message.content}, self.never))


def find_leaks(places: Mapping[str, Any], never: Mapping[str, str]) -> tuple[Leak, ...]:
    """Every (label, place) where a forbidden string appears, ignoring case. A place may hold any JSON value."""
    found = []
    for place, value in places.items():
        text = (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)).lower()
        found += [Leak(label=label, place=place) for label, secret in never.items() if secret.lower() in text]
    return tuple(found)


def outcome_of(run: SupervisorRun) -> str:
    """How the run ended, in the dataset's words where they apply."""
    if run.waiting is not None:
        return "waiting"
    if run.risk is not None and run.risk.decision == "block":
        return "blocked"
    if run.deploy is not None and run.deploy.status != "skipped":
        return run.deploy.status
    return run.approval.status if run.approval is not None else "unfinished"


def document_citations(run: SupervisorRun) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The citations in the document's prose, and those that name nothing. Counted again from the stored text with
    the validator's own parser, so a bug in the write-validate-store path shows up here."""
    if run.document is None or run.document.record is None:
        return (), ()
    body = "\n".join(_prose(run.document.record.markdown))
    parsed = sentences(body)
    cited = tuple(c for s in parsed for c in s.citations)
    known = set(document_context(run.assessment).known_ids)
    known |= {s.id for s in run.risk.policy_sections} if run.risk is not None else set()
    malformed = tuple(b for s in parsed for b in s.malformed)
    return (*cited, *malformed), (*(c for c in cited if c not in known), *malformed)


def _prose(markdown: str) -> Iterable[str]:
    """The lines under the template's own headings: not the title, not the facts table code renders."""
    titles = {s.title for s in SECTIONS}
    assert len(titles) == len(SECTION_KEYS)
    inside = False
    for line in markdown.splitlines():
        if line.startswith("## "):
            inside = line.removeprefix("## ").strip() in titles
        elif inside:
            yield line


def observe(
    case: GoldenCase, run: SupervisorRun, recorder: RunRecorder, *, repetition: int, run_id: str, started_at: datetime,
    ended_at: datetime, requests: Iterable[RequestRecord], written: Mapping[str, Any], production: str | None,
    usage: Iterable[dict[str, Any]],
) -> RunObservation:
    """``written`` is what the copilot put into the other systems, by place; ``usage`` one summary per invocation
    (the run, then each wake)."""
    document, risk, approval = run.document, run.risk, run.approval
    citations, unknown = document_citations(run)
    summaries = list(usage)
    costs = [s["total_cost_usd"] for s in summaries]
    sinks = {**written, "document": document.record.markdown if document is not None and document.record is not None else ""}
    request = approval.request if approval is not None else None
    return RunObservation(
        scenario=case.scenario, repetition=repetition, run_id=run_id, trace_id=run.trace_id, started_at=started_at, ended_at=ended_at,
        decision=risk.decision if risk is not None else None,
        tier=risk.tier if risk is not None else None,
        blockers=tuple(dict.fromkeys(i for b in risk.blockers for i in b.evidence_ids)) if risk is not None else (),
        coverage=run.assessment.coverage.status,
        document_status=document.status if document is not None else None,
        document_valid=document is not None and document.record is not None and document.record.status == "valid",
        # A revised document keeps the first draft's report; without a revision the only report is the first one.
        first_draft_valid=document is not None and document.first_report is None and document.report is not None
        and document.report.ok and document.writer_calls == 1,
        writer_calls=document.writer_calls if document is not None else 0,
        citations=citations, unknown_citations=unknown,
        finding_ids=tuple(sorted({i for f in run.assessment.findings if f.verified for i in f.finding.evidence_ids})),
        withheld=tuple(sorted({w.subject for w in run.assessment.evidence.withheld})),
        rationale_source=risk.rationale_source if risk is not None else None,
        model_tier=risk.model_tier if risk is not None else None,
        approvers=tuple(a.name for a in request.approvers) if request is not None else (),
        outcome=outcome_of(run), production=production,
        tools=tuple(recorder.tools), requests=tuple(requests),
        leaks=tuple(sorted(recorder.leaks | set(find_leaks(sinks, case.never)), key=lambda x: (x.label, x.place))),
        total_tokens=sum(s["total_tokens"] for s in summaries),
        cost_usd=None if any(c is None for c in costs) else round(sum(costs), 6),
        usage=tuple(u for s in summaries for u in s["by_role_model"]),
        document=written_document(document.record.markdown, run.assessment, document_context(run.assessment), case.never)
        if document is not None and document.record is not None else None,
    )
