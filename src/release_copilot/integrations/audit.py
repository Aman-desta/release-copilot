"""The audit trail for writes (story P1): every call that changes an enterprise system leaves rows behind.

A write method on a client (``GitHubClient.create_release``, ``ServiceNowClient.create_change``, ``swap``...) is
decorated with ``@audited("github.create_release", result=...)``. Inside a run, each call appends to the run's
``AuditSink``:

    started    before the call: who (actor), what (tool), a hash of the arguments, the evidence and approval
    succeeded  after it: a short summary of the result (ids, not content) and how many HTTP writes were sent
    failed     after it: the error type
    denied     instead of all three: the action policy (G2) refused the write, which was never sent; ``result``
               lists the violated rules

**Write-ahead.** The ``started`` row is written *before* the call, and if it can't be written the call is not
made: there are no unaudited writes. A ``started`` row with no outcome is the honest record of a crash between
the request and the answer: "this may have happened, check the system". It is for people (on-call, auditors), not
an input to recovery: a resume never reads this trail. It cannot tell "the request never left" from "it landed and
the answer was lost"; only the system can. So the checkpoint says which nodes finished, and the re-run node's
"ensure state" write asks the system itself (``create_release`` finds the existing draft).

**Arguments are hashed, not stored.** They can hold a whole release document, or personal data from a ticket.
The hash proves *which* arguments were sent (recompute it from the checkpointed state) without copying them.

**``writes`` counts real effects.** The write methods are "ensure state": ``create_release`` returns the existing
draft, ``swap`` returns ``AlreadyInPlace``. ``writes=0`` on a ``succeeded`` row means the system was already in
the wanted state and nothing was sent, which is how a resumed run shows it repeated no side effect.

**Enforced, not by convention.** While a run's sink is active, ``ServiceClient`` refuses a mutating request
(anything but GET/HEAD/OPTIONS) that isn't inside an ``@audited`` call (``UnauditedWrite``): a new write method
someone forgets to decorate fails its first test instead of writing silently. Outside a run (a client used on its
own, in tests) there is no sink and nothing is recorded.

**The action gate (G2).** A client with an ``action_gate`` (the ``Toolbox`` gives every write-capable client
one) has each write checked by it first, inside a run or not: a refused write raises ``ActionDenied`` and
leaves a ``denied`` row. The gate is a ``Protocol`` here, so this module still knows nothing about the policy.

The sink is the run's, set by ``agents.run.run_context`` from the run config; the stores are in
``persistence.audit``. This module knows nothing about LangGraph.
"""

import functools
import hashlib
import inspect
import json
import logging
import uuid
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field

from release_copilot.integrations.errors import ActionDenied

log = logging.getLogger(__name__)
AuditPhase = Literal["started", "succeeded", "failed", "denied"]
READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class AuditEvent(BaseModel):
    """One row of ``audit_events``. Append-only: a call's outcome is a new row, never an update of ``started``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(description="Links a call's started row to its outcome row.")
    phase: AuditPhase
    run_id: str
    thread_id: str
    actor: str = Field(description="Who made the call: release-copilot:<graph node>.")
    tool: str = Field(description="What was called: <system>.<operation>, e.g. github.create_release.")
    arguments_hash: str = Field(description="sha256 of the canonical JSON of the arguments; the arguments are not stored.")
    evidence_ids: tuple[str, ...] = ()
    approval_ref: str | None = Field(default=None, description="The approval this write relies on (A7), when there is one.")
    result: dict[str, Any] | None = Field(default=None, description="succeeded: a short summary, ids only, no content.")
    writes: int | None = Field(default=None, description="succeeded: HTTP writes actually sent; 0 = already in that state.")
    error_type: str | None = None
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AuditSink(Protocol):
    async def append(self, event: AuditEvent) -> None:
        """Store one event. Raising means the event is not stored: a ``started`` that fails stops the write."""
        ...


class ActionGuard(Protocol):
    async def enforce(self, tool: str, arguments: dict[str, Any]) -> None:
        """Raise ``ActionDenied`` if the policy refuses this write; return if it may be sent."""
        ...


class UnauditedWrite(RuntimeError):
    """A mutating request was sent during a run outside an ``@audited`` call: a missing decorator (a bug)."""


# ----------------------------------------------------------------------------------------- context


@dataclass(frozen=True)
class AuditContext:
    """Who is writing, for the rows: set once per graph node by ``run_context``."""

    sink: AuditSink
    run_id: str
    thread_id: str
    actor: str
    evidence_ids: tuple[str, ...] = ()
    approval_ref: str | None = None


@dataclass
class _Call:
    writes: int = 0
    nested: list[str] = field(default_factory=list)


_context: ContextVar[AuditContext | None] = ContextVar("audit_context", default=None)
_call: ContextVar[_Call | None] = ContextVar("audit_call", default=None)
# The approval a write relies on, set by audit_details even without a sink: the action gate confirms it (G2).
_approval_ref: ContextVar[str | None] = ContextVar("approval_ref", default=None)


def current_approval_ref() -> str | None:
    return _approval_ref.get()


@contextmanager
def audit_scope(context: AuditContext | None) -> Iterator[None]:
    """Writes inside go to ``context.sink``. ``None`` (no sink configured) records nothing and enforces nothing."""
    token = _context.set(context)
    try:
        yield
    finally:
        _context.reset(token)


@contextmanager
def audit_details(*, evidence_ids: tuple[str, ...] | list[str] = (), approval_ref: str | None = None) -> Iterator[None]:
    """Attach the evidence (and approval) a write relies on: ``with audit_details(evidence_ids=ids): await publish()``."""
    approval_token = _approval_ref.set(approval_ref or _approval_ref.get())
    current = _context.get()
    token = None if current is None else _context.set(
        replace(current, evidence_ids=tuple(sorted(set(evidence_ids))), approval_ref=approval_ref or current.approval_ref)
    )
    try:
        yield
    finally:
        if token is not None:
            _context.reset(token)
        _approval_ref.reset(approval_token)


def check_write(method: str, path: str) -> None:
    """Called by ``ServiceClient`` before each request: refuses an unaudited write during a run."""
    if method.upper() in READ_METHODS or _context.get() is None:
        return
    if _call.get() is None:
        raise UnauditedWrite(f"{method} {path} was sent during a run outside an @audited call")


def count_write(method: str) -> None:
    """Called by ``ServiceClient`` after a mutating request got an answer: the open call sent one more write."""
    call = _call.get()
    if call is not None and method.upper() not in READ_METHODS:
        call.writes += 1


# ----------------------------------------------------------------------------------------- hashing


def _canonical(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonical(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        items = [_canonical(v) for v in value]
        return sorted(items, key=json.dumps) if isinstance(value, set | frozenset) else items
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def arguments_hash(arguments: dict[str, Any]) -> str:
    """The same arguments, in any key order, give the same hash."""
    text = json.dumps(_canonical(arguments), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


# --------------------------------------------------------------------------------------- decorator

F = TypeVar("F", bound=Callable[..., Coroutine[Any, Any, Any]])


def audited(tool: str, *, result: Callable[[Any], dict[str, Any]] | None = None) -> Callable[[F], F]:
    """Make a client write method leave audit rows during a run (see the module docstring).

    ``result`` turns the method's return value into the summary kept on the ``succeeded`` row: ids and states,
    never free text (a release body, a ticket comment). A nested audited call (a write method calling another)
    is recorded once, by the outer call.
    """

    def decorate(fn: F) -> F:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            ctx, outer = _context.get(), _call.get()
            gate: ActionGuard | None = getattr(args[0], "action_gate", None) if args else None
            if ctx is None and gate is None:
                return await fn(*args, **kwargs)

            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = {k: v for k, v in bound.arguments.items() if k != "self"}
            if gate is not None:
                await _gated(gate, tool, arguments, None if outer is not None else ctx)
            if ctx is None or outer is not None:
                if outer is not None:
                    outer.nested.append(tool)
                return await fn(*args, **kwargs)

            base = AuditEvent(
                call_id=uuid.uuid4().hex, phase="started", run_id=ctx.run_id, thread_id=ctx.thread_id, actor=ctx.actor,
                tool=tool, arguments_hash=arguments_hash(arguments), evidence_ids=ctx.evidence_ids, approval_ref=ctx.approval_ref,
            )
            await ctx.sink.append(base)  # write-ahead: if this raises, the write is never sent

            call = _Call()
            token = _call.set(call)
            try:
                value = await fn(*args, **kwargs)
            except BaseException as exc:
                _call.reset(token)
                await _append_outcome(ctx.sink, base.model_copy(update={"phase": "failed", "error_type": type(exc).__name__, "writes": call.writes, "at": datetime.now(UTC)}))
                raise
            _call.reset(token)
            summary = result(value) if result is not None else None
            await _append_outcome(ctx.sink, base.model_copy(update={"phase": "succeeded", "result": summary, "writes": call.writes, "at": datetime.now(UTC)}))
            return value

        wrapper.__audited__ = tool  # type: ignore[attr-defined]  (tests list the audited methods by it)
        return cast(F, wrapper)

    return decorate


async def _gated(gate: ActionGuard, tool: str, arguments: dict[str, Any], ctx: AuditContext | None) -> None:
    """The gate's check; a refusal leaves a ``denied`` row (when there is a sink) and propagates."""
    try:
        await gate.enforce(tool, arguments)
    except ActionDenied as exc:
        if ctx is not None:
            await ctx.sink.append(AuditEvent(
                call_id=uuid.uuid4().hex, phase="denied", run_id=ctx.run_id, thread_id=ctx.thread_id, actor=ctx.actor,
                tool=tool, arguments_hash=arguments_hash(arguments), evidence_ids=ctx.evidence_ids,
                approval_ref=ctx.approval_ref, result={"violations": list(exc.codes)}, writes=0, error_type=type(exc).__name__,
            ))
        raise


async def _append_outcome(sink: AuditSink, event: AuditEvent) -> None:
    """The write already happened (or failed); a lost outcome row leaves ``started`` alone, which reads as "unknown".
    That is still true, so it is logged and raised: the node fails, and the resumed run re-checks the system."""
    try:
        await sink.append(event)
    except Exception:
        log.error("audit: could not record the %s outcome of %s (call %s)", event.phase, event.tool, event.call_id)
        raise
