"""The action policy (story G2): every write to another system is checked against rules before it is sent.

**Where.** Every client write method is ``@audited`` (P1), and the decorator asks the client's ``action_gate``
first (``integrations/audit.py``). So the check covers every write, whoever makes it: a workflow step, a tool, or a
future agent that is given write tools. Nothing has to remember to call it.

**Why, when G1 already cleans what comes in.** G1 stops known bad input; G2 bounds what any output can do. An
injection G1 misses, a bug in a step, or a model that writes something it shouldn't all end at a write, and the
write is where the damage happens: a link that leaks data when the release notes render, an ``@channel`` to the
whole company, a change moved to Implement without its approval. The rules are data (``policies/
action_policy.yaml``), reviewed like the change policy, and checked in code: no model takes part.

**Deny by default.** A write method the policy doesn't list is refused. Facts the policy needs and doesn't have
(the change's current state, its approval) are a refusal too: the gate fails closed.

**Trust nothing it is handed.** The gate reads the change from ServiceNow itself, right before the write, to
confirm its state and approval: a caller saying "approved" is not an approval, and the record can change between
the step that checked it and the write.

``evaluate`` is pure: the request in, the decision out. ``ActionGate`` gathers the facts and enforces it.
"""

import logging
import re
from collections.abc import Iterable, Mapping
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from release_copilot.guard.pii import RegexPiiDetector
from release_copilot.integrations.errors import ActionDenied

if TYPE_CHECKING:
    from release_copilot.integrations.servicenow import ServiceNowClient

log = logging.getLogger(__name__)
DEFAULT_POLICY_FILE = "action_policy.yaml"

# A link in any text a write sends: Markdown, HTML, Slack/Teams, or bare. Stops at whitespace, quotes, brackets.
URL = re.compile(r"""https?://[^\s<>"'()\[\]`|]+""", re.IGNORECASE)
# Mentions that notify everyone in a channel or a workspace: Slack's <!here>, <!channel>, <!everyone>, and the
# plain @here, @channel, @everyone that Teams and Slack users type.
MASS_MENTION = re.compile(r"<!(?:here|channel|everyone)\b[^>]*>|(?<![\w@])@(?:here|channel|everyone)\b", re.IGNORECASE)

ViolationCode = Literal[
    "unknown_tool", "bad_argument", "bad_field", "state_jump", "not_approved", "link_host", "mass_mention", "pii"
]
CODES: tuple[ViolationCode, ...] = (
    "unknown_tool", "bad_argument", "bad_field", "state_jump", "not_approved", "link_host", "mass_mention", "pii"
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ActionPolicyError(ValueError):
    """The action policy file is invalid. Raised at load: a half-loaded policy is never used."""


class ToolRule(_Frozen):
    """What one write method may do. Every field is optional: ``{}`` means "allowed, content checks only"."""

    arguments: dict[str, tuple[Any, ...]] = Field(default_factory=dict)  # name -> the only allowed values
    fields: tuple[str, ...] | None = None  # update_change: the fields it may PATCH (None: no field rule)
    states: dict[str, tuple[str, ...]] | None = None  # target state -> the states the change may be in now
    approval_states: tuple[str, ...] = ()  # moving into these states needs a confirmed approval
    requires_approval: bool = False  # the write itself needs a confirmed approval
    change_states: tuple[str, ...] | None = None  # with requires_approval: the states the change must be in


class ActionPolicy(_Frozen):
    version: str
    link_hosts: tuple[str, ...] = ()
    tools: dict[str, ToolRule]

    @field_validator("link_hosts")
    @classmethod
    def _lower(cls, hosts: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(h.lower().rstrip(".") for h in hosts)


class ChangeFacts(_Frozen):
    """The change request as ServiceNow has it right now: read by the gate, never taken from the caller."""

    number: str
    state: str
    approval: str  # not requested | requested | approved | rejected
    type: str  # normal | standard | emergency


class ActionRequest(_Frozen):
    """One write, as the policy sees it."""

    tool: str  # <system>.<operation>, the @audited name
    arguments: dict[str, Any]  # the write method's arguments as JSON values (models dumped); update_change: {"sys_id", "fields"}
    texts: tuple[str, ...] = ()  # every string the write sends, for the content rules
    change: ChangeFacts | None = None  # loaded when a rule needs it; None = unknown
    approval_ref: str | None = None  # the change number the caller says the write relies on (audit_details)
    allowed_hosts: frozenset[str] = frozenset()  # the configured integration hosts; the policy's link_hosts are added


class Violation(_Frozen):
    code: ViolationCode
    detail: str  # names fields, states, hosts or kinds; never the content itself


class ActionDecision(_Frozen):
    violations: tuple[Violation, ...] = ()

    @property
    def allowed(self) -> bool:
        return not self.violations

    def codes(self) -> tuple[str, ...]:
        return tuple(v.code for v in self.violations)


def load_action_policy(path: str | Path | None = None) -> ActionPolicy:
    """The policy at ``path``, or the packaged default. Raises ``ActionPolicyError``."""
    source = Path(path) if path is not None else files("release_copilot.policies").joinpath(DEFAULT_POLICY_FILE)
    try:
        return ActionPolicy.model_validate(yaml.safe_load(source.read_text(encoding="utf-8")))
    except yaml.YAMLError as exc:
        raise ActionPolicyError(f"the action policy is not valid YAML: {type(exc).__name__}") from None
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False))
        raise ActionPolicyError(f"invalid action policy: {problems}") from None


def jsonable(value: Any) -> Any:
    """Arguments as JSON values: models dumped, tuples as lists. What ``arguments`` rules compare against."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    return value


def texts_in(value: Any) -> tuple[str, ...]:
    """Every string in a JSON value, depth first: what a write sends, for the content rules."""
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Mapping):
        return tuple(t for v in value.values() for t in texts_in(v))
    if isinstance(value, list | tuple):
        return tuple(t for v in value for t in texts_in(v))
    return ()


_PII = RegexPiiDetector()


def pii_kinds(texts: Iterable[str]) -> tuple[str, ...]:
    """The kinds of personal data the regex detector finds in ``texts``, sorted and unique."""
    return tuple(sorted({f.kind for text in texts for f in _PII.find(text)}))


# ------------------------------------------------------------------------------------------- YOUR PART


def _approval_problem(request: ActionRequest, rule: ToolRule) -> str | None:
    """Why the approval isn't confirmed, or None. The first failing check, named, so the person reading the denied
    audit row knows whether to wait for the CAB, fix the reference, or wait for the Implement window."""
    change = request.change
    if change is None:
        return "the change could not be read, so its approval cannot be confirmed"
    if request.approval_ref != change.number:
        return f"the approval reference {request.approval_ref!r} does not name change {change.number}"
    if change.approval != "approved" and change.type != "standard":
        return f"change {change.number} is not approved (approval {change.approval!r}, type {change.type!r})"
    if rule.requires_approval and rule.change_states is not None and change.state not in rule.change_states:
        return f"change {change.number} is in state {change.state!r}; this write needs one of {list(rule.change_states)}"
    return None


def evaluate(request: ActionRequest, policy: ActionPolicy) -> ActionDecision:
    """Every rule ``request`` breaks, in the order below. Allowed = none. The contract is in tests/test_actions.py.

    1. **unknown_tool.** ``request.tool`` is not in ``policy.tools``: deny by default. That violation alone (there
       is no rule to check the rest against, and the content checks would only add noise).
    2. **bad_argument.** For each ``name -> allowed`` in ``rule.arguments`` (in the rule's order): the argument is
       missing, or its value is not one of ``allowed`` (``==``: the YAML's ``true`` matches ``True``). One violation
       per argument, naming it.
    3. **bad_field.** If ``rule.fields`` is set: every key of ``request.arguments["fields"]`` (a dict; missing = {})
       that is not in it. One violation listing them, sorted.
    4. **state_jump.** If ``rule.states`` is set and the fields include ``state`` (the target):
       the target is not a key of ``rule.states``; or the change is unknown (``request.change is None``: fail
       closed); or ``request.change.state`` is not in ``rule.states[target]``. One violation.
    5. **not_approved.** Needed when ``rule.requires_approval``, or when the fields' ``state`` is in
       ``rule.approval_states``. Confirmed only if all hold: the change is known; ``request.approval_ref`` equals
       ``request.change.number`` (the approval is for *this* change); and the change is approved
       (``approval == "approved"``) or ``type == "standard"`` (pre-approved). With ``requires_approval``, the change
       must also be in ``rule.change_states`` when that is set. One violation when any fails.
    6. **link_host.** Every URL (``URL``) in ``request.texts`` whose host is not allowed. The host is
       ``urlsplit(url).hostname`` (lowercase, no port, no ``user@``: ``https://github.com@evil.net/`` is evil.net),
       without a trailing dot. Allowed: ``request.allowed_hosts`` or ``policy.link_hosts``, exactly (a subdomain
       is a different host). A URL with no host is not allowed (host ``""``). One violation per distinct host, sorted.
    7. **mass_mention.** Any ``MASS_MENTION`` in the texts. One violation.
    8. **pii.** ``pii_kinds(request.texts)`` is not empty. One violation listing the kinds.
    """
    rule = policy.tools.get(request.tool)
    if rule is None:
        return ActionDecision(
            violations=(Violation(code="unknown_tool", detail=f"tool {request.tool!r} is not allowed"),)
        )

    violations: list[Violation] = []
    arguments = request.arguments

    for name, allowed in rule.arguments.items():
        if name not in arguments:
            violations.append(Violation(code="bad_argument", detail=f"required argument {name!r} is missing"))
        elif arguments[name] not in allowed:
            violations.append(Violation(code="bad_argument", detail=f"argument {name!r} has a disallowed value"))

    raw_fields = arguments.get("fields")
    fields_are_invalid = raw_fields is not None and not isinstance(raw_fields, Mapping)
    fields: Mapping[str, Any] = raw_fields if isinstance(raw_fields, Mapping) else {}

    if fields_are_invalid and (rule.fields is not None or rule.states is not None or rule.approval_states):
        violations.append(Violation(code="bad_field", detail="'fields' must be an object"))
    elif rule.fields is not None:
        bad_fields = sorted(str(name) for name in fields if name not in rule.fields)
        if bad_fields:
            violations.append(
                Violation(code="bad_field", detail=f"fields are not allowed: {', '.join(bad_fields)}")
            )

    if rule.states is not None and "state" in fields:
        target = fields["state"]
        allowed_from = rule.states.get(target) if isinstance(target, str) else None
        if allowed_from is None:
            violations.append(Violation(code="state_jump", detail=f"target state {target!r} is not allowed"))
        elif request.change is None:
            violations.append(
                Violation(code="state_jump", detail=f"cannot verify transition to {target!r}: current state is unknown")
            )
        elif request.change.state not in allowed_from:
            violations.append(
                Violation(
                    code="state_jump",
                    detail=f"change cannot move from {request.change.state!r} to {target!r}",
                )
            )

    target_state = fields.get("state")
    needs_approval = rule.requires_approval or target_state in rule.approval_states
    if needs_approval:
        reason = _approval_problem(request, rule)
        if reason is not None:
            violations.append(Violation(code="not_approved", detail=reason))

    allowed_hosts = {
        host.lower().rstrip(".") for host in (*request.allowed_hosts, *policy.link_hosts)
    }
    disallowed_hosts: set[str] = set()
    for text in request.texts:
        for match in URL.finditer(text):
            try:
                hostname = urlsplit(match.group()).hostname
            except ValueError:
                hostname = None
            host = (hostname or "").lower().rstrip(".")
            if not host or host not in allowed_hosts:
                disallowed_hosts.add(host)
    for host in sorted(disallowed_hosts):
        display_host = host or "<missing>"
        violations.append(Violation(code="link_host", detail=f"link host {display_host!r} is not allowed"))

    if any(MASS_MENTION.search(text) for text in request.texts):
        violations.append(Violation(code="mass_mention", detail="text contains a mass mention"))

    kinds = pii_kinds(request.texts)
    if kinds:
        violations.append(Violation(code="pii", detail=f"personal data detected: {', '.join(kinds)}"))

    return ActionDecision(violations=tuple(violations))


# ------------------------------------------------------------------------------------------------ the gate


class ActionGate:
    """Gathers the facts a write's rules need, evaluates the policy, and refuses (``ActionDenied``) or returns.

    ``integration_hosts`` are the hosts of the configured systems (their links are the evidence). ``servicenow``
    reads the change for the state and approval rules; without it, those rules fail closed.
    """

    def __init__(self, policy: ActionPolicy, *, servicenow: "ServiceNowClient | None" = None,
                 integration_hosts: Iterable[str] = ()) -> None:
        self.policy = policy
        self.servicenow = servicenow
        self.integration_hosts = frozenset(h.lower().rstrip(".") for h in integration_hosts)

    async def request(self, tool: str, arguments: Mapping[str, Any]) -> ActionRequest:
        from release_copilot.integrations.audit import current_approval_ref

        values = jsonable(dict(arguments))
        rule = self.policy.tools.get(tool)
        approval_ref = current_approval_ref()
        return ActionRequest(
            tool=tool,
            arguments=values,
            texts=texts_in(values),
            change=await self._change(rule, values, approval_ref) if rule is not None else None,
            approval_ref=approval_ref,
            allowed_hosts=self.integration_hosts,
        )

    async def _change(self, rule: ToolRule, values: dict[str, Any], approval_ref: str | None) -> ChangeFacts | None:
        """The change the rules are about: the one being updated, or the one the write's approval names.
        A ServiceNow error propagates: the write can't be checked now, which is not the same as "not allowed"."""
        if self.servicenow is None:
            return None
        if rule.states is not None or rule.approval_states:
            fields = values.get("fields") or {}
            if "state" in fields and "sys_id" in values:
                cr = await self.servicenow.get_change(str(values["sys_id"]))
                return ChangeFacts(number=cr.number, state=cr.state, approval=cr.approval, type=cr.type)
        if rule.requires_approval and approval_ref:
            from release_copilot.integrations.servicenow import Q

            found = await self.servicenow.find_changes(Q().eq("number", approval_ref))
            if len(found) == 1:
                cr = found[0]
                return ChangeFacts(number=cr.number, state=cr.state, approval=cr.approval, type=cr.type)
        return None

    async def check(self, tool: str, arguments: Mapping[str, Any]) -> ActionDecision:
        return evaluate(await self.request(tool, arguments), self.policy)

    async def enforce(self, tool: str, arguments: dict[str, Any]) -> None:
        decision = await self.check(tool, arguments)
        if decision.allowed:
            return
        details = "; ".join(f"{v.code}: {v.detail}" for v in decision.violations)
        log.warning("action policy refused %s: %s", tool, details)
        raise ActionDenied(f"the action policy refused {tool}: {details}", tool=tool, codes=decision.codes())


__all__ = [
    "CODES", "MASS_MENTION", "URL", "ActionDecision", "ActionGate", "ActionPolicy", "ActionPolicyError",
    "ActionRequest", "ChangeFacts", "ToolRule", "Violation", "evaluate", "jsonable", "load_action_policy", "pii_kinds",
    "texts_in",
]
