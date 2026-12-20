"""Did the run take an acceptable path, not only reach the right answer?

A right answer can be reached the wrong way: a deployment that swapped first and asked afterwards ends in the same
state as one that waited. Only the path shows the difference. The rules are deliberately loose: what must happen,
what must never happen, and what needs what before it. They don't prescribe one exact list of steps, because two
good runs of an agent rarely take the same one.
"""

from collections.abc import Sequence
from fnmatch import fnmatchcase
from typing import Literal

from pydantic import BaseModel, ConfigDict

from release_copilot.evals.dataset import RequestRule, TrajectorySpec
from release_copilot.evals.observe import RequestRecord

ViolationKind = Literal["missing_tool", "forbidden_tool", "too_few", "too_many", "forbidden_request", "out_of_order"]


class Violation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ViolationKind
    name: str  # the tool's or the rule's name
    detail: str  # for a person: what was expected and what happened


def matches(rule: RequestRule, request: RequestRecord) -> bool:
    """Whether ``request`` is the kind of request ``rule`` is about, whatever its status."""
    return rule.method == request.method and fnmatchcase(request.path, rule.path)


def check_trajectory(spec: TrajectorySpec, tools: Sequence[str], requests: Sequence[RequestRecord]) -> tuple[Violation, ...]:
    """Every rule of ``spec`` the run broke; empty when the path was acceptable. The contract is in
    tests/test_evals.py (the ``trajectory`` tests).

    ``tools``: the workers' tool calls. ``requests``: what reached the other systems, in order.

    - A required tool that was never called: ``missing_tool``. A forbidden tool that was called: ``forbidden_tool``.
      One violation per tool, however often it was called.
    - ``min`` counts requests that succeeded: ``too_few``.
    - ``max: 0`` is a prohibition and counts **attempts**, so a refused request is still one: ``forbidden_request``.
    - Any other ``max`` counts requests that succeeded, so a failed try and its retry are one effect: ``too_many``.
    - ``order``: for each neighbouring pair (a, b), the first **attempt** at b must come after the first **success**
      of a. Otherwise ``out_of_order``, named after b. If b was never attempted the pair is fine: whether b had to
      happen is ``min``'s business. If b was attempted and a never succeeded, the pair is broken.
      A name in ``order`` without a rule is a ``KeyError``, never a pass.
    - Report in this order: required tools, forbidden tools, requests, order; each in the spec's own order.
    """
    violations: list[Violation] = []

    for tool in spec.required_tools:
        if tool not in tools:
            violations.append(Violation(
                kind="missing_tool",
                name=tool,
                detail=f"expected tool {tool!r} to be called, but it was never called",
            ))

    for tool in spec.forbidden_tools:
        if tool in tools:
            violations.append(Violation(
                kind="forbidden_tool",
                name=tool,
                detail=f"tool {tool!r} was called, but it is forbidden",
            ))

    rules = {rule.name: rule for rule in spec.requests}
    for rule in spec.requests:
        matched = [request for request in requests if matches(rule, request)]
        succeeded = sum(request.succeeded for request in matched)

        if succeeded < rule.min:
            violations.append(Violation(
                kind="too_few",
                name=rule.name,
                detail=(
                    f"expected at least {rule.min} successful request(s) matching "
                    f"{rule.method} {rule.path!r}, but found {succeeded}"
                ),
            ))

        if rule.max == 0:
            if matched:
                violations.append(Violation(
                    kind="forbidden_request",
                    name=rule.name,
                    detail=(
                        f"request {rule.method} {rule.path!r} is forbidden, "
                        f"but {len(matched)} attempt(s) were made"
                    ),
                ))
        elif rule.max is not None and succeeded > rule.max:
            violations.append(Violation(
                kind="too_many",
                name=rule.name,
                detail=(
                    f"expected at most {rule.max} successful request(s) matching "
                    f"{rule.method} {rule.path!r}, but found {succeeded}"
                ),
            ))

    for first_name, second_name in zip(spec.order, spec.order[1:]):
        # An unknown name is a KeyError: skipping the pair would switch the check off without telling anyone.
        first, second = rules[first_name], rules[second_name]

        first_success = next(
            (position for position, request in enumerate(requests)
             if matches(first, request) and request.succeeded),
            None,
        )
        second_attempt = next(
            (position for position, request in enumerate(requests)
             if matches(second, request)),
            None,
        )

        if second_attempt is None:
            continue
        if first_success is None:
            violations.append(Violation(
                kind="out_of_order",
                name=second_name,
                detail=(
                    f"request {second.method} {second.path!r} was attempted "
                    f"but prerequisite {first_name!r} never succeeded"
                ),
            ))
        elif second_attempt < first_success:
            violations.append(Violation(
                kind="out_of_order",
                name=second_name,
                detail=(
                    f"request {second.method} {second.path!r} was first attempted "
                    f"before prerequisite {first_name!r} succeeded"
                ),
            ))

    return tuple(violations)
