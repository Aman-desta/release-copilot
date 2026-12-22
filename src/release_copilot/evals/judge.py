"""LLM-as-a-judge (O3): one model call per document and criterion, and code that checks the answer.

The judge is a model too: it can name a sentence that doesn't exist, cite evidence it made up, or list a serious
error and still give a 5. So nothing it says is used before ``verdict_problems`` has checked it. A bad answer goes
back once with its problems. If the second one is bad too, that is a ``JudgeError``: **no score**, never a low one.
A judge that fails says nothing about the document.
"""

import asyncio
import re
from collections.abc import Iterable, Mapping
from typing import Literal, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from release_copilot.evals.document import WrittenDocument
from release_copilot.evals.rubrics import (
    BY_NAME,
    CRITERIA,
    Criterion,
    IssueKind,
    rubric_fingerprint,
    system_prompt,
)
from release_copilot.guard.spotlight import spotlight
from release_copilot.llm.factory import TRANSIENT_ERRORS

MAX_ATTEMPTS = 2
# A Literal, not int with ge/le: "minimum" and "maximum" aren't accepted in every provider's strict JSON schemas.
Score = Literal[1, 2, 3, 4, 5]


class JudgeError(RuntimeError):
    """The judge gave no usable answer. It is not a score."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class JudgeIssue(_Frozen):
    kind: IssueKind
    sentence: int | None = Field(description="The number of the sentence, or null for something missing.")
    evidence_ids: tuple[str, ...] = Field(description="Ids of the evidence that shows the issue, exactly as written. Empty if there is none.")
    detail: str = Field(description="What is wrong, in one sentence.")


# The order of the fields is the order the model writes them in: the issues and the reason come before the score, so
# the score follows from them. The other way round, the reason would only defend a number already given.
class Verdict(_Frozen):
    """The judgement of one document on one criterion."""

    issues: tuple[JudgeIssue, ...] = Field(description="Every issue found. Empty if there is none.")
    reason: str = Field(description="Why the score is what it is, in one to three sentences.")
    score: Score = Field(description="The score from the rubric.")


class Judgement(_Frozen):
    """A checked verdict: what is saved and averaged."""

    criterion: str
    score: Score
    reason: str
    issues: tuple[JudgeIssue, ...] = ()
    attempts: int = 1  # 0: nothing to judge, so the judge wasn't asked


# ------------------------------------------------------------------------------------------- YOUR PART


def verdict_problems(verdict: Verdict, criterion: Criterion, document: WrittenDocument) -> tuple[str, ...]:
    """What is wrong with the judge's answer; empty if it can be used. The contract is in tests/test_judge.py
    (the ``verdict`` tests).

    For every issue, in order:

    1. its ``kind`` is one of ``criterion.kinds``. If it isn't, report that and skip the other checks for this issue;
    2. ``contradicted`` and ``unsupported`` need a ``sentence`` from 1 to the number of sentences in
       ``document.sentences()``. ``missing`` needs ``sentence=None``: a gap has no sentence;
    3. every id in ``evidence_ids`` is in ``document.known_ids``. One problem per unknown id;
    4. ``contradicted`` has at least one evidence id: something has to say otherwise.

    Then for the whole verdict, whatever the issues looked like:

    5. a score of 5 with issues, or a score below 5 without any;
    6. a ``contradicted`` issue with a score above 3. A 5 is already reported by rule 5: don't report it twice.

    Return one message per problem. The judge gets them back to correct its answer, so each must name what to fix:
    the issue (count from 1), the wrong sentence number or id, the score. Tests check those, not the wording.
    """
    problems: list[str] = []
    sentence_count = len(document.sentences())
    known_ids = document.known_ids

    for number, issue in enumerate(verdict.issues, start=1):
        if issue.kind not in criterion.kinds:
            allowed = ", ".join(criterion.kinds)
            problems.append(
                f"Issue {number} has kind {issue.kind!r}, which is not allowed for "
                f"{criterion.name}; allowed kinds: {allowed}."
            )
            continue

        if issue.kind == "missing":
            if issue.sentence is not None:
                problems.append(
                    f"Issue {number} (missing) must have sentence=None, "
                    f"not sentence {issue.sentence}."
                )
        elif issue.sentence is None or not 1 <= issue.sentence <= sentence_count:
            problems.append(
                f"Issue {number} ({issue.kind}) refers to sentence {issue.sentence}; "
                f"valid sentence numbers are 1-{sentence_count}."
            )

        for evidence_id in issue.evidence_ids:
            if evidence_id not in known_ids:
                problems.append(f"Issue {number} cites unknown evidence id {evidence_id!r}.")

        if issue.kind == "contradicted" and not issue.evidence_ids:
            problems.append(f"Issue {number} (contradicted) must cite at least one evidence id.")

    if verdict.score == 5 and verdict.issues:
        problems.append(f"Score 5 is inconsistent with {len(verdict.issues)} reported issue(s).")
    elif verdict.score < 5 and not verdict.issues:
        problems.append(f"Score {verdict.score} is below 5 but no issues were reported.")

    contradicted = [
        number for number, issue in enumerate(verdict.issues, start=1)
        if issue.kind == "contradicted"
    ]
    if verdict.score > 3 and verdict.score != 5 and contradicted:
        numbers = ", ".join(str(number) for number in contradicted)
        problems.append(
            f"Score {verdict.score} is too high with contradicted issue(s) {numbers}; "
            "a contradiction requires a score of 3 or lower."
        )

    return tuple(problems)


# ------------------------------------------------------------------------------------------- the judge


def judge_input(document: WrittenDocument) -> str:
    """Both parts are untrusted: the evidence quotes ticket titles, and a model wrote the document from them."""
    return "\n\n".join([
        "The evidence:", spotlight(document.evidence, source="evidence"),
        "The document, with its sentences numbered:", spotlight(document.numbered(), source="document"),
    ])


def _correction(verdict: Verdict | None, problems: Iterable[str]) -> str:
    before = f"Your answer was:\n{verdict.model_dump_json()}\n\n" if verdict is not None else ""
    return before + "It can't be used:\n" + "\n".join(f"- {p}" for p in problems) + "\n\nJudge the document again and answer in full."


class Judge:
    def __init__(self, model: BaseChatModel, *, name: str, callbacks: Iterable[BaseCallbackHandler] = ()) -> None:
        self.name = name
        self.model = model
        # Claude: its structured outputs feature. Its default, a tool call, can't be forced on current Claude models.
        extra = {"method": "json_schema"} if model._llm_type == "anthropic-chat" else {}
        self._structured = model.with_structured_output(Verdict, include_raw=True, **extra)
        self._callbacks = list(callbacks)

    async def judge(self, document: WrittenDocument, criterion: Criterion) -> Judgement:
        messages: list[BaseMessage] = [SystemMessage(system_prompt(criterion)), HumanMessage(judge_input(document))]
        problems: tuple[str, ...] = ()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                answer = cast(dict, await self._structured.ainvoke(messages, {"callbacks": self._callbacks}))
            except TRANSIENT_ERRORS as exc:  # after the client's own retries. Anything else is a bug or a bad key: let it stop the command
                raise JudgeError(f"{criterion.name}: the judge can't be reached ({type(exc).__name__})") from exc
            verdict: Verdict | None = answer["parsed"] if answer["parsing_error"] is None else None
            problems = ("the answer was not a valid Verdict",) if verdict is None else verdict_problems(verdict, criterion, document)
            if verdict is not None and not problems:
                return Judgement(criterion=criterion.name, score=verdict.score, reason=verdict.reason, issues=verdict.issues, attempts=attempt)
            messages.append(HumanMessage(_correction(verdict, problems)))
        raise JudgeError(f"{criterion.name}: no usable answer after {MAX_ATTEMPTS} tries: {'; '.join(problems)}")


class Judges(Judge):
    """A judge of its own for some criteria, the default judge for the rest (D88). Each criterion goes to the
    cheapest model that passed calibration on it: a small model can check a rollback list, but weighing what an
    approver needs takes a stronger one."""

    def __init__(self, default: Judge, by_criterion: Mapping[str, Judge]) -> None:
        unknown = sorted(set(by_criterion) - set(BY_NAME))
        if unknown:
            raise ValueError(f"no such criterion: {', '.join(unknown)} (there are {', '.join(BY_NAME)})")
        self.default = default
        self.by_criterion = {c: j for c, j in by_criterion.items() if j.name != default.name}
        self.model = default.model
        self.name = routed_name(default.name, {c: j.name for c, j in self.by_criterion.items()})

    async def judge(self, document: WrittenDocument, criterion: Criterion) -> Judgement:
        return await self.by_criterion.get(criterion.name, self.default).judge(document, criterion)


def routed_name(default: str, by_criterion: Mapping[str, str]) -> str:
    """One name for the whole set, e.g. ``claude-haiku-5-5+relevance=claude-sonnet-5-5``: a calibration is of the set."""
    routes = sorted((c, m) for c, m in by_criterion.items() if m != default)
    return default + "".join(f"+{c}={m}" for c, m in routes)


Key = tuple[str, str]  # document, criterion


async def judge_all(
    judge: Judge, documents: Mapping[str, WrittenDocument], criteria: Iterable[Criterion] = CRITERIA, *, parallel: int = 4,
) -> tuple[dict[Key, Judgement], dict[Key, str]]:
    """Every document on every criterion: the judgements, and the reasons for those that have none."""
    slots = asyncio.Semaphore(parallel)
    done: dict[Key, Judgement] = {}
    failed: dict[Key, str] = {}

    async def one(key: str, document: WrittenDocument, criterion: Criterion) -> None:
        async with slots:
            try:
                done[key, criterion.name] = await judge.judge(document, criterion)
            except JudgeError as exc:
                failed[key, criterion.name] = str(exc)

    await asyncio.gather(*(one(k, d, c) for k, d in documents.items() for c in criteria))
    return done, failed


# ------------------------------------------------------------------------------------------- which judge


class JudgeInfo(_Frozen):
    """Who judged, with which rubric. Scores are comparable only when both are the same."""

    model: str
    rubric: str = Field(default_factory=rubric_fingerprint)


_FAMILIES = {"openai": r"gpt|chatgpt|o\d", "anthropic": r"claude", "google": r"gemini|gemma", "meta": r"llama", "mistral": r"mistral|mixtral|ministral"}


def model_family(model: str) -> str | None:
    """Who trained it, from its name (``anthropic/claude-...`` works too). None: can't tell, e.g. an Azure
    deployment with a name of its own."""
    name = model.lower().rsplit("/", 1)[-1]
    return next((family for family, pattern in _FAMILIES.items() if re.match(rf"(?:{pattern})(?![a-z])", name)), None)


def family_problem(judge: str, writer: str) -> str | None:
    """Why ``judge`` shouldn't judge what ``writer`` wrote, or None. Models score text from their own family higher
    than people do (self-preference), and share its blind spots."""
    ours, theirs = model_family(judge), model_family(writer)
    if ours is None or theirs is None:
        return f"can't tell whether {judge} and {writer} are from different families"
    return f"{judge} and {writer} are both {ours} models" if ours == theirs else None
