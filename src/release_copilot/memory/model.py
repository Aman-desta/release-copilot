"""A lesson: what a past release taught, where it came from, and how much to trust it now.

**Namespaces** scope what a lesson applies to: ``("service", "payments-api", "lessons")`` holds that service's
lessons, so a search never mixes services; ``("service", <svc>, "learned_from")`` is the provenance ledger (which
change requests were already learned from: bootstrap runs twice without asking a model twice);
``("team", <team>, "preferences")`` is reserved for team preferences (nothing writes it yet).

**The id is stable.** A lesson is cited as ``memory:<key>``. The key is made once, from the service and the first
change request it was learned from, and a duplicate merged into it later keeps that key and its wording: a plan
that cited ``memory:3f…`` last month still points at the same lesson.

**Confidence decays.** A lesson nobody saw again for a long time counts for less: its weight is
``confidence * 0.5 ** (days since last seen / half_life_days)``. Seeing it again (a duplicate from a new change)
refreshes it. Past ``ttl_days`` it is not recalled at all, and ``prune`` deletes it.
"""

import hashlib
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from release_copilot.evidence.model import EvidenceGap

MEMORY_PREFIX = "memory:"


def lessons_namespace(service: str) -> tuple[str, ...]:
    return ("service", service, "lessons")


def sources_namespace(service: str) -> tuple[str, ...]:
    return ("service", service, "learned_from")


def preferences_namespace(team: str) -> tuple[str, ...]:
    return ("team", team, "preferences")


def lesson_key(service: str, source_cr: str) -> str:
    """The key a new lesson gets: stable for (service, first source), so a citation never moves."""
    return hashlib.sha256(f"{service}|{source_cr}".encode()).hexdigest()[:12]


def lesson_text(summary: str, trigger: str) -> str:
    """What is embedded, for storing and for comparing: what to do, and when it applies."""
    return f"{summary} Applies when: {trigger}"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LessonDraft(_Frozen):
    """The model's answer when it reads a failed change (``learn.extract_lesson``)."""

    summary: str = Field(min_length=10, max_length=300, description="One sentence: what to do differently next time, as an instruction.")
    trigger: str = Field(min_length=3, max_length=200, description="When the lesson applies: the kind of release or change that needs it.")
    confidence: float = Field(ge=0, le=1, description="How clearly the change's notes support the lesson: 1 = stated outright.")


class Lesson(_Frozen):
    """A lesson about to be remembered: the draft plus its provenance, set by code."""

    service: str
    summary: str
    trigger: str
    evidence_ids: tuple[str, ...]  # what it rests on, e.g. ("snow:change:CHG0030012",)
    source_cr: str  # the change request it was learned from
    confidence: float = Field(ge=0, le=1)

    @property
    def text(self) -> str:
        return lesson_text(self.summary, self.trigger)


class StoredLesson(_Frozen):
    """A lesson as the store keeps it (the item's value, plus its key)."""

    key: str
    service: str
    summary: str
    trigger: str
    text: str  # the embedded field: lesson_text(summary, trigger)
    evidence_ids: tuple[str, ...]
    sources: tuple[str, ...]  # every change request it was learned from, oldest first
    confidence: float = Field(ge=0, le=1)
    created_at: datetime
    last_seen_at: datetime
    seen: int = Field(ge=1)  # how many change requests taught it

    @property
    def id(self) -> str:
        return MEMORY_PREFIX + self.key

    def value(self) -> dict[str, Any]:
        """The store item's value (JSON): everything but the key, which is the item's own."""
        return self.model_dump(mode="json", exclude={"key"})

    @classmethod
    def from_item(cls, key: str, value: Mapping[str, Any]) -> "StoredLesson":
        return cls.model_validate({**value, "key": key})

    def age_days(self, now: datetime) -> float:
        return max(0.0, (now - self.last_seen_at).total_seconds() / 86400)

    def weight(self, now: datetime, half_life_days: float) -> float:
        """The confidence, decayed by the time since the lesson was last seen."""
        return self.confidence * 0.5 ** (self.age_days(now) / half_life_days)


class Remembered(_Frozen):
    """What ``remember`` did: a new lesson, a duplicate merged into an existing one, or nothing (already known)."""

    action: Literal["created", "merged", "unchanged"]
    key: str
    similarity: float | None = None  # the duplicate's score, when it matched one


class RecalledLesson(_Frozen):
    lesson: StoredLesson
    similarity: float
    weight: float  # the decayed confidence

    @property
    def id(self) -> str:
        return self.lesson.id


class MemoryRecall(_Frozen):
    """What a run recalled (the supervisor's ``recall`` step): checkpointed, so a resumed run cites the same lessons."""

    query: str
    lessons: tuple[RecalledLesson, ...] = ()
    gaps: tuple[EvidenceGap, ...] = ()

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(r.id for r in self.lessons)


class LearnResult(_Frozen):
    """What the memory writer did with one change request."""

    status: Literal["learned", "skipped", "failed"]
    source_cr: str
    reason: str = ""
    remembered: Remembered | None = None
    gaps: tuple[EvidenceGap, ...] = ()
