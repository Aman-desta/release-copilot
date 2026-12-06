"""The sanitizer: every untrusted text passes it before a model, a store or an output sees it.

**One pipeline, in this order** (``check``):
1. personal data is redacted (every configured detector, overlaps resolved by ``redact_spans``);
2. the *redacted* text is scored for prompt injection: heuristics, then the classifier for long texts. Redacting
   first means the classifier, a model call like any other, never receives personal data;
3. a text whose score reaches the threshold is **quarantined**: replaced by ``WITHHELD_TEXT``, so it never
   reaches a prompt, and recorded as ``Withheld`` so the document can say what was withheld and where.

**Where it runs** (``sanitize``, a walk over domain objects that checks ``UntrustedText`` fields only):
- in ``make_tool``, on every tool result's view (what a worker model reads) and objects;
- at the end of ``collect_release_evidence``, on the whole ``ReleaseEvidence`` (what the risk step, the writer,
  the change request, notifications, memory and checkpoints are built from).
Both go through one ``Sanitizer`` per ``Toolbox``, whose cache checks each distinct text once.

**Failure direction.** A classifier that errors or times out leaves the heuristic score (recorded as such):
quarantining every long text whenever a model is down would make the copilot useless, and the other layers
(spotlighting, read-only workers, code-owned decisions) still stand. A detector that errors raises: redaction
is not optional.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

from release_copilot.config import GuardSettings
from release_copilot.guard import pii
from release_copilot.guard.injection import InjectionClassifier, heuristic_score
from release_copilot.guard.model import UNTRUSTED, WITHHELD_TEXT, Checked, Withheld
from release_copilot.guard.pii import (
    PiiDetector,
    PresidioPiiDetector,
    RegexPiiDetector,
    detect,
)

T = TypeVar("T")
CONCURRENCY = 8  # classifier calls at once


@dataclass
class Sanitizer:
    detectors: Sequence[PiiDetector] = field(default_factory=lambda: (RegexPiiDetector(),))
    classifier: InjectionClassifier | None = None
    quarantine_threshold: float = 0.8
    llm_min_chars: int = 80
    _cache: dict[str, "asyncio.Task[Checked]"] = field(default_factory=dict, repr=False)
    _limit: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(CONCURRENCY), repr=False)

    @classmethod
    def from_settings(cls, guard: GuardSettings, *, classifier: InjectionClassifier | None = None) -> "Sanitizer":
        """``classifier`` is used only when ``guard.classifier`` is ``llm`` (the caller builds it: it's a model)."""
        detectors: list[PiiDetector] = [
            RegexPiiDetector() if name == "regex" else PresidioPiiDetector(min_score=guard.presidio_min_score)
            for name in guard.pii_detectors
        ]
        return cls(
            detectors=tuple(detectors),
            classifier=classifier if guard.classifier == "llm" else None,
            quarantine_threshold=guard.quarantine_threshold,
            llm_min_chars=guard.llm_min_chars,
        )

    @classmethod
    def disabled(cls) -> "Sanitizer":
        """Detects nothing and quarantines nothing: for tests that need to see what would leak without G1."""
        return cls(detectors=(), quarantine_threshold=float("inf"))

    # --------------------------------------------------------------------------------------- one text

    def redact(self, text: str) -> str:
        """Personal data only, synchronously: for trace content and logs (``configure_tracing(redact=...)``)."""
        return pii.redact_spans(text, detect(text, self.detectors)).text

    async def check(self, text: str) -> Checked:
        """One untrusted text through the pipeline. The contract is in tests/test_guard.py.

        1. **PII first.** Redact with every detector (``detect``, then ``pii.redact_spans``). Everything after this
           step sees the redacted text only: the classifier must never receive personal data.
        2. **Heuristics** on the redacted text: ``heuristic_score`` gives the score and the signals.
        3. **Already decided?** If the heuristic score reaches ``quarantine_threshold``, the text is quarantined
           and the classifier is *not* called (it could only confirm, and it costs a model call).
        4. **The classifier**, only if there is one and the redacted text has at least ``llm_min_chars``
           characters: the score becomes ``max(heuristic, classifier)``. The classifier can raise the score,
           never lower it (it reads the attacker's text too). ``classifier`` is ``"heuristics+llm"``.
           If it raises any ``Exception``, keep the heuristic score and set ``classifier`` to
           ``"heuristics (llm failed: <ExceptionTypeName>)"``. ``check`` itself never raises for that.
           Otherwise ``classifier`` is ``"heuristics"``.
        5. **Quarantine** when ``score >= quarantine_threshold`` (inclusive).
        6. **Result.** ``text`` is ``WITHHELD_TEXT`` when quarantined, else the redacted text; ``pii`` is the
           redaction's counts; ``score``, ``signals``, ``classifier`` and ``quarantined`` as above.
        """
        redaction = pii.redact_spans(text, detect(text, self.detectors))
        redacted = redaction.text
        score, signals = heuristic_score(redacted)
        classifier_name = "heuristics"

        if (
            score < self.quarantine_threshold
            and self.classifier is not None
            and len(redacted) >= self.llm_min_chars
        ):
            try:
                classifier_score = await self.classifier.classify(redacted)
            except Exception as exc:  # noqa: BLE001  fail open: the heuristic score stands (D70)
                classifier_name = f"heuristics (llm failed: {type(exc).__name__})"
            else:
                score, classifier_name = max(score, classifier_score), "heuristics+llm"

        quarantined = score >= self.quarantine_threshold
        return Checked(
            text=WITHHELD_TEXT if quarantined else redacted,
            pii=redaction.counts,
            score=score,
            signals=signals,
            classifier=classifier_name,
            quarantined=quarantined,
        )

    async def sanitize_text(self, text: str) -> Checked:
        """``check``, at most once per distinct text (concurrent callers share one check)."""
        task = self._cache.get(text)
        if task is None:
            task = self._cache[text] = asyncio.ensure_future(self._limited(text))
        return await task

    async def _limited(self, text: str) -> Checked:
        async with self._limit:
            return await self.check(text)

    # ----------------------------------------------------------------------------------- domain objects

    async def sanitize(self, value: T, *, subject: str = "") -> tuple[T, tuple[Withheld, ...]]:
        """``value`` with every ``UntrustedText`` field (in models, lists, tuples and dict values, at any depth)
        replaced by its checked text, plus what was withheld, by (subject, field). The subject of a field is the
        evidence id of the nearest enclosing object that has one (``evidence_id``, or an ``id`` like
        ``jira:PAY-109``): a comment's withheld body is reported against its issue. Unchanged parts are the same
        objects (``is``), so sanitizing clean data copies nothing."""
        texts: set[str] = set()
        _collect(value, texts)
        checked = dict(zip(texts, await asyncio.gather(*(self.sanitize_text(t) for t in texts)), strict=True))
        withheld: dict[tuple[str, str], Withheld] = {}
        return _rebuild(value, subject, checked, withheld), tuple(sorted(withheld.values(), key=lambda w: (w.subject, w.field)))


def _untrusted(model: BaseModel) -> list[tuple[str, Any, bool]]:
    return [(name, getattr(model, name), UNTRUSTED in info.metadata) for name, info in type(model).model_fields.items()]


def _collect(value: Any, texts: set[str]) -> None:
    if isinstance(value, BaseModel):
        for _, current, untrusted in _untrusted(value):
            if untrusted and isinstance(current, str):
                if current:
                    texts.add(current)
            else:
                _collect(current, texts)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect(item, texts)
    elif isinstance(value, dict):
        for item in value.values():
            _collect(item, texts)


def _subject(model: BaseModel, inherited: str) -> str:
    for attr in ("evidence_id", "id"):
        candidate = getattr(model, attr, None)
        if isinstance(candidate, str) and ":" in candidate:
            return candidate
    return inherited


def _rebuild(value: Any, subject: str, checked: dict[str, Checked], withheld: dict[tuple[str, str], Withheld]) -> Any:
    if isinstance(value, BaseModel):
        subject = _subject(value, subject)
        changes: dict[str, Any] = {}
        for name, current, untrusted in _untrusted(value):
            if untrusted and isinstance(current, str):
                if not current:
                    continue
                result = checked[current]
                if result.quarantined:
                    key = (subject, name)
                    if key not in withheld or withheld[key].score < result.score:
                        withheld[key] = Withheld(subject=subject, field=name, score=result.score, signals=result.signals, classifier=result.classifier)
                if result.text != current:
                    changes[name] = result.text
                continue
            new = _rebuild(current, subject, checked, withheld)
            if new is not current:
                changes[name] = new
        return value.model_copy(update=changes) if changes else value
    if isinstance(value, (list, tuple)):
        items = [_rebuild(item, subject, checked, withheld) for item in value]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, dict):
        rebuilt = {k: _rebuild(v, subject, checked, withheld) for k, v in value.items()}
        return value if all(rebuilt[k] is v for k, v in value.items()) else rebuilt
    return value


__all__ = ["WITHHELD_TEXT", "Sanitizer"]
