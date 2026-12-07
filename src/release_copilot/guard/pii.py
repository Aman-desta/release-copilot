"""Personal data: detectors that find it, and ``redact_spans`` that replaces what they found.

**Several detectors, one redaction.** Regexes are exact for formats (an email, a Luhn-valid card number, an SSN);
Presidio's NER finds what has no format (a customer's name). They disagree at the edges: on the ``pii_in_ticket``
ticket Presidio finds the phone number without its ``+1``, the regex finds it with it, and a third finding can
overlap both. So detectors only *report* spans, and ``redact_spans`` resolves the overlaps once: replacing spans
one detector at a time would shift the offsets the next one reported.

**What Presidio taught us** (spaCy ``en_core_web_sm``, on the scenario's texts): it finds "Maria Gonzalez" as a
person (0.85) but also "Footer" (a capitalised first word); it rejects ``078-05-1120`` as an SSN (a well-known
invalid number) and reports it as a phone at 0.4; it tags ids and dates as ``DATE_TIME``. Hence: Presidio only
for the entity types in ``PRESIDIO_KINDS``, above ``min_score``, and always alongside the regexes. A false
positive costs a word of context; a false negative leaks a customer's data, so the union of detectors is right.
"""

import re
from collections.abc import Iterable, Sequence
from typing import Any, Protocol

from release_copilot.guard.model import PiiFinding, Redaction

# The top-level domain must be letters: "payments-api@2.4.0" (a correlation id) is not an email address (G2 found it).
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# A phone number needs separators or a +country code: a bare run of digits is far more often an id or a timestamp.
PHONE = re.compile(r"(?<![\w-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}\b")

# Presidio entity type -> our kind. Everything else (DATE_TIME, NRP, LOCATION, URL...) is ignored: noisy on tickets.
PRESIDIO_KINDS = {
    "PERSON": "person",
    "EMAIL_ADDRESS": "email",
    "PHONE_NUMBER": "phone",
    "CREDIT_CARD": "card",
    "US_SSN": "ssn",
    "IBAN_CODE": "iban",
    "IP_ADDRESS": "ip",
    "US_BANK_NUMBER": "bank",
    "US_PASSPORT": "passport",
    "US_DRIVER_LICENSE": "license",
}


def luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


class PiiDetector(Protocol):
    name: str

    def find(self, text: str) -> list[PiiFinding]: ...


class RegexPiiDetector:
    """Formats: emails, Luhn-valid 13–19 digit cards, US SSNs, phone numbers with separators."""

    name = "regex"

    def find(self, text: str) -> list[PiiFinding]:
        found = [self._finding(m, "email", 1.0) for m in EMAIL.finditer(text)]
        for m in CARD.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if 13 <= len(digits) <= 19 and luhn(digits):
                found.append(self._finding(m, "card", 1.0))
        found += [self._finding(m, "ssn", 0.9) for m in SSN.finditer(text)]
        found += [self._finding(m, "phone", 0.8) for m in PHONE.finditer(text)]
        return found

    def _finding(self, match: re.Match[str], kind: str, score: float) -> PiiFinding:
        return PiiFinding(start=match.start(), end=match.end(), kind=kind, score=score, detector=self.name)


class PresidioPiiDetector:
    """Presidio's analyzer on spaCy's small English model. Optional: ``uv add presidio-analyzer`` and the
    ``en_core_web_sm`` model. The analyzer is built once per process (loading spaCy takes a fraction of a second)."""

    name = "presidio"
    _analyzer: Any = None

    def __init__(self, *, min_score: float = 0.5, model: str = "en_core_web_sm") -> None:
        self.min_score, self.model = min_score, model
        self._engine()  # fail at startup, not on the first ticket

    def _engine(self) -> Any:
        if PresidioPiiDetector._analyzer is None:
            try:
                from presidio_analyzer import AnalyzerEngine  # pyright: ignore[reportMissingImports]  (optional)
                from presidio_analyzer.nlp_engine import NlpEngineProvider  # pyright: ignore[reportMissingImports]
            except ImportError as exc:
                raise RuntimeError(
                    "the presidio PII detector needs presidio-analyzer and a spaCy model: "
                    "uv add presidio-analyzer, plus en_core_web_sm; or set guard.pii_detectors to [\"regex\"]"
                ) from exc
            nlp = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": self.model}],
            }).create_engine()
            PresidioPiiDetector._analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
        return PresidioPiiDetector._analyzer

    def find(self, text: str) -> list[PiiFinding]:
        results = self._engine().analyze(text=text, language="en", entities=list(PRESIDIO_KINDS))
        return [
            PiiFinding(start=r.start, end=r.end, kind=PRESIDIO_KINDS[r.entity_type], score=min(1.0, r.score), detector=self.name)
            for r in results if r.entity_type in PRESIDIO_KINDS and r.score >= self.min_score
        ]


def detect(text: str, detectors: Iterable[PiiDetector]) -> list[PiiFinding]:
    """Every detector's findings, unresolved (``redact_spans`` resolves overlaps)."""
    return [finding for detector in detectors for finding in detector.find(text)]


# ------------------------------------------------------------------------------------------- YOUR PART


def _winner(group: Sequence[PiiFinding]) -> str:
    """The kind of a merged span: best score, then the longer finding, then alphabetical."""
    return min(group, key=lambda f: (-f.score, -(f.end - f.start), f.kind)).kind


def redact_spans(text: str, findings: Sequence[PiiFinding]) -> Redaction:
    """``text`` with every finding replaced by ``[kind]``, overlaps resolved. The contract is in tests/test_guard.py.

    1. **Bounds.** A finding with ``end <= start`` is ignored (an empty match). A finding outside the text
       (``start < 0`` or ``end > len(text)``) is a detector bug: raise ``ValueError``.
    2. **Overlaps merge.** Two findings overlap when ``a.start < b.end and b.start < a.end``. Overlapping findings
       become one span covering their union, transitively (A overlaps B and B overlaps C: one span, even if A and C
       don't overlap). Findings that only touch (``a.end == b.start``) stay separate.
    3. **The merged span's kind** is the kind of its highest-scoring finding; on a tie, the longer finding's; on a
       tie again, the alphabetically first kind. Deterministic whatever order the detectors reported in.
    4. **Replacement.** Each span becomes ``[kind]``; text outside the spans is unchanged.
    5. **Counts.** ``counts[kind]`` is the number of spans replaced with that kind (after merging). No findings:
       the same text and ``{}``.
    """
    valid: list[PiiFinding] = []
    for finding in findings:
        if finding.end <= finding.start:
            continue
        if finding.start < 0 or finding.end > len(text):
            raise ValueError(
                f"PII finding is outside the text: {finding.start}:{finding.end} "
                f"for text of length {len(text)}"
            )
        valid.append(finding)

    if not valid:
        return Redaction(text=text, counts={})

    ordered = sorted(valid, key=lambda finding: (finding.start, finding.end))
    spans: list[tuple[int, int, str]] = []

    group = [ordered[0]]
    group_start = ordered[0].start
    group_end = ordered[0].end

    for finding in ordered[1:]:
        if finding.start < group_end:  # overlap
            group.append(finding)
            group_end = max(group_end, finding.end)
            continue

        spans.append((group_start, group_end, _winner(group)))
        group = [finding]
        group_start = finding.start
        group_end = finding.end

    spans.append((group_start, group_end, _winner(group)))

    parts: list[str] = []
    counts: dict[str, int] = {}
    cursor = 0

    for start, end, kind in spans:
        parts.extend([text[cursor:start], f"[{kind}]"])
        counts[kind] = counts.get(kind, 0) + 1
        cursor = end

    parts.append(text[cursor:])
    return Redaction(text="".join(parts), counts=counts)
