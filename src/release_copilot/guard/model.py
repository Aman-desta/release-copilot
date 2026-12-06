"""What the guard works with: the marker for untrusted fields, PII findings, check results, withheld records.

**Untrusted is a property of a field, not of a source.** A Jira issue's key, status and dates come from Jira's
own data model; its summary, description and comments were typed by people, any of whom may paste a customer's
card number or an instruction for "the AI". Fields people write are declared ``UntrustedText``; the sanitizer
walks a domain object and checks those fields only. Ids and enums pass unchanged, so citations keep working.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Untrusted:
    """The marker ``UntrustedText`` carries in its field metadata."""

    def __repr__(self) -> str:
        return "UNTRUSTED"


UNTRUSTED = Untrusted()
UntrustedText = Annotated[str, UNTRUSTED]  # text written by people: checked for PII and injection
UntrustedOptional = Annotated[str | None, UNTRUSTED]

WITHHELD_TEXT = "[withheld: suspected prompt injection]"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PiiFinding(_Frozen):
    """One detected piece of personal data: ``text[start:end]`` is a ``kind`` (email, card, ssn, phone, person...)."""

    start: int = Field(ge=0)
    end: int
    kind: str
    score: float = Field(ge=0.0, le=1.0)
    detector: str = ""


class Redaction(_Frozen):
    """A text with its personal data replaced by ``[kind]`` markers, and how many of each kind were replaced."""

    text: str
    counts: dict[str, int] = Field(default_factory=dict)


class InjectionVerdict(BaseModel):
    """The injection classifier's answer (its tool schema)."""

    score: float = Field(ge=0.0, le=1.0, description="0: plain data. 1: certainly tries to instruct an AI system.")
    reason: str = Field(description="One sentence: what in the text made you decide.")


class Checked(_Frozen):
    """The result of checking one untrusted text (``Sanitizer.check``).

    ``text`` is what may be used from now on: the redacted text, or ``WITHHELD_TEXT`` when ``quarantined``.
    ``classifier`` says what produced ``score``: ``heuristics``, ``heuristics+llm``, or
    ``heuristics (llm failed: <ErrorType>)``.
    """

    text: str
    pii: dict[str, int] = Field(default_factory=dict)
    score: float = 0.0
    signals: tuple[str, ...] = ()
    classifier: str = "heuristics"
    quarantined: bool = False


class Withheld(_Frozen):
    """A field withheld as a suspected prompt injection: kept out of every prompt, shown in the document."""

    subject: str  # the evidence id of the object it belongs to, e.g. jira:PAY-109
    field: str  # e.g. description_markdown
    score: float
    signals: tuple[str, ...] = ()
    classifier: str = "heuristics"
