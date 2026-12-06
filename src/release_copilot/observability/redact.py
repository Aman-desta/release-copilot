"""A basic personal-data redactor for trace content: the regexes only, applied one after another.

G1's ``Sanitizer.redact`` (all configured detectors, overlaps resolved) is the one ``review`` passes to tracing;
this one stays as the default for code paths built without a sanitizer. The patterns live in ``guard.pii``.

It masks what the mock scenarios contain (``pii_in_ticket``): email addresses, payment card numbers, US social
security numbers and phone numbers. Card candidates (13–19 digits) must pass the Luhn check, which keeps about 9 in
10 other long numbers (timestamps, ids); the rest are masked too. That false positive is the safe direction.
It is deliberately narrow: names and free-text details are not detected. ``configure_tracing(redact=...)``
takes any ``str -> str`` function.
"""

import re
from collections.abc import Callable

from release_copilot.guard.pii import CARD as _CARD
from release_copilot.guard.pii import EMAIL as _EMAIL
from release_copilot.guard.pii import PHONE as _PHONE
from release_copilot.guard.pii import SSN as _SSN
from release_copilot.guard.pii import luhn as _luhn

Redactor = Callable[[str], str]


def _card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    return "[card]" if 13 <= len(digits) <= 19 and _luhn(digits) else match.group()


def basic_redact(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _CARD.sub(_card, text)
    text = _SSN.sub("[ssn]", text)
    return _PHONE.sub("[phone]", text)
