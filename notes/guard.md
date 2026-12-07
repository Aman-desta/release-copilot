# Guard

## Simple flow

1. Incoming text fields marked untrusted pass through the sanitizer before they reach a model or downstream workflow.
2. PII detectors redact personal data; injection heuristics and the optional classifier score the redacted text.
3. Text above the quarantine threshold is replaced with a withheld marker and recorded as withheld.
4. Remaining tool content is spotlighted as data, not instructions; this helps but is not a guarantee by itself.
5. Separately, every configured client write reaches `ActionGate`: `evaluate` checks the tool, arguments, fields, state transitions, approvals, links, mass mentions, and PII.
6. A denied action raises `ActionDenied` before the integration write is sent.

## Main connections

- The sanitizer is used by [`tools`](tools.md) and [`evidence`](evidence.md).
- The action gate is attached to clients by the `Toolbox` and enforced in [`integrations`](integrations.md).
- Rules are loaded from [`policies`](policies.md).

## Key files

- [`sanitizer.py`](../src/release_copilot/guard/sanitizer.py)
- [`injection.py`](../src/release_copilot/guard/injection.py)
- [`pii.py`](../src/release_copilot/guard/pii.py)
- [`spotlight.py`](../src/release_copilot/guard/spotlight.py)
- [`actions.py`](../src/release_copilot/guard/actions.py)
