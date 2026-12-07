# Memory

## Simple flow

1. The learner selects eligible closed, unsuccessful ServiceNow changes.
2. Notes are sanitized and redacted before a structured model call extracts a lesson.
3. The lesson is stored with its source and deduplicated so the same change is not learned twice.
4. Later releases retrieve relevant, non-expired lessons for context.
5. Lessons can inform risk rationale and rollback planning, but do not decide risk or approval.

## Main connections

- Reads ServiceNow through [`integrations`](integrations.md) and uses [`guard`](guard.md) and [`llm`](llm.md).
- Stores and recalls lessons through [`persistence`](persistence.md).
- Feeds context into [`risk`](risk.md) and [`deploy`](deploy.md).

## Key files

- [`learn.py`](../src/release_copilot/memory/learn.py)
- [`store.py`](../src/release_copilot/memory/store.py)
