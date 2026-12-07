# LLM

## Simple flow

1. A caller requests a model by role, such as worker, writer, supervisor, or guard.
2. The factory reads that role's settings and creates or reuses the configured chat model.
3. Optional primary/fallback configuration handles provider availability.
4. Embedding callers use the matching embedding factory.
5. Model callbacks track token usage and cost by role and model.

## Main connections

- Provider and role choices come from [`config`](application-entrypoints.md).
- [`agents`](agents.md), [`documents`](documents.md), [`guard`](guard.md), [`knowledge`](knowledge.md), and [`memory`](memory.md) request different roles or embeddings.
- Usage data is surfaced through [`observability`](observability.md).

## Key files

- [`factory.py`](../src/release_copilot/llm/factory.py)
- [`usage.py`](../src/release_copilot/llm/usage.py)
