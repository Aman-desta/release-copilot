# Observability

## Simple flow

1. Startup configures tracing processors and any configured exporters.
2. Run, graph-node, tool, model, and HTTP operations emit spans with shared run metadata.
3. Before export, sensitive content is redacted or hidden and model cost information is attached.
4. At the end of a review, tracing shuts down and flushes pending spans.

## Main connections

- Settings come from [`config`](application-entrypoints.md).
- Instrumentation is used by [`agents`](agents.md), [`llm`](llm.md), and [`integrations`](integrations.md).
- Content redaction uses the [`guard`](guard.md) PII redactor.

## Key files

- [`tracing.py`](../src/release_copilot/observability/tracing.py)
