# Observability

> **In one sentence:** every run becomes one trace, a tree of spans from the run down to each HTTP request,
> tagged with the run, agent and tool, redacted before it leaves the process, and sent to Phoenix and Langfuse.

## Why it exists

A multi-agent run makes dozens of model calls, tool calls and HTTP requests in parallel. When a result looks
wrong ("why did the change worker miss that commit?"), you need to see exactly what happened, in order, with
costs. But traces contain prompts and tool output, which can contain personal data, so they must be cleaned first.

## Simple flow

1. Startup configures tracing processors and any configured exporters.
2. Run, graph-node, tool, model, and HTTP operations emit spans with shared run metadata.
3. Before export, sensitive content is redacted or hidden and model cost information is attached.
4. At the end of a review, tracing shuts down and flushes pending spans.

## What a trace looks like

```text
release_review                      run_id · thread_id · release · scenario · totals (tokens, cost, coverage)
└── supervisor
    ├── collect
    │   └── GET /rest/api/3/search/jql
    ├── plan
    ├── worker
    │   └── change_worker           agent=change
    │       ├── agent → ChatOpenAI  tokens, cost
    │       └── tools → github_compare
    │               └── GET /repos/{owner}/{repo}/compare/{base}...{head}   status, retries as events
    ├── review
    └── finalize
```

- **Where spans come from:** the root span is opened by `run_supervisor`; OpenInference's LangChain
  instrumentation adds a span for every graph, node, model and tool; `ServiceClient` adds one per HTTP request.
- **Every span knows its run.** `RunAttributeProcessor` copies the run id, thread id, release and scenario down the
  tree as each span starts, and names the agent and tool it belongs to. So you can filter any span, even an HTTP
  request, by run, release, agent or tool.
- **HTTP spans land in the right place.** OpenInference doesn't make its spans "current", so an HTTP span asks
  LangChain which run it is in, and is placed under the tool that made the request.

## Cleaning before export

`SanitizingExporter` is the last code to see a span before it leaves the process. It adds the cost to model spans,
then handles content according to `tracing.content`:

| Mode | Content (prompts, outputs, tool data) |
|---|---|
| `redacted` (default) | personal data replaced (`[email]`, …) using the [guard](guard.md)'s redactor |
| `hidden` | removed; only sizes are kept |
| `raw` | unchanged: local debugging only, **refused in production** |

Ids, names, token counts and status codes are never content, so they are always exported. If redaction itself
fails, the value becomes `[redaction failed]`, never the raw text.

## Where traces go

- **Phoenix** (Bearer auth) and **Langfuse** (Basic auth) get the same spans over OTLP, so one trace has the same
  32-hex-digit id in both. `review` prints it.
- **LangSmith** is separate: LangChain sends to it directly when `LANGSMITH_TRACING=true`, **without** our
  sanitizer, so it is refused in production.
- Locally, `make obs-up` starts the tracing backends.

## Main connections

- Settings come from [`config`](application-entrypoints.md).
- Instrumentation is used by [`agents`](agents.md), [`llm`](llm.md), and [`integrations`](integrations.md).
- Content redaction uses the [`guard`](guard.md) PII redactor.
- Separate from tracing, [integrations](integrations.md) log one line per HTTP attempt (never bodies or headers).

## Key files

- [`tracing.py`](../src/release_copilot/observability/tracing.py): `configure_tracing`, the run span, the HTTP span, `RunAttributeProcessor`, `SanitizingExporter`
- [`redact.py`](../src/release_copilot/observability/redact.py): the basic regex redactor for trace content
