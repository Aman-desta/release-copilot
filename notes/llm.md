# LLM

> **In one sentence:** one factory turns settings into a chat model per *role* (supervisor, worker, writer, judge,
> guard), adds a fallback model for outages, and a callback counts tokens and cost for every call.

## Why it exists

Different jobs need different models: a worker picking tools can use a small, cheap model; the writer of a long
document needs a stronger one. If each part of the code created its own model, changing provider or price would
mean touching everything. Here code asks for a **role**, and settings decide which model that is.

## Simple flow

1. A caller requests a model by role, such as worker, writer, supervisor, or guard.
2. The factory reads that role's settings and creates or reuses the configured chat model.
3. Optional primary/fallback configuration handles provider availability.
4. Embedding callers use the matching embedding factory.
5. Model callbacks track token usage and cost by role and model.

## The roles and their defaults

| Role | Used for | Default model |
|---|---|---|
| `supervisor` | proposing follow-up questions | `gpt-4.1-mini`, temperature 0 |
| `worker` | the four evidence workers | `gpt-4.1-mini`, temperature 0 |
| `writer` | release notes, the risk rationale, extracting memory lessons | `gpt-4.1`, fallback `gpt-4.1-mini`, 120 s timeout |
| `judge` | grading documents in the evals (see [judge](judge.md)) | `o4-mini`, a reasoning model; should be from another family than the writer. A `claude-` judge goes to Anthropic's SDK; any other can have an OpenAI-compatible endpoint and key of its own |
| `guard` | the prompt-injection classifier (small and cheap: it reads many texts) | `gpt-4.1-nano`, temperature 0 |

Embeddings (memory, knowledge): `text-embedding-3-large` at 1536 dimensions.

Providers: `openai`, `azure_openai`, `litellm` (a proxy to other vendors), or `fake` (see below). Each is set with
`RELEASE_COPILOT_LLM__PROVIDER`, and a role's model with e.g. `RELEASE_COPILOT_LLM__WRITER__MODEL`.

## Fallbacks: switch fast in an outage

`get_resilient_model(role)` wraps the primary model with the role's fallback:

- Only **temporary** errors switch to the fallback: connection errors, timeouts, rate limits, server errors. A
  400/401/403/404 does not: those are bugs or bad config, and a fallback would hide them.
- With a fallback, the primary retries only **once** (`retries_before_fallback`), so an outage switches models in
  seconds instead of waiting through every retry. The fallback keeps the full retry count (3).
- Tool binding and structured output are applied to **each** model before they are combined, so both behave the
  same.

## Tokens and cost

`UsageTracker` is a LangChain callback attached once per run; LangChain passes it to every nested model call.

- It groups tokens and dollars by **(role, model)**. The role comes from metadata the factory puts on each model;
  the model name comes from the provider's answer, so a fallback is billed as itself.
- Prices are per million tokens in `pricing.py` (e.g. `gpt-4.1-mini`: $0.40 in, $1.60 out).
- A model with no known price has unknown cost. The run budget (`BudgetGuard`, see [agents](agents.md)) then
  refuses further calls if a cost limit is set: unknown cost is not zero cost.

## The fake model (tests and offline runs)

With `provider=fake`, `FakeChatModel` replies from a script, in order. It supports tool calls and structured output,
fills in token counts (about 4 characters per token) and has a non-zero price, so usage and cost tests work. A
model name starting with `fail` raises a connection error, to test fallbacks. Tests never call a real model.

## Main connections

- Provider and role choices come from [`config`](application-entrypoints.md).
- [`agents`](agents.md), [`documents`](documents.md), [`guard`](guard.md), [`knowledge`](knowledge.md), and [`memory`](memory.md) request different roles or embeddings.
- Usage data is surfaced through [`observability`](observability.md) (cost is added to model spans) and in the run result.

## Key files

- [`factory.py`](../src/release_copilot/llm/factory.py): `get_chat_model`, `get_resilient_model`, `get_embeddings`
- [`usage.py`](../src/release_copilot/llm/usage.py): `UsageTracker`, tokens and cost by role and model
- [`pricing.py`](../src/release_copilot/llm/pricing.py): prices per million tokens
- [`fake.py`](../src/release_copilot/llm/fake.py): the scripted model for tests
