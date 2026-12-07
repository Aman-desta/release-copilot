# Memory

> **In one sentence:** when a release fails in production, a model turns the change request's notes into one
> short lesson; later releases of the same service recall the most relevant lessons and must cite them, but
> lessons never change a decision.

## Why it exists

Teams repeat mistakes because the lesson lives in someone's head or a closed ticket. Here, "release 2.3.0 rolled
back because a database migration locked a table" becomes a lesson that the next release with a migration is
reminded of, in its risk rationale and its rollback plan.

## Simple flow

1. The learner selects eligible closed, unsuccessful ServiceNow changes.
2. Notes are sanitized and redacted before a structured model call extracts a lesson.
3. The lesson is stored with its source and deduplicated so the same change is not learned twice.
4. Later releases retrieve relevant, non-expired lessons for context.
5. Lessons can inform risk rationale and rollback planning, but do not decide risk or approval.

## Two kinds of memory

| | Short-term | Long-term (this folder) |
|---|---|---|
| What | a worker's conversation | lessons from past releases |
| Lives | inside one worker run | across runs, in a store (Postgres + pgvector) |
| Managed by | `agents/context.py`: keeps the prompt, the task and the latest tool turns that fit; older turns become a one-line note | `memory/`: learn, deduplicate, recall, decay, prune |

## Learning a lesson

- **Which changes?** Only ones that are **Closed** with close code **unsuccessful** and have close notes.
- **Two ways in:** the `learn` step at the end of a run (after a failed deployment), and
  `python -m release_copilot.memory bootstrap`, which reads the service's past failed changes.
- **Redact first.** The notes are redacted before the model sees them, and the lesson is redacted again before it is
  stored. A lesson must never carry personal data.
- **Learn each change once.** A ledger (`learned_from`) records which change requests were already used, so a
  second bootstrap skips them **without** a model call.
- **Same lesson, one id.** If a new lesson is very similar (≥ 0.85) to a stored one, they are merged: the old one
  keeps its id and wording, and is marked as seen again. A plan that cited `memory:3f…` last month still points at
  the same lesson.

## Recalling lessons

At the start of the release steps (`recall`, right after `finalize`), the run searches its service's lessons with
a query built from the release (for example, it has a migration):

- at most **3** lessons;
- similarity at least **0.35**, so unrelated lessons stay out;
- **weight** = confidence × 0.5^(days since last seen ÷ 180): a lesson not seen for 6 months counts half;
  below 0.2 it is not recalled;
- not seen for **2 years**: forgotten, and `prune` deletes it.

The recalled lessons are saved in the checkpoint, so a resumed run uses the same ones.

## How lessons are used

- The **risk rationale** must cite each recalled lesson as `[memory:<id>]`. The tier was decided before the
  lessons were read, so they can't change it.
- The **rollback plan** cites them too, and its reflection check makes sure none is missing.

## Storage layout

Lessons live in a LangGraph store under namespaces, so services never mix:

- `("service", "payments-api", "lessons")`: the lessons;
- `("service", "payments-api", "learned_from")`: the ledger of changes already learned from;
- `("team", <team>, "preferences")`: reserved, nothing writes it yet.

Tests use `InMemoryStore`; real runs use `AsyncPostgresStore` with a vector index (same connection pool as the
checkpoints). If the store or the embeddings API is down, recall becomes a gap and the run continues.

## Main connections

- Reads ServiceNow through [`integrations`](integrations.md) and uses [`guard`](guard.md) and [`llm`](llm.md).
- Stores and recalls lessons through [`persistence`](persistence.md).
- Feeds context into [`risk`](risk.md) and [`deploy`](deploy.md).
- The numbers above come from the `memory` section of `change_policy.yaml` ([policies](policies.md)).

## Key files

- [`learn.py`](../src/release_copilot/memory/learn.py): which changes qualify, extracting a lesson, bootstrap, recall
- [`store.py`](../src/release_copilot/memory/store.py): reading and writing lessons, dedup, decay, prune
- [`model.py`](../src/release_copilot/memory/model.py): a lesson, its namespaces, its stable id, decay
- [`__main__.py`](../src/release_copilot/memory/__main__.py): the admin CLI: `list`, `forget <key>`, `prune`, `bootstrap`
- [`agents/context.py`](../src/release_copilot/agents/context.py): short-term memory for workers
