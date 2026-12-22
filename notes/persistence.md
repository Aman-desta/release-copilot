# Persistence

> **In one sentence:** Postgres keeps everything that must outlive a process: LangGraph checkpoints (so a run can
> crash, or wait days for approval, and continue), a `runs` ledger, an append-only audit trail of every write,
> the release documents, the memory and the knowledge base.

## Why it exists

A release run can take days (it waits for people) and can crash in the middle of a deployment. Without saved
state, a restart would redo everything: call the models again, create a second change request, swap production
twice. With checkpoints, it continues from the last finished step and repeats nothing.

## Simple flow

1. Database settings open a shared Postgres connection pool.
2. The persistence layer creates the checkpointer and stores for runs, audits, documents, memory, and knowledge.
3. A durable release run checks existing state, then starts, resumes, waits, or refuses based on the saved checkpoint and lock.
4. Graph checkpoints and audit/run records are saved as the workflow progresses.
5. A webhook can wake an interrupted run; history and replay tools inspect prior outcomes.

## What is stored where

| Table(s) | Holds | Created by |
|---|---|---|
| checkpoints | the graph's state after every step | LangGraph's `.setup()` |
| `store`, `store_vectors` | long-term memory (lessons), with a pgvector column | LangGraph's `.setup()` |
| `runs` | one row per run: `running`, `waiting`, `succeeded`, `failed` | Alembic |
| `audit_events` | every write: `started`, `succeeded`, `failed`, `denied` (append-only) | Alembic |
| `release_documents` | every release document version, valid or rejected | Alembic |
| `knowledge_chunks` | policy/template sections, with full-text and vector columns | Alembic |

`make migrate` runs the Alembic migrations (`migrations/versions/0001`–`0005`) and LangGraph's setup. Everything
lives in the app's own schema (`copilot`). One connection pool is shared by all of it.

## Starting or continuing a run

`run_release(release)` decides what to do:

```text
take the release lock ─ held by another process ─▶ RunInProgress
        │
read the latest run + its checkpoint ─▶ plan_run (a pure function)
        never run / --rerun   ─▶ start: new run_id, new thread
        unfinished            ─▶ resume: same run_id and thread, continue from the checkpoint
        finished              ─▶ done: run nothing
        stopped at interrupt  ─▶ waiting for people (approvals)
        resumed 3 times already ─▶ refuse: a retry won't fix it
```

- **The lock** is a Postgres advisory lock per release, so two processes can never run the same release at once.
- **`plan_run` is pure** (no database, no I/O), so every case is easy to test.

## How "repeat nothing" works

Checkpoints say which steps finished. If the process dies inside a step, that step runs again on resume. So every
step that writes is written as **"ensure state"**: it asks the real system what is there before acting.

Example: the process dies inside `publish`, after GitHub created the draft. On resume, `publish` runs again,
finds the draft with the same notes, and sends nothing. Model calls repeated: none. Audit: one
`started`/`succeeded` pair with `writes=1`.

The audit trail is for **people** (on-call, auditors), not for recovery: a `started` row with no outcome honestly
says "this may have happened, check the system". Recovery always asks the system itself.

## What goes into a checkpoint (and what doesn't)

- Evidence **ids**, not raw tool output (which may hold personal data).
- A strict allowlist serializer (`checkpoint_serializer()`): only known types can be saved and loaded.

## Time travel

- `review --history`: list the latest run's checkpoints (step, what it wrote, what runs next).
- `review --replay <checkpoint_id>`: re-run from that checkpoint as the same run, forking the thread.

## Main connections

- The [`agents`](agents.md) graph uses the checkpointer.
- [`integrations`](integrations.md) records audit events; [`documents`](documents.md), [`memory`](memory.md), and [`knowledge`](knowledge.md) use their stores.
- [`review.py`](application-entrypoints.md) selects durable execution when configured.
- [Approvals](approvals.md) depend on it: waiting for days is only possible with a saved checkpoint.

## Key files

- [`postgres.py`](../src/release_copilot/persistence/postgres.py): the shared pool and `open_persistence`
- [`durable.py`](../src/release_copilot/persistence/durable.py): `plan_run`, `run_release`, `wake_release`, the lock
- [`runs.py`](../src/release_copilot/persistence/runs.py): the `runs` table; `finished(since, until)` lists the runs that succeeded in a window, for online evaluation (O4)
- [`audit.py`](../src/release_copilot/persistence/audit.py): `audit_events`, append-only
- [`history.py`](../src/release_copilot/persistence/history.py): list checkpoints, replay
- [`setup.py`](../src/release_copilot/persistence/setup.py): creates LangGraph's tables
- [`migrations/versions`](../migrations/versions): the Alembic migrations
