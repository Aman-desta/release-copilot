# Persistence

## Simple flow

1. Database settings open a shared Postgres connection pool.
2. The persistence layer creates the checkpointer and stores for runs, audits, documents, memory, and knowledge.
3. A durable release run checks existing state, then starts, resumes, waits, or refuses based on the saved checkpoint and lock.
4. Graph checkpoints and audit/run records are saved as the workflow progresses.
5. A webhook can wake an interrupted run; history and replay tools inspect prior outcomes.

## Main connections

- The [`agents`](agents.md) graph uses the checkpointer.
- [`integrations`](integrations.md) records audit events; [`documents`](documents.md), [`memory`](memory.md), and [`knowledge`](knowledge.md) use their stores.
- [`review.py`](application-entrypoints.md) selects durable execution when configured.

## Key files

- [`postgres.py`](../src/release_copilot/persistence/postgres.py)
- [`durable.py`](../src/release_copilot/persistence/durable.py)
- [`history.py`](../src/release_copilot/persistence/history.py)
