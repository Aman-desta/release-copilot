"""Long-term memory (P2): lessons from past releases, kept across runs in a LangGraph store (Postgres + pgvector).

- ``model``: the lesson, its namespace and its id (``memory:<key>``, what plans and rationales cite).
- ``store``: remember (with semantic deduplication), recall (top-k by similarity and confidence), list, forget, prune.
- ``learn``: the memory writer: a closed, unsuccessful change request -> a lesson (a model's structured output,
  redacted, with its provenance). The same function runs after a run and at bootstrap over historical changes.
- ``__main__``: the admin CLI (``python -m release_copilot.memory list|forget|prune|bootstrap``).
"""
