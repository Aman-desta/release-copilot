# Application entry points

## Simple flow

1. `config.py` reads environment and `.env` settings, validates them, and exposes cached application settings.
2. `review.py` parses the review request and configures tracing.
3. It creates a `Toolbox` and starts either an in-memory supervisor run or a durable run backed by Postgres.
4. The supervisor coordinates the release workflow and returns an assessment plus any requested outputs.
5. The CLI prints results; tracing is flushed when the run finishes.

## Main connections

- Configuration feeds the clients, LLM roles, guard settings, persistence, and tracing.
- `review.py` is the main command-line composition point: it connects the `Toolbox`, supervisor graph, and optional durable stores.
- `__init__.py` only identifies the Python package; it does not start application work.

## Key files

- [`config.py`](../src/release_copilot/config.py)
- [`review.py`](../src/release_copilot/review.py)
- [`__init__.py`](../src/release_copilot/__init__.py)
