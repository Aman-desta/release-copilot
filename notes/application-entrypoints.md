# Application entry points

> **In one sentence:** `config.py` turns environment variables into checked settings, and `review.py` is the
> command that wires everything together and runs one release review.

## Why it exists

Every other part needs settings (URLs, tokens, model names) and someone has to build the parts and connect them.
Keeping that in two files means the rest of the code never reads environment variables or decides what to build.

## Simple flow

1. `config.py` reads environment and `.env` settings, validates them, and exposes cached application settings.
2. `review.py` parses the review request and configures tracing.
3. It creates a `Toolbox` and starts either an in-memory supervisor run or a durable run backed by Postgres.
4. The supervisor coordinates the release workflow and returns an assessment plus any requested outputs.
5. The CLI prints results; tracing is flushed when the run finishes.

## How settings work

- **Names.** Every variable starts with `RELEASE_COPILOT_`. Nested settings use a double underscore:
  `RELEASE_COPILOT_JIRA__API_TOKEN` is `settings.jira.api_token`.
- **Sections.** One section per system and concern:

  | Section | Holds |
  |---|---|
  | `jira`, `github`, `sonar`, `servicenow`, `azure` | base URL, credentials, project or repo names |
  | `notify` | Teams and Slack webhook URLs (optional) |
  | `llm` | the provider (`openai`, `azure_openai`, `litellm`, `fake`) and one model per role |
  | `tracing` | on/off, Phoenix and Langfuse endpoints, the content mode |
  | `guard` | PII detectors, the injection threshold (0.8), the classifier on/off |
  | database | `database_url`, schema (`copilot`), vector size, `env` (`local`, `test`, `prod`) |

- **Secrets stay secret.** Tokens and passwords are `SecretStr`: they print as `**********`. If settings are
  invalid, `SettingsError` lists *which* fields are wrong and why, but never the values (the original error is
  dropped on purpose, because it still holds the raw inputs).
- **Load once.** `get_settings()` is cached (`lru_cache`), so the app reads the environment one time, at startup,
  and fails fast if something is wrong.
- **Production is stricter.** When `env` is `prod`, startup refuses: raw (unredacted) trace content, integration
  URLs that are not `https://`, an insecure database connection, and mock scenarios.
- **Sizes must match.** `llm.embedding_dimensions` must equal `vector_dimensions`, because the database's
  vector column has that size.

## How the review command works

`python -m release_copilot.review` reviews one release (default: `payments-api` 2.4.0 replacing 2.3.1). Flags
turn on more of the workflow, each one building on the one before:

| Flag | Adds |
|---|---|
| (none) | collect evidence, run the workers, print the assessment |
| `--document` | write, check, store and publish the release notes (A4) |
| `--durable` | save checkpoints in Postgres, record the run, audit every write (P1) |
| `--change` | raise the ServiceNow change request and link it from Jira (A6) |
| `--approvals` | ask the approvers and wait for them (A7) |
| `--deploy` | swap, watch health, roll back on a breach (A8) |
| `--memory`, `--knowledge` | use past lessons and policy documents (P2, P3) |
| `--history`, `--replay ID` | list a run's checkpoints, or re-run from one |
| `--wake` | wake a waiting run so it re-reads the approvals (a timer runs this) |
| `--scenario NAME` | ask the mocks for a test scenario (refused in production) |

At the end it prints the trace id, so you can open the same run in Phoenix and Langfuse.

## Example

```bash
uv run python -m release_copilot.review --scenario critical_cve --document
```

This runs against the mock systems with a critical security alert planted. The quality worker reports it, the
risk rules block the release (an open critical alert is a blocker), and the notes, which list the alert
as a risk, are published as a GitHub *draft*.

## Main connections

- Configuration feeds the clients, LLM roles, guard settings, persistence, and tracing.
- `review.py` is the main command-line composition point: it connects the `Toolbox`, supervisor graph, and optional durable stores.
- `__init__.py` only identifies the Python package; it does not start application work.
- Other entry points: `python -m release_copilot.memory` (learn from past changes), `python -m
  release_copilot.knowledge` (ingest documents), `python -m release_copilot.persistence.setup` (create tables).

## Worth remembering

- `review.py` is a developer entry point. An API service (S1) and a pipeline trigger (S2) are planned.
- Run commands from the repo root, so `.env` is found.

## Key files

- [`config.py`](../src/release_copilot/config.py): settings models, production checks, `get_settings()`
- [`review.py`](../src/release_copilot/review.py): the CLI that builds and runs a review
- [`__init__.py`](../src/release_copilot/__init__.py): package marker only
