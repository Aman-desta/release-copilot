# Agents

## Simple flow

1. The supervisor receives a release identity and builds the workflow graph.
2. It collects sanitized release evidence.
3. It gives eligible workers read tools and asks them for focused findings.
4. The review step may request a follow-up round; finalization checks citations and coverage.
5. Optional graph steps add risk, documents, change requests, approvals, deployment, or memory learning.
6. The graph returns a structured run result, with checkpoints when persistence is configured.

## Main connections

- Workers read through [`tools`](tools.md) and work from [`evidence`](evidence.md).
- The supervisor calls deterministic [`risk`](risk.md), [`documents`](documents.md), [`changes`](changes.md), [`approvals`](approvals.md), and [`deploy`](deploy.md) workflows as enabled.
- Run context carries correlation information and audit context through graph nodes.

## Key files

- [`supervisor.py`](../src/release_copilot/agents/supervisor.py)
- [`workers.py`](../src/release_copilot/agents/workers.py)
- [`findings.py`](../src/release_copilot/agents/findings.py)
- [`run.py`](../src/release_copilot/agents/run.py)
