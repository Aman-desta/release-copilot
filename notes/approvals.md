# Approvals

## Simple flow

1. The approval graph receives a change request and its risk/policy context.
2. It finds the approvers and creates or reuses ServiceNow approval records.
3. It waits for a decision, checks the current ServiceNow state, and escalates overdue requests when needed.
4. It returns an approved, rejected, blocked, failed, or waiting result.
5. A webhook can wake a durable run, but the resumed workflow reads ServiceNow again instead of trusting the callback as the final decision.

## Main connections

- Uses [`changes`](changes.md), [`risk`](risk.md), ServiceNow, and notification integrations.
- Durable waiting and webhook wake-up use [`persistence`](persistence.md).

## Key files

- [`flow.py`](../src/release_copilot/approvals/flow.py)
- [`routing.py`](../src/release_copilot/approvals/routing.py)
- [`webhook.py`](../src/release_copilot/approvals/webhook.py)
