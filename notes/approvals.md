# Approvals

> **In one sentence:** code decides who must approve the change request (from the risk tier), asks them in
> ServiceNow, and waits, for days if needed, in a way that survives restarts and can't be fooled by a fake
> "approved" message.

## Why it exists

A risky release needs a person's yes. That yes may come in five minutes or two days, and the process that asked
may have restarted ten times since. The approval step has to wait safely, notice the answer whenever it comes,
and never treat anything except ServiceNow itself as the answer.

## Simple flow

1. The approval graph receives a change request and its risk/policy context.
2. It finds the approvers and creates or reuses ServiceNow approval records.
3. It waits for a decision, checks the current ServiceNow state, and escalates overdue requests when needed.
4. It returns an approved, rejected, blocked, failed, or waiting result.
5. A webhook can wake a durable run, but the resumed workflow reads ServiceNow again instead of trusting the callback as the final decision.

## Who approves (routing)

| Situation | Approvers |
|---|---|
| risk blocks, or there is no change request | nobody: the step ends as `blocked` / `skipped` |
| **standard** change (low risk, no conditions) | nobody: pre-approved (`not_required`) |
| normal change, tier `low` (only with conditions) or `moderate` | the manager of the service's own support group |
| normal change, tier `high` or `very_high` | the managers of the Change Advisory Board and Application Security |

The routes live in `change_policy.yaml`. If a group doesn't exist or has no manager, the step **fails closed**
(`ApproverNotFound`): asking nobody would look like an approval nobody gave.

One approval record is created per manager (or reused if it already exists), and a Teams card asks them to look.

## How the wait works

```text
approval_wait: read the approval records from ServiceNow
   all approved                       ─▶ approved
   any rejected                       ─▶ rejected (the change goes back to New)
   pending, past the 24h SLA, not yet escalated ─▶ send one escalation card, mark escalated, read again
   pending                            ─▶ interrupt(): the run stops and is saved as "waiting"
```

`interrupt()` is LangGraph's way to pause a graph. With a Postgres checkpointer, the pause is saved, the process
can exit, and the run continues later in a different process.

## Waking up

Two things can wake a waiting run:

- **The ServiceNow webhook** (`POST /webhooks/servicenow`): an approver decided.
- **The SLA timer** (`review --wake`, run by a cron): to check for escalation and decisions made while nothing
  was listening.

Both just say "look again". The wake value is **ignored**; `approval_wait` reads ServiceNow every time. So:

- a forged "approved" callback changes nothing;
- the same callback twice is a no-op (the run is no longer waiting);
- a decision made while no process was running is still found.

## Why escalation is its own pass

When a paused node resumes, it runs again **from its first line**. If the escalation card were sent in the same
pass as `interrupt()`, every resume would send it again. So escalation returns `escalated = true` (which is
saved), and the loop comes straight back to wait.

## Main connections

- Uses [`changes`](changes.md), [`risk`](risk.md), ServiceNow, and notification integrations.
- Durable waiting and webhook wake-up use [`persistence`](persistence.md).
- [Deploy](deploy.md) runs only after `approved` or `not_required`; the [action gate](guard.md) checks the approval
  again with ServiceNow at the moment of each deploy write.

## Key files

- [`flow.py`](../src/release_copilot/approvals/flow.py): the approval subgraph (`approval_request`, `approval_wait`)
- [`routing.py`](../src/release_copilot/approvals/routing.py): who approves, by tier and policy
- [`model.py`](../src/release_copilot/approvals/model.py): what the step records (saved while it waits)
- [`notices.py`](../src/release_copilot/approvals/notices.py): the "please approve" and escalation cards
- [`webhook.py`](../src/release_copilot/approvals/webhook.py): the endpoint that wakes a waiting run
- [`persistence/durable.py`](../src/release_copilot/persistence/durable.py): `wake_release`
