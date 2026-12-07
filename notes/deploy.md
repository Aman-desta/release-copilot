# Deploy

> **In one sentence:** once approved, the copilot checks it is safe to start, writes a rollback plan into the
> change request, swaps the release into production, watches health against a baseline, and swaps back on its
> own if production gets worse.

## Why it exists

Most bad releases look fine in staging and fail under real traffic. Catching that quickly and rolling back without
waiting for a person limits the damage. But an automatic rollback on a guess is also dangerous, so the rules for
"healthy", "breached" and "don't know" are strict and written down.

## Simple flow

1. The deployment graph checks the assessment, approved change, and deployment policy.
2. It prepares the rollout by checking production/staging slots and building a rollback plan.
3. It swaps the release into production and watches health signals.
4. If health breaches policy, it rolls back; otherwise it completes the deployment.
5. It updates the change request and sends notifications, then returns status, checks, and any gaps.

## The steps (each one is its own node)

| Node | Does |
|---|---|
| `deploy_prepare` | approved (or standard)? change still open? staging runs a build of this version? take 30 min of production metrics as the **baseline**; build and check the **rollback plan**; write it to the change; move the change to Implement |
| `deploy_swap` | ensure production runs the new release (Azure slot swap: staging ↔ production) |
| `deploy_watch` | check health now, then every 60 s for 30 min |
| `deploy_rollback` | ensure production runs the previous release again; send a card |
| `deploy_close` | close the change as successful or unsuccessful, with notes |

**Why separate nodes?** A swap is a toggle: doing it twice undoes it. Each node's result is saved before the next
starts, and the swap is written as "ensure production runs X". So a crash during the watch re-runs the watch,
never the swap.

## What "healthy" means (from `change_policy.yaml`)

| Check | Limit |
|---|---|
| error rate (HTTP 5xx / requests) | under 1% |
| mean response time | within 20% of the baseline |
| response time, absolute | never above 1 second |
| traffic | at least 100 requests, otherwise the check is `unknown` |

A check is `healthy`, `breached` or `unknown`. **Two breaches in a row** trigger a rollback: one bad minute is
noise, two is the release. `unknown` (too little traffic, a missing metric) is neither: the step won't close the
change as successful or roll back on a guess. It sends a card and leaves the change in Implement for a person.

## The rollback plan

Built in code **before** the swap:

- the release to swap back to (what production runs now);
- each database migration in the diff: an **additive** one (`Add…`, `Create…`) stays in place on rollback; any
  other needs a **manual** step. A migration it can't classify fails closed;
- how to verify the rollback, the service's past failed changes, and recalled [memory](memory.md) lessons, cited as
  `[memory:<id>]`.

Then **reflection** (`reflect_plan`) re-reads the *written* plan against the evidence: does it name the release to
go back to, every migration, a manual step for each non-additive one, and every lesson? Any gap blocks the
deployment. The written text is what the CAB approves, so that is what is checked.

## Example (`failed_deploy` scenario)

Staging looks fine at low traffic. After the swap, production's 5xx rate is 12%: breached (1). A minute later,
still high: breached (2). The copilot swaps back to 2.3.1, sends a "Rolled back" card, and closes the change as
unsuccessful with notes. [Memory](memory.md) later turns that failure into a lesson.

## Outcomes

The step records where it got to (`DeployStep`). The final ones:

| Outcome | Meaning | Card? |
|---|---|---|
| `skipped` | nothing to deploy: not approved yet, no change request, or already closed | no |
| `blocked` | the rollback plan is incomplete, or staging doesn't run this release: nothing changed | no |
| `deployed` | healthy, and the change is closed successful | no |
| `failed` | the swap failed or was refused: production still runs the previous release | yes |
| `unknown` | a swap was accepted but its outcome is unknown: a person must look first | yes, critical |
| `unverified` | the watch ended without usable metrics: no automatic decision | yes |
| `rolled_back` | production runs the previous release again | yes |
| `rollback_failed` | the swap back failed: production may still run the bad release | yes, critical |

In between, the step passes through `ready`, `swapped`, `healthy` and `breached`, each saved before the next node.

## Main connections

- Requires the relevant [`approvals`](approvals.md) and change context.
- Uses Azure and ServiceNow through [`integrations`](integrations.md).
- May use [`memory`](memory.md) lessons when planning rollback.
- Deployment decisions come from [`policies`](policies.md); writes pass through [`guard`](guard.md). The gate
  re-checks with ServiceNow that the change is approved and, for the swap, in Implement. The rollback swap is gated
  too, so if ServiceNow can't be read at that moment, production isn't swapped back (a known limitation).

## Key files

- [`flow.py`](../src/release_copilot/deploy/flow.py): the deploy subgraph and its nodes
- [`plan.py`](../src/release_copilot/deploy/plan.py): the rollback plan and its reflection check
- [`health.py`](../src/release_copilot/deploy/health.py): the baseline and one health check
- [`model.py`](../src/release_copilot/deploy/model.py): what the step records (saved between nodes)
- [`notices.py`](../src/release_copilot/deploy/notices.py): the cards and their severity
