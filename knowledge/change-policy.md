---
id: change-policy
kind: policy
title: Change management policy
version: 2026-11-12
---

# Change management policy

This policy governs every production change to the payments platform. The rules here are enforced in code by the
change policy (`change_policy.yaml`); this document is the human-readable source the change advisory board (CAB)
approves.

## Change types

A **standard change** is pre-approved: a low-risk release that proceeds without conditions, deployed through the
pipeline with a slot swap. Nobody is asked to approve it; the change request records the pre-approval.

A **normal change** is any other release. It is assessed, given a risk tier, and approved by the groups the tier
requires before the swap.

An **emergency change** fixes a production incident. It may be deployed first and approved retrospectively by the
CAB within one business day.

## Risk tiers and approval

Every normal change gets a risk tier: low, moderate, high or very high. The tier is the highest of the score tier,
the minimum tier of any rule that fired, and high when the release is blocked.

- Low and moderate: the service's support group manager approves.
- High: the support group manager and the CAB chair approve.
- Very high: the CAB approves in its weekly meeting; the release waits for it.

An approver who does not answer within the approval window is escalated to their deputy.

## Database migrations

A release that changes the database schema carries extra risk: a migration can lock a table, and it does not roll
back with the code. Every EF Core migration in a release must be listed in the release document's deployment
notes, with its rollback action.

- Additive migrations (a new table, a nullable column, an index) are left in place on rollback: the previous release
  ignores the schema it doesn't know.
- Destructive migrations (a dropped or renamed column, a changed type) are a manual rollback step for a DBA, agreed
  with the CAB before the swap.
- Index migrations on large tables must run online, before the swap, so a lock can't block writes.

## Security alerts

An open critical or high security alert (Dependabot or code scanning) blocks the release until it is fixed or
formally accepted by the security team. Medium and low alerts are listed in the release document and do not block.
A vulnerable dependency is fixed by upgrading to the patched version named in the alert.

## Quality gate and CI checks

The SonarQube quality gate must pass on the release branch, and every required CI check must succeed on the release
head commit. A failing gate or check blocks the release; re-running a flaky check is allowed once.

## Untracked commits

Every commit on the release branch must reach it through a reviewed pull request linked to a ticket. A commit pushed
without a pull request has had no review and is not traceable to a ticket, so it blocks the release until it is
reverted or reviewed in a new pull request.

## Evidence and missing data

The release must be shown to be safe from evidence. When required evidence (tickets, the diff, checks, the quality
gate, alerts, the deployment target) cannot be collected, the release is blocked. When optional evidence is
missing, the release may proceed on condition that an approver reviews what is missing.

## Deployment windows and freezes

Production releases deploy Monday to Thursday, 09:00 to 16:00 UTC. No release deploys during a change freeze: the
year-end freeze runs from 15 December to 5 January, and the CAB may declare others around major sales events.
An emergency change is the only exception to a freeze.

## Rollback requirements

Every normal change has a rollback plan before it is approved: which release a rollback puts back, how to verify
health afterwards, and what happens to each migration. A rollback is triggered automatically when health checks
breach the SLO after the swap.
