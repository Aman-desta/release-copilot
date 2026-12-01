---
id: runbook-slot-swap
kind: runbook
title: Slot swap and rollback runbook
version: 2026-11-20
---

# Slot swap and rollback runbook

Production releases deploy to the staging slot of the App Service and go live with a slot swap. This runbook is the
procedure the deployment step follows, and what an on-call engineer does by hand.

## Before the swap

Deploy the release to the staging slot and warm it up: send production-like requests until p95 latency is stable,
so the swap does not move cold instances into production. Check that pending migrations have run.

## Swapping

Swap the staging slot into production. The swap is atomic for traffic; the previous release keeps running in the
staging slot, which is what makes a rollback fast.

## Health verification

After the swap, watch the production slot's Http5xx rate and p95 latency against the SLO for the verification
window. Compare with the baseline from before the swap. Unknown metrics count as a failed check, never as healthy.

## Rolling back

When health checks breach the SLO, swap back: the staging slot still runs the previous release, so a second swap
restores it in seconds. Verify health again after the rollback swap, then close the change request as unsuccessful
with what happened in the close notes.

### Migrations after a rollback

A rollback swap restores the code, not the database. Leave additive migrations in place. A destructive migration is
reversed by a DBA as a manual step, after the code is rolled back and with the CAB's agreement.
