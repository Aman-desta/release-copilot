---
id: runbook-migrations
kind: runbook
title: EF Core migrations runbook
version: 2026-11-18
---

# EF Core migrations runbook

How the payments services change their database schema safely with EF Core migrations.

## Additive and destructive migrations

An additive migration only adds schema: a table, a nullable column, an index. It is safe to leave in place when the
code rolls back. A destructive migration drops, renames or retypes something the previous release still uses.

## Online index creation

Create indexes on large tables online, so the table stays writable: use `CREATE INDEX CONCURRENTLY` in a raw SQL
migration step, outside a transaction. Run it before the swap, not during it. An offline index build takes a lock
that blocks writes for the whole build.

## Expand and contract

Make destructive changes in two releases. Expand: add the new column and write to both. Contract, in a later
release: stop using the old column, then drop it. Each release is then additive for the one before it.

## Lock timeouts

Set a lock timeout on migration sessions (`SET lock_timeout = '5s'`), so a migration that can't get its lock fails
fast instead of queueing every write behind it. Retry it outside peak hours.
