# Evidence

> **In one sentence:** code fetches every fact about a release from five systems at once, gives each fact a
> stable id, and records a *gap* for anything it could not get, so nothing later has to guess.

## Why it exists

Everything after this step (workers, risk, release notes, change request) reasons about the same facts. If those
facts were fetched by a model, two runs could see different data, and nobody could check a claim. So the facts
are collected by plain code, once, and everything else cites them by id.

## Simple flow

1. A release identity is used to query Jira, GitHub, Sonar, Azure, and ServiceNow concurrently.
2. Each source returns typed evidence; upstream failures become explicit gaps instead of discarding the whole assessment.
3. Untrusted text is sanitized, and suspicious content is recorded as withheld.
4. The result is a `ReleaseEvidence` object containing source data, gaps, and withholding metadata.
5. `EvidenceIndex` gives workers and downstream steps stable IDs for citing evidence and checking conflicts.

## What is collected

The **release identity** is three values: the service (`payments-api`), the new version (`2.4.0`) and the version
in production now (`2.3.1`). Code derives every other name from it (Jira fix version, Git branch, base tag), so a
model never picks a branch name.

`ReleaseEvidence` is grouped by the worker that reasons about it:

| Section | Contains | Required? |
|---|---|---|
| `tickets` | Jira issues in the fix version | issues: required |
| `change` | the diff between the tags; for each commit, its pull requests and reviews | both required |
| `quality` | CI checks, Dependabot and code-scanning alerts, Sonar quality gate | required |
| | Sonar measures now and for the previous release | optional |
| `deploy` | Azure slots (production, staging) | required |
| | deployment history, metrics (requests, 5xx errors, response time) | optional |
| `service` | the CMDB record, an existing change request for this release | required |
| | support group, the last 20 changes | optional |

A field that is `None` means "not known" (and there is a gap saying why). An empty list means "known, and there
are none". That difference matters: "no security alerts" and "we couldn't check" are very different answers.

## Gaps: failure as data

An `EvidenceGap` says which **section** is missing, which **source** failed, and what **kind** of gap it is:

| Kind | Meaning |
|---|---|
| `unavailable` | the source failed (down, timeout, rate limited) |
| `missing` | the source has no such data |
| `blocked` | not tried, because something it depends on is missing (no diff → no commit reviews) |
| `exhausted` | a worker ran out of budget, so its evidence may be incomplete |

Later, the coverage policy reads the gaps: a gap in a **required** section makes coverage `insufficient` (the risk
rules then block the release); a gap in an **optional** one makes it `partial` (the release may go ahead with a
condition). A gap in a section the policy doesn't know counts as required: fail closed.

## The evidence index

`EvidenceIndex` maps each id (`jira:PAY-102`, `gh:commit:1c63f6d`, …) to its item. Every citation anywhere (a
worker finding, the release notes, the risk rationale) is checked against it. Some details:

- **Same id twice, same content:** one entry.
- **One is a fuller version of the other** (the list view of a ticket vs the detail view with a description):
  keep the fuller one. That is not a conflict.
- **Really different content** (a metric read at two different times): keep the first and record a *conflict*.
- **Immutable:** merging returns a new index.
- **Fingerprint:** a hash of the content, the same whatever order items arrived in.

## How the sanitizing fits in

Fields marked `UntrustedText` (ticket descriptions, comments, commit messages, PR titles) pass the
[guard](guard.md)'s sanitizer during collection: personal data is replaced (`[email]`), and text that looks like a
prompt injection is replaced with `[withheld: suspected prompt injection]` and listed in `withheld`. Everything
downstream (workers, document, checkpoints, traces) therefore sees clean data.

## Worth remembering

- Calls run concurrently, but GitHub lookups are limited to 8 at a time to respect rate limits.
- The collector never raises for an outage. Only bugs raise.
- `docs/schemas/release-evidence.schema.json` is the JSON schema of `ReleaseEvidence`.

## Main connections

- Reads through [`integrations`](integrations.md) and sanitizes through [`guard`](guard.md).
- Feeds [`agents`](agents.md), [`risk`](risk.md), and [`documents`](documents.md).

## Key files

- [`collect.py`](../src/release_copilot/evidence/collect.py): fetches everything concurrently and turns failures into gaps
- [`model.py`](../src/release_copilot/evidence/model.py): `ReleaseIdentity`, `ReleaseEvidence`, its sections, `EvidenceGap`
- [`index.py`](../src/release_copilot/evidence/index.py): `EvidenceIndex`, merging, conflicts, fingerprint
- [`agents/policy.py`](../src/release_copilot/agents/policy.py): which sections are required or optional
