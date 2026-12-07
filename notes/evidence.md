# Evidence

## Simple flow

1. A release identity is used to query Jira, GitHub, Sonar, Azure, and ServiceNow concurrently.
2. Each source returns typed evidence; upstream failures become explicit gaps instead of discarding the whole assessment.
3. Untrusted text is sanitized, and suspicious content is recorded as withheld.
4. The result is a `ReleaseEvidence` object containing source data, gaps, and withholding metadata.
5. `EvidenceIndex` gives workers and downstream steps stable IDs for citing evidence and checking conflicts.

## Main connections

- Reads through [`integrations`](integrations.md) and sanitizes through [`guard`](guard.md).
- Feeds [`agents`](agents.md), [`risk`](risk.md), and [`documents`](documents.md).

## Key files

- [`collect.py`](../src/release_copilot/evidence/collect.py)
- [`model.py`](../src/release_copilot/evidence/model.py)
- [`index.py`](../src/release_copilot/evidence/index.py)
