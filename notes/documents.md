# Documents

> **In one sentence:** a writer model drafts the release notes from a brief built by code, a validator checks
> every sentence against the evidence, failed sections get one targeted rewrite, and only a valid document is
> stored and published as a GitHub *draft* release.

## Why it exists

Release notes go to a change advisory board (CAB) that decides on them. A model writes fluent text, but fluent can
be wrong: an invented ticket, a wrong commit count, a missing risk. Here the model writes the prose, and code
checks every claim before anything is stored or published.

## Simple flow

1. The document graph gathers code-owned facts, release evidence, and optional knowledge guidance.
2. A writer model drafts the release document.
3. Deterministic validation checks claims, evidence references, and required content.
4. If needed, the graph requests a targeted revision, then stores the result.
5. Only a valid current document is published as a GitHub draft release.

```text
context (code) ─▶ write (model) ─▶ validate (code) ─ ok ─────────────▶ store ─▶ publish (draft)
                                        │                                ▲
                                        └─ issues ─▶ revise once ─▶ validate ─┘ (still failing: stored as rejected)
```

## What the writer sees

Only a **brief built in code**: the release's ids, the facts (counts, versions, gate status, CVE ids), the gaps,
and item titles inside an `<evidence>` block. Not ticket descriptions or comments. Workers' findings are included
only if they were verified. With the knowledge base on, it also gets the template's guidance and the policy
sections the risk step used.

## The template: what the model may change

The headings, their order and a facts table are rendered by code (`template.render`). The model writes only the
body of each section:

| Section | Every sentence must cite? |
|---|---|
| Summary | no (it sums up the sections below, which carry the citations) |
| Scope | yes |
| Changes by area | yes |
| Quality and security | yes |
| Deployment and migration notes | yes |
| Risks | yes |
| Rollback summary | no (a procedure, not a claim) |

A citation looks like `[jira:PAY-102]`, `[fact:commit_count]` or `[gap:deploy.metrics]`.

## What the validator checks

All checks are deterministic (no model):

1. **Known citations:** every cited id is evidence, a known fact, or a recorded gap of this run.
2. **Cited sentences:** every sentence in a required section cites something.
3. **No contradictions:** a sentence can't state a different count, version, gate result or CVE than the facts
   ("12 commits" when the fact says 14 fails).
4. **Risks covered:** the risks section mentions every risk the facts say it must.

Each problem names its section. The **revision** asks the writer to rewrite only the sections that failed, with
the exact problems listed; the sections that passed are kept. There is one revision (at most 2 writer calls).

## Store: every version kept

- Every document is saved in `release_documents`, **valid or rejected**: a rejected one shows what the writer got
  wrong, which the audit trail needs.
- Versions count up per release (`payments-api@2.4.0`: 1, 2, 3…).
- Saving the same content again returns the existing version ("ensure state"), so a retried step doesn't create
  copies. Same words over different evidence is a new version.

## Publish: a draft, never a published release

- The outcome is "this tag has a **draft** release with these notes", whatever GitHub had before.
- **A published release is never touched**: once people read it, a later run must not rewrite it
  (`ReleaseAlreadyPublished`).
- **Only the latest valid version** is published, so a slow older run can't overwrite a newer document.
- The [action gate](guard.md) also checks the write: only drafts, links only to known hosts, no personal data.

## When things go wrong

| Problem | Result |
|---|---|
| still invalid after the revision | stored as `rejected`, not published |
| the writer gives no valid draft, twice | `failed`, nothing stored |
| GitHub down, already published, or a newer version exists | stored, `unpublished`, with a gap |
| the action gate refuses (e.g. a link to an unknown host) | stored, `unpublished`, with a `blocked` gap |

## Main connections

- Uses [`evidence`](evidence.md), [`knowledge`](knowledge.md), and [`risk`](risk.md).
- Stores documents through [`persistence`](persistence.md).
- Publishing uses [`integrations`](integrations.md) and the outbound checks in [`guard`](guard.md).
- The [change request](changes.md) is built from the valid document's sections.

## Key files

- [`graph.py`](../src/release_copilot/documents/graph.py): the write → validate → revise → store → publish subgraph
- [`facts.py`](../src/release_copilot/documents/facts.py): the facts computed in code (counts, versions, gate, CVEs)
- [`template.py`](../src/release_copilot/documents/template.py): the fixed sections and rendering
- [`writer.py`](../src/release_copilot/documents/writer.py): the writer prompt, the brief, the revision brief
- [`claims.py`](../src/release_copilot/documents/claims.py): splitting sentences, finding citations and claims
- [`validate.py`](../src/release_copilot/documents/validate.py): the four checks
- [`store.py`](../src/release_copilot/documents/store.py): versioned storage (in memory and Postgres)
- [`publish.py`](../src/release_copilot/documents/publish.py): ensure the GitHub draft
