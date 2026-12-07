# Documents

## Simple flow

1. The document graph gathers code-owned facts, release evidence, and optional knowledge guidance.
2. A writer model drafts the release document.
3. Deterministic validation checks claims, evidence references, and required content.
4. If needed, the graph requests a targeted revision, then stores the result.
5. Only a valid current document is published as a GitHub draft release.

## Main connections

- Uses [`evidence`](evidence.md), [`knowledge`](knowledge.md), and [`risk`](risk.md).
- Stores documents through [`persistence`](persistence.md).
- Publishing uses [`integrations`](integrations.md) and the outbound checks in [`guard`](guard.md).

## Key files

- [`graph.py`](../src/release_copilot/documents/graph.py)
- [`writer.py`](../src/release_copilot/documents/writer.py)
- [`validate.py`](../src/release_copilot/documents/validate.py)
- [`publish.py`](../src/release_copilot/documents/publish.py)
