# Tools

## Simple flow

1. `Toolbox` creates integration clients, the sanitizer, and the action gate.
2. It builds read/write tools and filters them by domain and access; workers normally receive read-only tools.
3. `make_tool()` validates arguments, invokes the integration function, and turns expected failures into structured tool results.
4. It sanitizes model-visible content and evidence objects, then fits the visible response to the token budget.
5. It wraps returned content as untrusted data and keeps the fuller typed evidence in a separate artifact.
6. Any client write is independently checked by the action gate and audited before it reaches the external service.

## Main connections

- Wraps [`integrations`](integrations.md) and uses [`guard`](guard.md).
- The [`agents`](agents.md) workers receive tools selected by domain and access.
- High-impact graph steps can call deterministic workflows directly rather than handing those decisions to a model.

## Key files

- [`toolbox.py`](../src/release_copilot/tools/toolbox.py)
- [`base.py`](../src/release_copilot/tools/base.py)
- Service-specific tool builders are in this same folder.
