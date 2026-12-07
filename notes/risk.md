# Risk

## Simple flow

1. Evidence and release facts are converted into typed risk signals.
2. A deterministic policy engine calculates the score and returns a tier, blockers, conditions, and decision.
3. An optional model writes a human-readable rationale based on evidence citations.
4. The rationale is checked against the computed result and citations; invalid output falls back to a code-generated explanation.
5. The risk result feeds downstream change, approval, and deployment workflows.

## Main connections

- Consumes [`evidence`](evidence.md), findings from [`agents`](agents.md), and optional [`memory`](memory.md) or [`knowledge`](knowledge.md) context.
- Uses rules from [`policies`](policies.md).
- The policy engine—not the rationale model—owns the risk decision.

## Key files

- [`signals.py`](../src/release_copilot/risk/signals.py)
- [`engine.py`](../src/release_copilot/risk/engine.py)
- [`rationale.py`](../src/release_copilot/risk/rationale.py)
- [`policy.py`](../src/release_copilot/risk/policy.py)
