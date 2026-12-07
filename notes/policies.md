# Policies

## Simple flow

1. Packaged YAML files describe policy as data.
2. Loaders parse the YAML and validate its shape into typed policy models.
3. The risk engine reads the change policy for scoring and workflow constraints.
4. The action gate reads the action policy before client writes.
5. Invalid policy data raises an explicit load error rather than silently using a partial policy.

## Main connections

- `change_policy.yaml` is consumed by [`risk`](risk.md) and workflow components.
- `action_policy.yaml` is consumed by [`guard`](guard.md).
- Policy is deterministic configuration; models do not decide what the rules mean.

## Key files

- [`change_policy.yaml`](../src/release_copilot/policies/change_policy.yaml)
- [`action_policy.yaml`](../src/release_copilot/policies/action_policy.yaml)
- [`risk/policy.py`](../src/release_copilot/risk/policy.py)
- [`guard/actions.py`](../src/release_copilot/guard/actions.py)
