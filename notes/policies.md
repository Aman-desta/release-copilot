# Policies

> **In one sentence:** the rules the copilot follows are YAML files, checked when they load, and read by code;
> no model ever decides what a rule means.

## Why it exists

Rules change more often than code, and the people who own them (release managers, security) should be able to read
them. Keeping them as data means a rule change is a reviewed diff in one file, and the code that applies them
stays the same and stays tested.

## Simple flow

1. Packaged YAML files describe policy as data.
2. Loaders parse the YAML and validate its shape into typed policy models.
3. The risk engine reads the change policy for scoring and workflow constraints.
4. The action gate reads the action policy before client writes.
5. Invalid policy data raises an explicit load error rather than silently using a partial policy.

## The two files

### `change_policy.yaml`: how releases are judged and run

| Part | What it sets | Read by |
|---|---|---|
| `rules` | blockers, score points, minimum tiers, conditions (see [risk](risk.md)) | the risk engine |
| `score_tiers`, `block_min_tier` | points needed for each tier; the tier a blocked release gets | the risk engine |
| `approvals` | who approves each tier; the 24-hour SLA before escalation | [approvals](approvals.md) |
| `deployment` | baseline and watch times, poll interval, the SLOs, 2 breaches to roll back | [deploy](deploy.md) |
| `memory` | how similar is "the same lesson", how many to recall, how fast they fade | [memory](memory.md) |
| `knowledge` | search pool size, fusion constant, policy sections per rule | [knowledge](knowledge.md) |

Example rule:

```yaml
- id: db-migration
  reason: The release changes the database schema
  when: {signal: db_migrations}
  score: 1
```

### `action_policy.yaml`: what the copilot may write

| Part | What it sets |
|---|---|
| `link_hosts` | hosts links may point to, besides the configured integrations (github.com, docs.github.com) |
| `tools` | every allowed write; anything not listed is refused |
| per tool: `arguments` | the only allowed values (`create_release` only with `draft: true`) |
| per tool: `fields` | the fields `update_change` may change (never `approval`, `type`, `correlation_id`) |
| per tool: `states` | allowed state moves (Closed only from Implement or Review) |
| per tool: `approval_states`, `requires_approval`, `change_states` | when a confirmed approval is needed; the swap only while the change is in Implement |

## Loading: strict, all or nothing

- The YAML is parsed and validated into typed models when it loads. A typo in a signal name, an unknown operator
  or a missing field fails at startup with `ActionPolicyError` or a change-policy load error.
- There is no "use what parsed": a half-loaded policy could silently drop a blocker.
- Each file has a `version`, which is recorded with each decision (`policy_version` on the risk assessment), so
  you can always tell which rules a past decision used.

## Main connections

- `change_policy.yaml` is consumed by [`risk`](risk.md) and workflow components.
- `action_policy.yaml` is consumed by [`guard`](guard.md).
- Policy is deterministic configuration; models do not decide what the rules mean.
- The *text* of the change policy also lives in `knowledge/` as Markdown, so the risk rationale can cite the written
  rule behind each decision ([knowledge](knowledge.md)).

## Key files

- [`change_policy.yaml`](../src/release_copilot/policies/change_policy.yaml)
- [`action_policy.yaml`](../src/release_copilot/policies/action_policy.yaml)
- [`risk/policy.py`](../src/release_copilot/risk/policy.py): change policy models and loader
- [`guard/actions.py`](../src/release_copilot/guard/actions.py): action policy models and loader
