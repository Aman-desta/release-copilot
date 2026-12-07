# Deploy

## Simple flow

1. The deployment graph checks the assessment, approved change, and deployment policy.
2. It prepares the rollout by checking production/staging slots and building a rollback plan.
3. It swaps the release into production and watches health signals.
4. If health breaches policy, it rolls back; otherwise it completes the deployment.
5. It updates the change request and sends notifications, then returns status, checks, and any gaps.

## Main connections

- Requires the relevant [`approvals`](approvals.md) and change context.
- Uses Azure and ServiceNow through [`integrations`](integrations.md).
- May use [`memory`](memory.md) lessons when planning rollback.
- Deployment decisions come from [`policies`](policies.md); writes pass through [`guard`](guard.md).

## Key files

- [`flow.py`](../src/release_copilot/deploy/flow.py)
- [`plan.py`](../src/release_copilot/deploy/plan.py)
- [`health.py`](../src/release_copilot/deploy/health.py)
