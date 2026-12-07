# Changes

> **In one sentence:** code turns the risk result and the release notes into a ServiceNow change request, makes
> sure exactly one exists per release however many times the step runs, and comments on each Jira ticket once.

## Why it exists

A production change needs a change request: it is what approvers approve and what auditors read. Creating it by
hand is slow and inconsistent; letting a model fill it in is risky. Here every field comes from a rule in code,
so the same release always gives the same request.

## Simple flow

1. The workflow receives an assessment, risk result, and validated document.
2. It maps those into a deterministic ServiceNow change-request draft.
3. It checks ServiceNow for an existing request, then creates or updates only when the record is still editable.
4. It links the change back to Jira and returns a structured status with any gaps.
5. Writes pass through the audit and action-policy layers before being sent.

It only runs when the risk decision is not `block` and the document is valid. Otherwise it is skipped: a blocked
release raises no change request.

## How each field is filled (mapping)

| Field | Comes from |
|---|---|
| short description | `Deploy payments-api 2.4.0 to production` |
| type | `standard` only if the tier is low and the decision is plain `proceed` (no human approval needed); otherwise `normal`. Never `emergency`: that is a person's call |
| risk | the tier, as ServiceNow's code (very high = 1 … low = 4) |
| impact | the service's business criticality |
| configuration item, group | the service's CMDB record and support group |
| window | the next weekday after the evidence was collected, 19:00–20:00 UTC (from saved evidence, so a resumed run gets the same window) |
| description | the decision, factors, conditions and rationale |
| implementation / backout / test plan | fixed steps plus the document's deployment, rollback and quality sections |
| `correlation_id` | `payments-api@2.4.0`: what makes the request findable again |

Nothing per-run (run id, document version) goes in, so re-running an unchanged release produces an identical draft.

## Ensure one change request

The step asks ServiceNow **now** (by `correlation_id`), not the evidence collected earlier:

| What ServiceNow has | What happens |
|---|---|
| nothing | create it |
| a draft (New) with the same fields | `unchanged`, nothing sent |
| a draft with different fields | update only those fields |
| approval already requested | `locked`: leave it alone |
| Closed or Canceled | stop: a person decides what happens next |

**The crash case.** If `create` times out or returns 5xx, the request may still have been created. So the step
looks it up once more: found means `recovered`; not found means the error is reported. If the process dies right
after creating it, the resumed run finds it on lookup and reports `unchanged`. Result: one request, one POST.

## Link it from Jira

Each ticket in the release gets one comment naming the change request. Jira comments have no idempotency key, so
each comment ends with a fixed footer (`— posted by release-copilot · ref <digest>`). A ticket that already has a
comment with that footer is skipped. Again, the check reads Jira now, not the evidence.

## Main connections

- Builds on [`documents`](documents.md) and [`risk`](risk.md).
- Uses ServiceNow and Jira through [`integrations`](integrations.md).
- Outbound writes are checked by [`guard`](guard.md): the copilot can never set `approval`, `type` or
  `correlation_id` on an existing change.
- The change request is what [approvals](approvals.md) asks people to approve and what [deploy](deploy.md) moves
  through its states.

## Key files

- [`flow.py`](../src/release_copilot/changes/flow.py): the supervisor's `change` node
- [`mapping.py`](../src/release_copilot/changes/mapping.py): document + risk → change request draft (all rules)
- [`ensure.py`](../src/release_copilot/changes/ensure.py): find, create, update or leave alone; crash recovery
- [`jira.py`](../src/release_copilot/changes/jira.py): one comment per ticket, never twice
