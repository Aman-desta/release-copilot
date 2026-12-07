# Changes

## Simple flow

1. The workflow receives an assessment, risk result, and validated document.
2. It maps those into a deterministic ServiceNow change-request draft.
3. It checks ServiceNow for an existing request, then creates or updates only when the record is still editable.
4. It links the change back to Jira and returns a structured status with any gaps.
5. Writes pass through the audit and action-policy layers before being sent.

## Main connections

- Builds on [`documents`](documents.md) and [`risk`](risk.md).
- Uses ServiceNow and Jira through [`integrations`](integrations.md).
- Outbound writes are checked by [`guard`](guard.md).

## Key files

- [`flow.py`](../src/release_copilot/changes/flow.py)
- [`mapping.py`](../src/release_copilot/changes/mapping.py)
- [`ensure.py`](../src/release_copilot/changes/ensure.py)
