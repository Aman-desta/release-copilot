"""The ServiceNow change request for a release (story A6): mapped in code, raised idempotently, linked back to Jira.

    mapping.py   the document and the risk assessment -> a ``ChangeRequestDraft`` (deterministic, no model)
    ensure.py    "make sure this release has exactly one change request with these fields" (query, then create/update)
    jira.py      a comment on each ticket in scope with the change number, once per ticket
    flow.py      the supervisor's ``change`` node: when to raise one, and what the run reports
"""
