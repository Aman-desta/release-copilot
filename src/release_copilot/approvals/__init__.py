"""Risk-tiered approval of the release's change request, with a durable human in the loop (A7).

    routing.py   who approves, from the policy and the risk tier (code, no model)
    model.py     the request, the approvers' decisions rolled up, the step's result
    notices.py   the Teams/Slack cards: "please approve" and the SLA escalation
    flow.py      the approval subgraph: request -> wait (interrupt) -> approved | rejected
    webhook.py   POST /webhooks/servicenow: a decision in ServiceNow wakes the waiting run
"""
