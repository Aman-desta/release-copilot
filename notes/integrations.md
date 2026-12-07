# Integrations

## Simple flow

1. Settings are used to construct authenticated clients for Jira, GitHub, Azure, ServiceNow, and notifications.
2. Service clients send typed requests through the shared HTTP layer.
3. The HTTP layer adds run metadata, traces requests, applies retry/breaker behavior, and maps service errors.
4. Read methods return typed domain objects; write methods are wrapped for auditing and checked by the action gate before sending.

## Main connections

- Clients are constructed and owned by [`tools`](tools.md)' `Toolbox`.
- Uses [`config`](application-entrypoints.md), [`observability`](observability.md), and [`guard`](guard.md).
- Writes and audit records connect to [`persistence`](persistence.md).

## Key files

- [`clients.py`](../src/release_copilot/integrations/clients.py)
- [`http.py`](../src/release_copilot/integrations/http.py)
- [`audit.py`](../src/release_copilot/integrations/audit.py)
- Service-specific clients are in this same folder.
