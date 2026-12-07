# Integrations

> **In one sentence:** one typed client per system (Jira, GitHub, SonarQube, Azure, ServiceNow, Teams/Slack),
> all sharing one HTTP layer that handles auth, retries, a circuit breaker, error mapping, auditing and the action
> gate.

## Why it exists

Every system has its own auth, its own JSON and its own ways of failing. If each part of the app talked to them
directly, every part would repeat that work and get it slightly wrong. Here it is written once, and the rest of
the app only sees clean Python objects and a small set of error types.

## Simple flow

1. Settings are used to construct authenticated clients for Jira, GitHub, Azure, ServiceNow, and notifications.
2. Service clients send typed requests through the shared HTTP layer.
3. The HTTP layer adds run metadata, traces requests, applies retry/breaker behavior, and maps service errors.
4. Read methods return typed domain objects; write methods are wrapped for auditing and checked by the action gate before sending.

## The clients

| Client | Auth | Reads | Writes |
|---|---|---|---|
| Jira | Basic (email + API token) | issues in a fix version, one issue with comments | add a comment (transition exists but the policy denies it) |
| GitHub | Bearer token | compare tags, PRs and reviews of a commit, checks, security alerts | create / update a **draft** release |
| SonarQube | Bearer token | measures, quality gate per branch | none |
| Azure | OAuth2 client credentials (token cached and refreshed) | slots, deployments, metrics | slot swap |
| ServiceNow | Basic | CMDB, change requests, approvals, groups | create / update change, request approval |
| Teams / Slack | webhook URL | none | send a card |

`clients.py` is the only place that knows which auth and headers each service uses. Jira's rich text (ADF) is
converted to and from Markdown in `adf.py`.

**Domain models** (`models.py`) keep only the fields the agents need, independent of each vendor's JSON shape.
Text that people write is marked `UntrustedText`, so the [guard](guard.md) knows what to sanitize.

## One request, step by step

```text
breaker check ─▶ auth ─▶ headers (X-Correlation-ID, X-Mock-Scenario) ─▶ send
   success ─▶ return
   error   ─▶ map to an IntegrationError ─▶ retryable, safe to repeat, within the deadline?
                 yes ─▶ wait (Retry-After, or jittered backoff) ─▶ try again
                 no  ─▶ raise
```

- **Retries.** Only for temporary failures (429, 5xx, timeouts), and only for methods that are safe to repeat
  (GET, HEAD, OPTIONS, PUT, DELETE). A POST is not retried blindly, because it could create something twice.
  `Retry-After` from the server is respected.
- **Circuit breaker, one per service.** After 5 failures in a row the breaker *opens*: calls fail at once with
  `CircuitOpenError`, without touching the network, for 30 seconds. Then it lets one trial call through
  (*half-open*); success closes it again. Only upstream failures count (5xx, timeouts), not our own 4xx mistakes.
  This protects a struggling service and stops agents wasting budget on timeouts.
- **Error taxonomy.** Every failure becomes one of a small set of `IntegrationError` types, each with a
  `retryable` flag. Code above this layer branches on the *type*, never on status codes or vendor JSON:

  ```text
  IntegrationError
  ├── AuthError                 401: bad or expired credentials
  ├── PermissionDeniedError     403
  │   └── PolicyViolationError  403 from a business rule (ServiceNow)
  │       └── ActionDenied      our own action gate refused the write (G2)
  ├── NotFoundError             404
  ├── ConflictError             409
  ├── InvalidRequestError       400 / 422: our request is wrong, never retried
  ├── RateLimitedError          429: retryable, carries retry_after
  ├── UpstreamUnavailableError  5xx, timeouts, connection failures: retryable
  ├── CircuitOpenError          breaker open: failed fast, no HTTP call
  └── OperationFailedError      a long-running operation (slot swap) ended Failed
  ```
- **Logging.** One line per attempt: service, method, the path *template*, status, attempt, duration, correlation
  id. Never query strings, bodies or headers: they can carry tokens and personal data.
- **Run context.** The correlation id (the run id) and, in tests, the mock scenario come from context variables,
  so every call inside a run carries them without passing them around.

## Writes: audited, then gated

Every write method is decorated with `@audited("system.operation")`. Inside a run, a write leaves rows in the
audit trail:

| Row | When |
|---|---|
| `started` | **before** the call; if it can't be written, the call is not made |
| `succeeded` | after it, with a short result (ids, not content) and how many HTTP writes were really sent |
| `failed` | after it, with the error type |
| `denied` | instead of all three: the action gate refused, nothing was sent |

- **Arguments are hashed, not stored**, because they can contain a whole document or personal data.
- **`writes=0`** on a `succeeded` row means the system was already in the wanted state ("ensure state" writes),
  so nothing was sent. That is how a resumed run proves it did not repeat a side effect.
- **Enforced:** during a run, a POST/PATCH/PUT/DELETE that is not inside an `@audited` method raises
  `UnauditedWrite`. A new write method someone forgot to decorate fails its first test.
- **The action gate (G2)** runs inside `@audited`, before the `started` row, for every write, in a run or not.

## Main connections

- Clients are constructed and owned by [`tools`](tools.md)' `Toolbox`.
- Uses [`config`](application-entrypoints.md), [`observability`](observability.md), and [`guard`](guard.md).
- Writes and audit records connect to [`persistence`](persistence.md).
- In tests, all of these systems are mocked by the sibling repo `release-copilot-mocks`; the app only knows base URLs.

## Key files

- [`clients.py`](../src/release_copilot/integrations/clients.py): builds each client from settings
- [`http.py`](../src/release_copilot/integrations/http.py): `ServiceClient.request`, the shared request loop
- [`retry.py`](../src/release_copilot/integrations/retry.py), [`breaker.py`](../src/release_copilot/integrations/breaker.py), [`auth.py`](../src/release_copilot/integrations/auth.py): retries, the circuit breaker, auth flows
- [`errors.py`](../src/release_copilot/integrations/errors.py): the error types
- [`audit.py`](../src/release_copilot/integrations/audit.py): `@audited`, the audit phases, the gate hook
- [`models.py`](../src/release_copilot/integrations/models.py): the typed domain objects
- [`context.py`](../src/release_copilot/integrations/context.py): correlation id and scenario in context variables
- Service-specific clients are in this same folder (`jira.py`, `github.py`, `sonar.py`, `azure.py`, `servicenow.py`, `notify.py`).
