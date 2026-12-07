# Agents

> **In one sentence:** a supervisor graph collects the facts with code, sends four AI workers to look for
> problems in parallel, lets code check what they report, and then runs the release steps one after another.

## Why it exists

One model with every tool and every fact would be slow, expensive and easy to confuse. Splitting the work gives
each worker a small job, a few tools and its own budget, and lets code (not a model) decide what counts.

## Simple flow

1. The supervisor receives a release identity and builds the workflow graph.
2. It collects sanitized release evidence.
3. It gives eligible workers read tools and asks them for focused findings.
4. The review step may request a follow-up round; finalization checks citations and coverage.
5. Optional graph steps add risk, documents, change requests, approvals, deployment, or memory learning.
6. The graph returns a structured run result, with checkpoints when persistence is configured.

## The supervisor graph, node by node

| Node | Uses a model? | What it does |
|---|---|---|
| `collect` | no | fetches all evidence for the release (see [evidence](evidence.md)) |
| `plan` | no | starts every worker that has something to read; skips one whose sources are all down (and records a `blocked` gap) |
| `worker` × 4 | yes | each runs in parallel in its own small graph and returns a report |
| `review` | only if needed | if a finding is high or critical, asks the supervisor model for follow-up questions |
| `finalize` | no | checks every citation, sorts findings by severity, decides coverage |
| `recall`, `risk`, `document`, `change`, `approval`, `deploy`, `learn` | some | the release steps, added only when the run asks for them |

## The four workers

| Worker | Looks at | Tools (all read-only) | Budget (model / tool calls) |
|---|---|---|---|
| jira | the tickets in the release | `jira_release_issues`, `jira_get_issue` | 6 / 12 |
| change | commits and pull requests | `github_compare`, `github_commit_pull_requests` | 6 / 14 |
| quality | CI checks, security alerts, Sonar | `github_check_runs`, `github_security_alerts`, `sonar_quality` | 4 / 6 |
| deploy | Azure slots and health | `azure_slots`, `azure_health` | 4 / 6 |

Inside a worker the loop is: the model picks tools → the tools run (several at once) → the model looks at the
results → repeat until it is done or the budget is spent. Then one **reserved** final call asks for a structured
answer (summary, findings, evidence ids). Because that call is reserved, a worker that ran out of budget still
says what it found and what it could not check.

The jira worker uses LangChain's ready-made `create_agent`; the other three use a custom graph. Both were kept to
compare them (ADR 0001).

## Who sees what (context isolation)

- A worker sees only its **brief**: the release's names (fix version, branch, tag), written by code so it never
  guesses, plus a question in a follow-up round. It never sees the other workers' findings.
- The supervisor sees only the workers' **reports**, never their raw tool output.
- The checkpoint stores evidence **ids**, not raw tool output, so personal data does not end up in the database.

## The report is built by code

The model only supplies the summary and the findings. Code reads the conversation and adds the rest:

- **gaps**: tool calls that failed (and were not later retried successfully), a spent budget, an invalid answer;
- **unverified citations**: ids a finding cites that no tool in this conversation actually returned;
- **status**: `complete`, `exhausted` (budget ran out) or `no_answer`.

In `finalize`, a finding counts as **verified** only if every id it cites was really collected.

## Follow-ups: bounded by code, not by the prompt

If a finding is high or critical, `review` asks the supervisor model "who should look again at what?". Code then
accepts at most **two** requests, in **one** extra round, only for workers that ran and only about evidence ids
the run collected. Example: the quality worker finds a critical CVE; the supervisor asks the change worker which
commits touched that dependency. Follow-ups add findings but never change coverage.

## Budgets on three levels

| Level | Limit |
|---|---|
| run | 200k tokens and $1.00, checked before every model call (`BudgetGuard`) |
| worker | its model and tool call counts (table above), plus the reserved answer |
| graph | `recursion_limit` (16 steps for the supervisor), so a loop can't run forever |

If a model has no known price while a cost limit is set, the budget guard refuses: unknown cost is not zero cost.

## When things go wrong

- A source is down → a gap; the worker that needs it may be skipped.
- A tool fails → the model sees the error and may retry; otherwise it becomes a gap in the report.
- The run's budget runs out → that worker's report is `exhausted` (its partial work is lost; a known limitation).
- A bug → it raises, on purpose: bugs should be loud.

## Main connections

- Workers read through [`tools`](tools.md) and work from [`evidence`](evidence.md).
- The supervisor calls deterministic [`risk`](risk.md), [`documents`](documents.md), [`changes`](changes.md), [`approvals`](approvals.md), and [`deploy`](deploy.md) workflows as enabled.
- Run context carries correlation information and audit context through graph nodes.

## Key files

- [`supervisor.py`](../src/release_copilot/agents/supervisor.py): the graph, `build_supervisor`, `run_supervisor`
- [`workers.py`](../src/release_copilot/agents/workers.py): the four worker specs, their tools, prompts and budgets
- [`custom.py`](../src/release_copilot/agents/custom.py) / [`prebuilt.py`](../src/release_copilot/agents/prebuilt.py): the two worker implementations
- [`findings.py`](../src/release_copilot/agents/findings.py) / [`report.py`](../src/release_copilot/agents/report.py): what a worker returns, and how code builds the report
- [`followups.py`](../src/release_copilot/agents/followups.py): the follow-up rules
- [`policy.py`](../src/release_copilot/agents/policy.py): which evidence is required vs optional (coverage)
- [`budget.py`](../src/release_copilot/agents/budget.py): the run's token and cost budget
- [`context.py`](../src/release_copilot/agents/context.py): keeps a worker's conversation within its context size
- [`run.py`](../src/release_copilot/agents/run.py): run id, thread id and scenario, passed to every node
