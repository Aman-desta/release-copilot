# Release Copilot flow notes

Short, code-oriented guides to the main folders under `src/release_copilot/`. Each note explains one part in plain
words: what it is for, how it works step by step, what happens when something goes wrong, and why it was built
that way. These notes are the map of how a run executes; for the reasons behind each decision, read the design
docs (decisions D1–D106) and the ADRs in [`docs/adr`](../docs/adr).

## What the copilot does, in one paragraph

You give it a release (`payments-api` 2.4.0, replacing 2.3.1). It collects every fact about that release from
Jira, GitHub, SonarQube, Azure and ServiceNow, lets four AI workers look for problems in parallel, and decides
the risk with fixed rules. It writes release notes that cite their sources, raises a ServiceNow change request,
asks the right people to approve it, and waits (for days if needed). Then it deploys, watches production and
rolls back on its own if production gets worse. Along the way it remembers what past failed releases taught it.

## Three ideas that explain most of the design

1. **Facts come from code; judgment comes from models.** Code fetches the data and makes every decision that
   matters (risk tier, who approves, when to roll back). Models only interpret and explain, and code checks
   their output before it counts.
2. **Failure is data.** A service that is down, a budget that runs out or a bad model answer becomes a *gap*
   (a record that says what is missing and why), not a crash. Only real bugs raise exceptions.
3. **Nothing from outside is trusted.** Text written by people (tickets, commits) is cleaned before a model
   sees it, and every write to another system is checked against rules before it is sent.

## Overall flow

1. [Application entry points](application-entrypoints.md) load configuration and start a release review.
2. [Tools](tools.md) and [integrations](integrations.md) collect data from enterprise systems.
3. [Evidence](evidence.md) assembles the results; [guard](guard.md) sanitizes untrusted text and checks writes.
4. [Agents](agents.md) coordinate workers and deterministic workflow steps.
5. [Risk](risk.md), [documents](documents.md), [changes](changes.md), [approvals](approvals.md), and [deploy](deploy.md) perform the requested release work.
6. [Persistence](persistence.md), [observability](observability.md), [memory](memory.md), and [knowledge](knowledge.md) provide durable state, diagnostics, and reusable context.

```text
review.py ─▶ supervisor graph
              collect ─▶ plan ─▶ workers (parallel) ─▶ review ─▶ finalize
                                                                   │
              recall (memory) ─▶ risk ─▶ document ─▶ change ─▶ approval ─▶ deploy ─▶ learn
                                                                  (waits for people)
every write ─▶ @audited ─▶ action gate ─▶ the other system
```

## Words you will see everywhere

| Word | Meaning |
|---|---|
| **evidence** | everything known about the release, fetched by code; each item has an id like `jira:PAY-102` |
| **gap** | a recorded "we don't know this, and here is why" (`unavailable`, `blocked`, `exhausted`, …) |
| **coverage** | `complete`, `partial` or `insufficient`: how much of the needed evidence the run has |
| **finding** | a problem a worker reports, with a severity and the evidence ids it cites |
| **citation** | an evidence id in square brackets, like `[jira:PAY-102]`; code checks every one |
| **node / graph** | a step / a set of steps in LangGraph; the supervisor is a graph of nodes |
| **checkpoint** | the saved state after a step, so a crashed or waiting run can continue later |
| **policy** | rules written as YAML data, read by code (never decided by a model) |

## Components

| Note | In one line |
|---|---|
| [agents](agents.md) | the supervisor graph and the four AI workers |
| [approvals](approvals.md) | asking the right people to approve, and waiting for them safely |
| [changes](changes.md) | exactly one ServiceNow change request per release |
| [deploy](deploy.md) | swap to production, watch health, roll back automatically |
| [documents](documents.md) | release notes written by a model, every claim checked by code |
| [evals](evals.md) | running every scenario many times, scoring it, comparing two configurations; the CI gate and watching production (O4) |
| [evidence](evidence.md) | collecting all facts about a release, with gaps for what failed |
| [guard](guard.md) | cleaning incoming text and checking every outgoing write |
| [integrations](integrations.md) | the HTTP clients for Jira, GitHub, Sonar, Azure, ServiceNow, Teams/Slack |
| [judge](judge.md) | a second model scores the documents, and how we know whether to believe it |
| [knowledge](knowledge.md) | searching policy and template documents to cite them |
| [llm](llm.md) | which model each role uses, fallbacks, token and cost tracking |
| [memory](memory.md) | lessons learned from past failed releases |
| [mcp_servers](mcp_servers.md) | the tools, the knowledge files and a release-notes prompt served over MCP, with bearer tokens; and the agents as MCP clients (M2) |
| [observability](observability.md) | tracing every run, redacted, to Phoenix and Langfuse |
| [persistence](persistence.md) | Postgres: checkpoints, run records, the audit trail |
| [policies](policies.md) | the YAML rule files and how they are loaded |
| [risk](risk.md) | rules decide the risk tier; a model only explains it |
| [tools](tools.md) | how a client method becomes a safe tool a model can call |
| [Application entry points](application-entrypoints.md) | settings and the `review` command |
