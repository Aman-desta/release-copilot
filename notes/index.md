# Release Copilot flow notes

These are short, code-oriented guides to the main folders under `src/release_copilot/`.

## Overall flow

1. [Application entry points](application-entrypoints.md) load configuration and start a release review.
2. [Tools](tools.md) and [integrations](integrations.md) collect data from enterprise systems.
3. [Evidence](evidence.md) assembles the results; [guard](guard.md) sanitizes untrusted text and checks writes.
4. [Agents](agents.md) coordinate workers and deterministic workflow steps.
5. [Risk](risk.md), [documents](documents.md), [changes](changes.md), [approvals](approvals.md), and [deploy](deploy.md) perform the requested release work.
6. [Persistence](persistence.md), [observability](observability.md), [memory](memory.md), and [knowledge](knowledge.md) provide durable state, diagnostics, and reusable context.

## Components

- [agents](agents.md)
- [approvals](approvals.md)
- [changes](changes.md)
- [deploy](deploy.md)
- [documents](documents.md)
- [evidence](evidence.md)
- [guard](guard.md)
- [integrations](integrations.md)
- [knowledge](knowledge.md)
- [llm](llm.md)
- [memory](memory.md)
- [observability](observability.md)
- [persistence](persistence.md)
- [policies](policies.md)
- [risk](risk.md)
- [tools](tools.md)
- [Application entry points](application-entrypoints.md)
