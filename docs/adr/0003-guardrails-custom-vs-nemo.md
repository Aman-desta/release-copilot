# ADR 0003: Guardrails: a custom pipeline, compared with NeMo Guardrails

- **Status:** accepted for the design (G2, 2026-12-06); the side-by-side measurements are pending (see the end)
- **Scope:** the input checks (G1), the action and output checks (G2)

## Context

The copilot reads text written by people it doesn't know (tickets, commits, PR titles, change notes) and writes to
five systems (Jira, GitHub, ServiceNow, Azure, Teams/Slack). The threats are the OWASP LLM Top 10 ones that fit
this shape: indirect prompt injection (LLM01), sensitive data disclosure (LLM02), improper output handling (LLM05)
and excessive agency (LLM06). Three facts shape the choice:

1. **Almost nothing is a conversation.** The models are workers in a graph, a writer and a classifier. No user
   chats with them, so dialog rails (steering a conversation) have nothing to steer.
2. **The writes are code.** Change requests, approvals, swaps and cards are deterministic steps (A6–A8); the only
   model text that leaves is the release document, which A4 validates claim by claim.
3. **The rules are the release process's.** "Only drafts", "never set `approval`", "swap only inside an approved
   change's Implement state" are facts about our systems, checked against ServiceNow at write time.

## Options

| | How it works | Fits here? |
|---|---|---|
| **Custom pipeline (chosen)** | G1: a sanitizer on `UntrustedText` fields where data enters (regex and optional Presidio PII, injection heuristics, a small classifier model for long texts, quarantine, spotlighting). G2: an action gate inside `@audited`, rules in YAML, pure `evaluate` | Yes: each check sits on the boundary it protects, costs nothing when there is no model call, and is tested like any code |
| **NeMo Guardrails** | A rails runtime around an LLM: input, output, dialog, retrieval and execution rails, configured in YAML and Colang flows; many rails are LLM prompts (self-check input/output, fact-checking), some are heuristics or integrations (jailbreak detection, Presidio). Wraps a LangChain runnable (`RunnableRails`) | For conversational apps, yes. Here: input and output rails fit the writer; it has no notion of "this ServiceNow change is in Implement and approved", so the action rules would still be our code |
| **A hosted moderation API** (OpenAI moderation, Azure Content Safety, Llama Guard) | A classifier for harmful content and, for some, prompt attacks | As an extra classifier behind G1's interface (`InjectionClassifier`), not as the pipeline |

## Comparison (by design; to be measured)

| | Custom pipeline | NeMo Guardrails on the writer |
|---|---|---|
| **Where it acts** | On fields where data enters (every tool result, the evidence) and on every write | On a model's input and output (the calls it wraps) |
| **Latency** | Regexes and heuristics: microseconds; the classifier: one small-model call, only for long texts below the threshold, cached per text; the gate: one ServiceNow GET on two writes per release | One or more LLM calls per rail per wrapped call (self-check rails are prompts), plus the runtime's own flow |
| **Coverage** | Injection in fetched text, PII in and out, exfiltration links, mass mentions, approval and state rules, deny-by-default writes | Injection and jailbreak attempts in the prompt, harmful or off-policy output, hallucination checks (with a knowledge base); no action semantics |
| **Control and audit** | Rules are data reviewed with the code; every refusal is an audit row with the rules violated; deterministic, so a red-team case is a regression test | Rules in Colang and prompts; an LLM rail's decision varies run to run, so its tests are evaluations, not assertions |
| **Failure direction** | Explicit: the classifier fails open (heuristics stand), facts the gate can't read fail closed | Depends on the rail; an LLM rail that errors needs its own handling |

## Decision

Keep the custom pipeline. The checks that matter most here are about **actions on our systems**, and those need
our data model and a fresh read of ServiceNow, which no general rails framework has. The input checks sit where
data enters, not around one model call, so every model downstream (workers, writer, rationale, classifier) is
covered by one sanitizer.

NeMo Guardrails stays the candidate for one place: **an output rail on the writer**, if the document ever
carries free text that A4's validator can't check (tone, harmful content). It would run after `validate_document`
and before publishing, and its verdict would be one more `blocked` gap.

## Consequences

- One more thing to own: the heuristics only know the phrasings someone wrote down. The red-team suite
  (`tests/test_redteam.py`) is how they grow, and it already found two misses and one false positive.
- No dependency, no extra model call on the hot path.
- The comparison above is from the designs, not from runs. G2 asked for both.

## Measurements: pending

To be filled in by running NeMo Guardrails (an input rail and an output rail on the writer) next to the custom
pipeline on the same inputs: the red-team cases, the 9 mock scenarios, and a sample of clean texts.

| | Custom | NeMo (input + output rails) |
|---|---|---|
| Red-team cases caught (of 16; only 1–6 are model input) | 16 | |
| False positives on clean scenario texts | 0 in the suite's runs of the 9 scenarios | |
| Added latency per document (p50 / p95) | | |
| Added model calls per run | | |

It needs `nemoguardrails` and a model for its self-check rails, so it isn't run in CI (tests must not call real
models).
