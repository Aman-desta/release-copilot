# Risk

> **In one sentence:** code turns the evidence into a handful of facts ("signals"), fixed rules from a YAML file
> decide the risk tier and whether the release may go out, and only then a model writes an explanation, which
> code checks.

## Why it exists

The risk decision drives everything after it: whether a change request is raised, who must approve it, whether
the release can deploy. A model can be talked into "this is low risk" by a ticket, or simply disagree from one
run to the next. So the decision is made by rules that anyone can read, and the model only explains it.

## Simple flow

1. Evidence and release facts are converted into typed risk signals.
2. A deterministic policy engine calculates the score and returns a tier, blockers, conditions, and decision.
3. An optional model writes a human-readable rationale based on evidence citations.
4. The rationale is checked against the computed result and citations; invalid output falls back to a code-generated explanation.
5. The risk result feeds downstream change, approval, and deployment workflows.

## Step 1: signals

A signal is one fact with the evidence ids behind it. `value = None` means unknown (its evidence has a gap).

| Signal | Value |
|---|---|
| `open_blocking_alerts` | ids of open critical or high security alerts |
| `quality_gate_failed` | true / false |
| `failing_checks` | ids of failed CI checks |
| `untracked_commits` | commits that reached the branch without a pull request |
| `db_migrations` | migration files in the diff |
| `ci_criticality` | the service's business criticality in the CMDB (1 = most critical) |
| `evidence_coverage` | `complete`, `partial` or `insufficient` |
| `open_tickets` | tickets in scope that are not Done |
| `severe_findings` | verified high or critical worker findings |

## Step 2: the rules decide

Each rule in `change_policy.yaml` says *when* a signal matches, and *what* that means:

- **block**: the release can't go out (an open critical alert, a failed quality gate, a failing check, an
  untracked commit, insufficient evidence);
- **score**: add points (a database migration +1, a severe finding +2);
- **min_tier**: raise the tier to at least this (a criticality-1 service is at least `moderate`);
- **condition**: may go ahead once this holds ("every ticket in scope is Done before the swap").

Then:

- **Tier** = the highest of: the tier for the total score (2+ moderate, 5+ high, 8+ very high), every fired
  rule's `min_tier`, and `high` if anything blocks.
- **Decision** = `block` if any rule blocks; else `proceed_with_conditions` if any condition; else `proceed`.
- **Unknown facts fail closed.** If a signal's evidence has a gap, the rule fires by default
  (`on_unknown: trigger`). "We couldn't check the alerts" is treated like "there are alerts".

## Step 3: the model explains, code checks

The model gets the finished result (tier, decision, blockers, factors and their evidence ids) and writes a
rationale for the change advisory board. Code then checks it:

- every citation must be known and well formed;
- every blocker must be cited;
- it must not *state* a different tier ("the risk is low" on a high-risk release is a tier change in words);
- recalled lessons (`[memory:…]`) and policy sections (`[policy:…]`) given to it must be cited.

If the rationale fails, is missing, or the budget ran out, a **code rationale** built from the factors is used
instead, so the change request always has an explanation and it is never wrong. The model is also asked for its
own tier opinion (`model_tier`): recorded for reviewers, never used.

The important trick: only the rationale fields are copied from the model's answer. The tier can't change *by
construction*, not because the model behaved.

## Example

Suppose a release has a database migration (+1 point) on a criticality-1 service (min tier `moderate`), with one
ticket still In Progress. Result: tier `moderate`, decision `proceed_with_conditions`, condition "every ticket in
scope is Done before the swap". The rationale must cite the migration file and the policy section
`[policy:change-policy#database-migrations]`.

## Main connections

- Consumes [`evidence`](evidence.md), findings from [`agents`](agents.md), and optional [`memory`](memory.md) or [`knowledge`](knowledge.md) context.
- Uses rules from [`policies`](policies.md).
- The policy engine—not the rationale model—owns the risk decision.
- Its result decides the change type and risk field ([changes](changes.md)) and the approvers ([approvals](approvals.md)).

## Key files

- [`signals.py`](../src/release_copilot/risk/signals.py): evidence → signals
- [`engine.py`](../src/release_copilot/risk/engine.py): signals + policy → tier, score, blockers, conditions, decision
- [`rationale.py`](../src/release_copilot/risk/rationale.py): the model's explanation and its checks; the code fallback
- [`policy.py`](../src/release_copilot/risk/policy.py): loads and validates `change_policy.yaml`
- [`model.py`](../src/release_copilot/risk/model.py): `RiskAssessment` and the tier names
