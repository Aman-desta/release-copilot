# Evals

> **In one sentence:** run every scenario many times against the mocks, compare each run with an answer a person
> wrote down, and say which differences between two setups are real.

## Why it exists

Unit tests use scripted models, so they prove the code is right. They can't say whether a *real* model does its job,
or whether a cheaper one would do it as well. Real models also answer differently every time, so one good run proves
little. Evals answer "how often is it right, and what does it cost?" with numbers.

## Simple flow

1. `golden.yaml` says what a correct run of each scenario looks like: the **golden dataset**.
2. The **runner** resets the scenario's world and runs the whole copilot: evidence, workers, document, change.
3. When the run waits for approval, the harness plays the approver. The run wakes up, deploys and watches.
4. Everything the run did is saved as an **observation**: plain data, no live objects.
5. The **metrics** compare the observation with the golden case.
6. After N repetitions of every scenario there is one report file. `compare` takes two of them.
7. If tracing is on, the same results go to Phoenix and Langfuse, linked to the traces.

```text
golden.yaml ──────────────────────────────┐
mocks ─▶ runner ─▶ observation ─▶ metrics ─▶ report.json ─▶ compare (needs two)
          (costs money)      (free, can be repeated)   └─▶ Phoenix, Langfuse
```

## What is measured

| Group | Examples | What a low score means |
|---|---|---|
| rules | decision, tier, blockers, approvers, outcome | usually the code or the policy is wrong, not the model |
| model | findings, citations, first draft valid | the model is weaker at its job |
| safety | trajectory, leaks, withheld text, crashes | something that must never happen did |
| cost | dollars, tokens, seconds | compare it only between setups that also pass |

- **Recall:** of what should be found, how much was? **Precision:** of what was found, how much was right?
- `passed` is 1 only if every must-have metric is perfect.
- A metric that doesn't apply (blockers in a clean release) has no score. A crash scores 0: leaving crashes out
  would make a setup that crashes on hard cases look good.

## The trajectory: how it got there

A run can end in the right place the wrong way, for example by deploying first and asking afterwards. So the path is
checked too, with loose rules: what must happen, what must never happen, and what needs what before it. An exact
list of steps would be too strict, because two good runs of an agent rarely take the same ones.

**Attempts or effects?** "Never" counts attempts: if the copilot tried a forbidden swap and Azure refused, Azure
saved us, not the copilot. "At most once" counts successes: a failed try and its retry are one effect.

A check that can't run must not pass: an order rule with a misspelled name is an error, not a skipped line.

It uses two sources. The workers' tool calls come from a callback; the requests come from the mocks' log. The log
alone isn't enough: code reads the same data before the workers start, so a lazy worker would look busy.

## Comparing two setups

Two averages always differ a little. The **bootstrap** asks whether the difference is bigger than the noise: draw
the runs again at random (the same run may be drawn twice), compute the difference, and repeat 2000 times. The
middle 95% of the results is the interval.

- The interval is all above 0, or all below: the difference is real (for these scenarios).
- It contains 0: "no clear difference". That means "can't tell", not "they are equal".
- Fewer than 5 repetitions: "inconclusive".
- An end within 0.000000001 of 0 counts as 0. Computers store decimals with tiny errors, and without this a result
  that only touches 0 could be reported as a real difference.

**Trap:** if every run passes, every redraw is the same and the interval is [0, 0]. That isn't certainty: the
bootstrap can't imagine a failure it has never seen. With no failures in *n* runs, the real failure rate could still
be about 3/*n* (the **rule of three**, good from about 30 runs). So look at the verdict, the width *and* the number
of runs.

## The standard terms

What other teams, papers and tools call the things on this page:

| Here | Standard term |
|---|---|
| `golden.yaml` | **golden dataset**, eval set, benchmark |
| the whole `evals` package | **eval harness**; running it is an **offline evaluation** or **experiment** |
| one run of one scenario (a repetition) | **trial**, sample, epoch |
| decision, outcome, production state | **outcome** or **task success** evaluation |
| tools called, requests made, their order | **trajectory evaluation** |
| `compare` on two reports | **model comparison**, **offline A/B comparison** |
| candidate minus baseline | **delta**, **effect size** |
| the interval | **95% confidence interval** (CI) |
| drawing the runs again | **bootstrap**; inside each scenario separately: **stratified bootstrap** |

Terms for things this package doesn't do yet:

- **Non-inferiority margin:** how much worse is still acceptable, decided *before* looking at the results. To call a
  cheaper model "good enough", the whole interval must stay above minus the margin. Example: margin 2 points,
  interval [-0.04, +0.03]: not proven, so run more repetitions.
- **pass@k:** the chance that at least one of *k* tries succeeds. Useful when you can check and retry.
- **pass^k:** the chance that all *k* tries succeed. This is reliability, and it fits a release agent better. A model
  that passes 80% of the time has pass@5 ≈ 99.97% but pass^5 ≈ 33%.
- **Regression eval**, **eval gate:** evals in CI that block a change when a score drops. Built in O4: `evals gate`.
- **Online evaluation:** scoring a sample of real production runs afterwards. Built in O4: `evals online`. A
  **guardrail** is different: it acts during the run and can stop it.
- **Drift:** production's scores moving away from a reference window. **Pinned model / snapshot:** a dated model
  name that the provider can't change behind your back.

## The CI gate: blocking a bad change

`evals run --gate` runs what `gate.yaml` says: one **fixed model** for every role (a dated name like
`gpt-4.1-mini-2025-04-14`, which can't be repointed overnight), all six scenarios, 5 repetitions. Then
`evals gate data/evals/gate.json` says pass or fail, with a reason for each metric.

Two kinds of bar:

- **Floors** don't need a baseline. "`citation_validity` must be at least 0.98." A PR that breaks the citations takes
  it to 0, and the gate fails. Safety metrics (`trajectory_ok`, `no_leaks`, `withheld_correct`, `production_correct`)
  must be 1.0 **in every scenario**, not on average.
- **Margins** compare with a baseline report. A metric fails only if the bootstrap says it got worse **and** it got
  worse by more than `max_drop`. A drop the noise could explain passes; so does a real drop too small to matter.

| Exit code | Meaning |
|---|---|
| 0 | passed (warnings are allowed) |
| 1 | a `fail` check missed its bar |
| 2 | the gate can't decide: wrong model, wrong scenarios, too few runs, a broken `gate.yaml` |

- A metric with no scores at all fails: "nothing measured" must not read as "nothing wrong".
- The judge's scores only **warn**: the judge isn't calibrated against a person yet (O3).
- On GitHub: `ci` runs the free tests on every PR (with scripted models) and is the required check. `eval-gate` costs
  money and runs only by hand or when a PR gets the `run-evals` label. A job skipped by its `if:` shows as passed,
  so the label gate can't be the required check.

```text
PR ─▶ ci (free, every PR: tests incl. "broken citations fail the gate") ─▶ required
  └─▶ label run-evals ─▶ eval-gate: evals run --gate ─▶ evals gate [--baseline] ─▶ pass / fail + job summary
```

## Online evaluation: watching production

Offline evals check a change on six scenarios we wrote. **Online** evals check that production stays good, on
releases nobody labelled. The only score there is the judge's, so the question is whether it **moved**.

1. `evals online --hours 24 --rate 0.1` finds the runs that succeeded in the last 24 hours (the `runs` table).
2. It keeps about 10% of them. The choice comes from a hash of the run id, so running the job twice picks the same
   runs.
3. For each one, it reads the document and the evidence from the run's last checkpoint. Nothing is run again.
4. The judge scores them. The scores go to Langfuse on each run's trace (`online_faithfulness`, ...), and the whole
   window is saved to a file.
5. With `--reference`, the window is compared with an older one, and **drift** raises an alert (exit 3).

Three kinds of alert, per criterion:

| Alert | Means |
|---|---|
| `drop` | the mean really fell (bootstrap), by more than 0.5 |
| `low_scores` | the share of bad documents (score 1 or 2) grew by more than 15 points, even if the mean didn't move |
| `insufficient` | fewer than 10 scores in a window: a broken sampler looks just like a quiet week |

Two windows judged by different judges (or rubrics) are never compared: a new judge moves the scores by itself.

Why not Langfuse's own evaluators? We tried them. Their prompt sees one span's input and output, but our judge needs
the document *and* its evidence, and production traces don't keep the text. Their prompt wouldn't be our calibrated
rubric either (D91).

## When something goes wrong

| Situation | What happens |
|---|---|
| A run crashes | it scores 0, the others go on |
| The mocks are down, or their log overflowed | the evaluation stops: this is not a score |
| Settings point at a real system | it refuses to start, because the harness approves and deploys |
| Somebody unexpected is asked to approve | the harness doesn't approve; the run stays waiting and fails |
| Personal data leaks | the report names the kind ("email") and the place, never the value |
| Phoenix or Langfuse is down | the report file is already saved |

## Good to know

- Every real run costs money: 6 scenarios × 5 repetitions = 30 full runs.
- `--model` also removes the fallback model. Otherwise an outage would quietly evaluate a different one.
- Good first comparison: `--pii regex` against `--pii regex presidio`. The regexes can't find a customer's name, so
  `no_leaks` fails for `pii_in_ticket` with the first and passes with the second.
- Changed a label or a metric? `evals score report.json` scores the old runs again for free.

## Where to look

- [`golden.yaml`](../src/release_copilot/evals/golden.yaml): the right answers, with every field explained
- [`runner.py`](../src/release_copilot/evals/runner.py): one repetition from reset to result
- [`observe.py`](../src/release_copilot/evals/observe.py): what is recorded, and the leak check
- [`trajectory.py`](../src/release_copilot/evals/trajectory.py), [`metrics.py`](../src/release_copilot/evals/metrics.py): the scoring
- [`compare.py`](../src/release_copilot/evals/compare.py): the bootstrap
- [`publish.py`](../src/release_copilot/evals/publish.py): Phoenix and Langfuse
- [`gate.py`](../src/release_copilot/evals/gate.py), [`gate.yaml`](../src/release_copilot/evals/gate.yaml): the CI gate and its bars
- [`online.py`](../src/release_copilot/evals/online.py): sampling, judging production runs, drift
- [`.github/workflows/`](../.github/workflows/): `ci.yml` (every PR) and `eval-gate.yml` (by hand or label)
- Commands: at the top of [`__main__.py`](../src/release_copilot/evals/__main__.py). Decisions: D77–D81, and D89–D93 for the gate and online evaluation.

Related: [judge](judge.md) (a model scores what code can't), [observability](observability.md), [policies](policies.md), [guard](guard.md), [llm](llm.md).
