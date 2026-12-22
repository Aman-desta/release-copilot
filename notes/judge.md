# The judge

> **In one sentence:** a second model scores each release document from 1 to 5, and we check that model against a
> person before we believe it.

## Why it exists

Code already checks a lot: every citation exists, every total is right ([documents](documents.md)). But code can't
read. "PAY-107 moves the job to Kubernetes [jira:PAY-107]" passes every check, and the ticket says Azure Functions.
Somebody has to compare the sentence with the evidence. A person can't do that for every run, so a model does.

## Simple flow

1. Every eval run now saves its document and the evidence behind it in the report.
2. `evals judge report.json` asks the judge three questions per document, in three separate calls.
3. Code checks each answer. A bad answer goes back once. A second bad answer means **no score**.
4. The scores join the report: `compare` and the table treat them like any other metric. Langfuse gets them too.

```text
report.json ─▶ document + evidence ─▶ judge (3 calls) ─▶ verdict_problems ─▶ scores ─▶ report.json, Langfuse
                                           ▲                   │ bad answer
                                           └──── once ─────────┘
```

## The three questions

| Criterion | Question | Looks for |
|---|---|---|
| `faithfulness` | Is every claim supported by the evidence? | what is wrong |
| `relevance` | Does it tell an approver what they need? | what is missing |
| `rollback_completeness` | Could somebody roll back with that section alone? | four parts: version, action, migration, when |

- **Faithful is not complete.** A document that leaves out a critical alert can be 100% faithful. That is why there
  is more than one question.
- **Separate calls**, because one good impression colours the other scores (the **halo effect**).
- **Every score has a description** (an **anchored rubric**). Otherwise each judge invents what a 3 is.
- **Issues first, score last.** A model writes from top to bottom. A score written first gets defended afterwards.

## Who checks the judge's answer?

The judge is a model too. `verdict_problems` refuses an answer that names a sentence or an evidence id that doesn't
exist, takes points off without a reason, or finds a contradiction and still gives a 4 or 5.

If the judge fails, the document has no score. If the *run* wrote no document, it gets a 1. The first is the judge's
fault, the second is the writer's.

## Can we trust the judge? (calibration)

`evals calibrate` answers with four checks:

| Check | How | Good result |
|---|---|---|
| agreement | you score 20 documents, the judge scores the same 20 | kappa at least 0.6 on every criterion |
| known errors | 5 good documents with one false sentence each | it objects to all 5 of those sentences |
| length bias | the same document with empty remarks added | relevance doesn't move |
| position bias | the same evidence in the opposite order | faithfulness doesn't move |

It counts **false alarms** too. A judge that objects to every sentence also catches all five errors.

## Kappa, step by step

How often two people give the same score isn't enough: if nearly every document is a 5, saying "5" every time
agrees a lot, by luck. **Cohen's kappa** takes the luck out.

Five documents. You: `1 2 3 4 5`. The judge: `2 3 4 5 5`.

1. How far apart are you on each document? `1 1 1 1 0`. Squared: `1 1 1 1 0`. The average is **0.8**: *observed*.
2. How far apart would you be by luck? Compare each of your scores with each of the judge's, 25 pairs, squared. The
   sum is 100, so the average is **4.0**: *expected*.
3. kappa = 1 − 0.8 / 4.0 = **0.8**.

| kappa | Meaning |
|---|---|
| 1 | always the same score |
| 0 | no better than luck |
| below 0 | worse than luck |

- The square makes one big miss (2 points: 4) worse than two small ones (1 + 1 = 2).
- **Spearman** only asks whether both put the documents in the same *order*. A judge that is always one point too
  kind gets a perfect 1.0 there, and less from kappa.
- If neither of you varies (all 4s), kappa can't be computed. That is why the 20 documents are uneven on purpose.
- 20 documents is few, so look at the interval too. A kappa of 0.63 came with an interval of [0.41, 0.80] in a simulation.

## Labelling: your scores are the truth here

`evals label` shows one document at a time, with the evidence under each claim, and asks for three scores.

- Score before you look at anything the judge said, or you will drift towards it (**anchoring**).
- Use the rubric, not your feeling about the writing.
- It saves after each document. Stop with `q` and go on later.
- `evals label --redo doc-01 doc-02` scores those again. The old label stays until the new one is complete, and its scores are not shown, for the same anchoring reason.
- A label is for one text and one rubric. Change either and the label is out of date, so it has to be given again.
- Never fill the file in with a model. The judge would then be compared with a model, and the number would mean nothing.

## A model as the reference (`--against`)

In early development the cheap judges are compared with Opus instead of with you:

```bash
uv run python -m release_copilot.evals calibrate --model claude-opus-5-5 --same-family   # once: the reference (about $4)
uv run python -m release_copilot.evals calibrate --model claude-haiku-5-5 --same-family --against claude-opus-5-5
```

- Opus's saved answers (`data/evals/calibration-claude-opus-5-5.json`) take the place of your labels, in memory only. Your labels file is not touched.
- The seeded errors and the bias checks don't use labels, so they mean the same as before.
- The result says "agrees with claude-opus-5-5", never "accepted". High kappa only means the cheap judge scores like Opus. It does not mean Opus is right: on faithfulness Opus and you agreed at kappa 0.27.
- A model can't be its own reference, and the reference must be calibrated on the same documents and rubric.

If the judge disagrees with you by 2 or more, `calibrate` prints both reasons. Read those first: often the rubric
is unclear, and fixing it helps more than changing the model.

## Which model may judge?

A different **family** from the writer's, because models score text from their own family higher (**self-preference
bias**) and miss the same things. The writer is `gpt-4.1`, so the default judge, `o4-mini`, is refused unless you add
`--same-family`.

**Choosing the judge.** The judge's model decides where it goes (`llm.judge_provider` is `auto` by default):

| Judge | What to set in `.env` | Sent to |
|---|---|---|
| Claude (recommended here) | `RELEASE_COPILOT_LLM__JUDGE__MODEL=claude-opus-5-5`, and sign in (below) | Anthropic, through its own SDK (`langchain-anthropic`) |
| Another vendor (Gemini, a local server...) | `JUDGE__MODEL`, `JUDGE_BASE_URL`, `JUDGE_API_KEY` | that OpenAI-compatible endpoint |
| The writer's provider | `JUDGE__MODEL` only (e.g. `o4-mini`) | the writer's provider |

Or try one for a single command: `evals calibrate --model claude-sonnet-5-5`. `judge_provider` can force a route
(`anthropic`, `openai_compatible`, `writer`), e.g. Claude behind your own LiteLLM proxy.

**Claude's credentials.** Either sign in once with Anthropic's CLI, `ant auth login` (a Claude Console account, not
claude.ai; no key to keep), or put a Console API key in `RELEASE_COPILOT_LLM__ANTHROPIC_API_KEY`. The SDK also reads
`ANTHROPIC_API_KEY` from the environment. Usage is billed to the Console organization.

**Claude's settings.** Thinking is always on for current Claude models and takes no temperature (it is refused).
`RELEASE_COPILOT_LLM__JUDGE_EFFORT` (`low` ... `max`, default `high`) sets how much it thinks: more is slower and costs
more, since thinking is billed as output. The judge answers through Claude's **structured outputs** (a JSON schema),
because a forced tool call, LangChain's default, is refused by current Claude models. There is no fallback to another
model: a judge's scores only mean something if one model gave them all.

**A judge per criterion.** One model doesn't have to judge everything. Calibration showed (2026-12-22) that Haiku 5.5
checks a rollback list as well as Opus (kappa 0.99) but scores relevance by counting gaps (0.11), while Sonnet 5.5
weighs them (0.74 against Opus, 0.71 against you). So relevance goes to Sonnet and the rest to Haiku:

```bash
RELEASE_COPILOT_LLM__JUDGE__MODEL=claude-haiku-5-5
RELEASE_COPILOT_LLM__JUDGE_BY_CRITERION__RELEVANCE=claude-sonnet-5-5
```

- The set has one name, `claude-haiku-5-5+relevance=claude-sonnet-5-5`, and is calibrated as a whole: its file is
  `data/evals/calibration-claude-haiku-5-5+relevance=claude-sonnet-5-5.json`.
- A routed model keeps the judge's other settings (effort, timeout), and the same checks apply to it: family, not
  the writer's model, no temperature for Claude.
- `--model X` is one model for every criterion: it ignores the routes, for trying a single model.
- A misspelt criterion stops the command before anything is built or spent.

**Trap:** Claude wrote the 20 calibration documents. A Claude judge is right for `gpt-4.1`'s documents, but here it
would grade its own family, so `calibrate` asks for `--same-family` there too. Documents from real runs would solve
this: add some once there are any.

## Standard terms

| Here | Standard term |
|---|---|
| the judge | **LLM-as-a-judge**, autorater, model-graded eval |
| one document, one score | **pointwise** judging. **Pairwise** shows two and asks which is better |
| your labels | **human annotations**, **ground truth**, gold labels |
| checking the judge against them | **judge calibration**, meta-evaluation |
| agreement | **inter-rater reliability** |
| faithfulness | **groundedness**; its opposite is a **hallucination** |

The famous position bias is the pairwise one: the judge prefers whichever answer is shown first. Ours is pointwise,
so there is no first answer, and we check the order of the evidence instead.

## DeepEval

`--deepeval` adds two of its metrics (`FaithfulnessMetric`, `GEval`) with the same model. It isn't installed yet:
`uv add --dev deepeval`. The code follows its documentation and **hasn't been run**. One difference to know: by
default its faithfulness counts a claim the evidence never mentions as truthful; we switch on the option that doesn't.

## When something goes wrong

| Situation | What happens |
|---|---|
| The judge's answer is unusable twice, or it can't be reached | no score; the reason is printed, the others go on |
| The key is wrong | the command stops: every call would fail the same way |
| Labels are missing | `calibrate` stops before it spends anything |
| The rubric or a document changed | old labels and answers aren't used |
| Two reports had different judges | `compare` refuses |
| The document leaked personal data | it is saved as `[email]`; the leak is still reported |

## Where to look

- [`rubrics.py`](../src/release_copilot/evals/rubrics.py): the questions and the meaning of every score
- [`judge.py`](../src/release_copilot/evals/judge.py): the call, the check, model families
- [`agreement.py`](../src/release_copilot/evals/agreement.py): kappa and Spearman
- [`calibration.py`](../src/release_copilot/evals/calibration.py): labels, known errors, bias checks
- [`document.py`](../src/release_copilot/evals/document.py): what the judge reads, and what it deliberately doesn't
- Decisions: D82–D87.

Related: [evals](evals.md), [documents](documents.md), [llm](llm.md), [guard](guard.md).
