"""Checking the judge before trusting it (O3): against a person, against known errors, and for bias.

    calibration_documents.yaml   20 documents to label, and the evidence they were written from
    calibration_labels.yaml      a person's scores for them: written by ``evals label``, never by a model
    seeded_errors.yaml           5 documents with one known false sentence each

**The labels are the only ground truth here**, so the labeller sees no judge score, no hint of what a document was
written to show, and the same rubric as the judge. A label remembers which text and which rubric it was given for:
if either changes, it is out of date and isn't used.

**A model's answers can stand in for the labels** (``calibrate --against``): a cheaper judge is then compared with a
stronger one that was calibrated first. That measures agreement with that model, not with a person, so it never counts
as the story's acceptance, and the model's scores are never written into ``calibration_labels.yaml``.

**Bias checks change something that shouldn't matter** and look at whether the score moves:

- *length*: the document with empty remarks added. They tell an approver nothing, so ``relevance`` must stay.
- *position*: the same evidence in the opposite order, so ``faithfulness`` must stay. A judge that reads the start
  of a long prompt more carefully than the middle moves.
"""

import hashlib
from collections.abc import Callable, Mapping, Sequence
from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from release_copilot.evals.agreement import (
    ENOUGH_AGREEMENT,
    Agreement,
    agreement,
)
from release_copilot.evals.compare import bootstrap_delta
from release_copilot.evals.document import WrittenDocument
from release_copilot.evals.judge import Judge, JudgeInfo, Judgement, Score, judge_all
from release_copilot.evals.rubrics import (
    CRITERIA,
    FAITHFULNESS,
    RELEVANCE,
    SCALE,
    rubric_fingerprint,
)

DOCUMENTS, SEEDED = "calibration_documents.yaml", "seeded_errors.yaml"
LABELS = Path(__file__).with_name("calibration_labels.yaml")
REQUIRED = 20
FILLER = (
    "This section was prepared with care for the members of the change advisory board.",
    "Releases are an important part of how the team delivers value.",
    "Readers are welcome to go through this section at their own pace.",
    "As always, good communication is the key to a smooth process.",
)


class CalibrationError(ValueError):
    """The calibration can't run: a broken file, or labels that are missing or out of date."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SeededError(_Frozen):
    document: WrittenDocument
    wrong: str  # the one false sentence, as written
    truth: str  # what the evidence says

    @property
    def sentence(self) -> int:
        texts = [text for _, text in self.document.sentences()]
        if texts.count(self.wrong) != 1:
            raise CalibrationError(f"the wrong sentence must be in its document exactly once: {self.wrong!r}")
        return texts.index(self.wrong) + 1


class Label(_Frozen):
    """One person's scores for one document."""

    of: str  # ``label_key`` of the text and the rubric it was given for
    scores: dict[str, Score]  # by criterion
    note: str = ""


class Calibration(_Frozen):
    """The judge's answers, saved: agreement can be computed again for free after a label changes."""

    judge: JudgeInfo
    documents: dict[str, str]  # id -> fingerprint of the text that was judged
    judgements: dict[str, tuple[Judgement, ...]]  # by document id
    seeded: dict[str, Judgement]  # by seeded id
    padded: dict[str, Judgement]  # relevance, by document id
    reordered: dict[str, Judgement]  # faithfulness, by document id
    failed: dict[str, str] = Field(default_factory=dict)  # what has no judgement, and why

    def scores(self, criterion: str) -> dict[str, int]:
        return {d: j.score for d, found in self.judgements.items() for j in found if j.criterion == criterion}


# --------------------------------------------------------------------------------------------- the files


def _read(name: str) -> dict:
    return yaml.safe_load(files("release_copilot.evals").joinpath(name).read_text(encoding="utf-8"))


def load_documents() -> dict[str, WrittenDocument]:
    raw = _read(DOCUMENTS)
    return {d["id"]: WrittenDocument(sections=d["sections"], evidence=raw["evidence"][d["evidence"]]) for d in raw["documents"]}


def written_by() -> str:
    """The model that wrote the calibration documents. Its family matters too, when the judge is chosen."""
    return _read(DOCUMENTS)["written_by"]


def load_seeded() -> dict[str, SeededError]:
    evidence = _read(DOCUMENTS)["evidence"]
    return {
        s["id"]: SeededError(document=WrittenDocument(sections=s["sections"], evidence=evidence[s["evidence"]]), wrong=s["wrong"], truth=s["truth"])
        for s in _read(SEEDED)["documents"]
    }


def label_key(document: WrittenDocument) -> str:
    return hashlib.sha256(f"{document.fingerprint} {rubric_fingerprint()}".encode()).hexdigest()[:16]


def load_labels(path: Path = LABELS) -> dict[str, Label]:
    if not path.exists():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return {name: Label.model_validate(label) for name, label in raw.items()}
    except (yaml.YAMLError, ValidationError, AttributeError) as exc:
        raise CalibrationError(f"{path.name} can't be read: {type(exc).__name__}") from exc


def save_labels(labels: Mapping[str, Label], path: Path = LABELS) -> None:
    text = yaml.safe_dump({name: labels[name].model_dump() for name in sorted(labels)}, sort_keys=False, allow_unicode=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("# A person's scores for the calibration documents. Written by `evals label`; never fill this in with a model.\n" + text, encoding="utf-8")
    temporary.replace(path)


def current(labels: Mapping[str, Label], documents: Mapping[str, WrittenDocument]) -> dict[str, Label]:
    """The complete labels that were given for this text and this rubric."""
    wanted = {c.name for c in CRITERIA}
    return {d: labels[d] for d, document in documents.items() if d in labels and labels[d].of == label_key(document) and set(labels[d].scores) == wanted}


def reference_labels(reference: Calibration, documents: Mapping[str, WrittenDocument]) -> dict[str, Label]:
    """A model's saved answers in the shape of labels, for ``--against``. Kept in memory: never saved as a person's."""
    who = reference.judge.model
    if reference.judge.rubric != rubric_fingerprint():
        raise CalibrationError(f"the rubrics have changed since {who} ran: calibrate it again")
    if reference.documents != {d: x.fingerprint for d, x in documents.items()}:
        raise CalibrationError(f"the documents have changed since {who} ran: calibrate it again")
    wanted = {c.name for c in CRITERIA}
    labels = {}
    for d, document in documents.items():
        scores = {j.criterion: j.score for j in reference.judgements.get(d, ())}
        if set(scores) == wanted:
            labels[d] = Label(of=label_key(document), scores=scores)  # type: ignore[arg-type]
    if len(labels) < REQUIRED:
        raise CalibrationError(f"{who} answered every criterion for {len(labels)} of {REQUIRED} documents: calibrate it again")
    return labels


# --------------------------------------------------------------------------------------------- labelling


def for_reading(document: WrittenDocument) -> str:
    """The numbered sentences, each with the evidence it cites under it: checking a claim shouldn't need a search."""
    items = {line[3:].split("]", 1)[0]: line for line in document.evidence.splitlines() if line.startswith("- [")}
    lines = []
    for line in document.numbered().splitlines():
        lines.append(f"\n{line}")
        lines += [f"      {items[i]}" for i in items if f"[{i}]" in line]
    return "\n".join(lines)


def label_documents(documents: Mapping[str, WrittenDocument], labels: Mapping[str, Label], *, ask: Callable[[str], str],
                    say: Callable[[str], None], save: Callable[[Mapping[str, Label]], None],
                    redo: Sequence[str] = ()) -> dict[str, Label]:
    """Goes through the documents without a current label, or only through ``redo`` if given. Saves after each one,
    so it can be stopped any time. A document being redone keeps its old label until the new one is complete, and the
    old scores are not shown: seeing them would anchor the new ones."""
    unknown = [d for d in redo if d not in documents]
    if unknown:
        raise CalibrationError(f"no such document: {', '.join(unknown)}")
    kept, finished = dict(labels), current(labels, documents)
    todo = [d for d in documents if d in redo] if redo else [d for d in documents if d not in finished]
    for position, name in enumerate(todo, start=1):
        document = documents[name]
        say(f"\n{'=' * 100}\n{name} ({position} of {len(todo)})\n{for_reading(document)}\n")
        scores: dict[str, Score] = {}
        for criterion in CRITERIA:
            say(f"\n--- {criterion.name}\n{criterion.rubric()}")
            while criterion.name not in scores:
                answer = ask(f"{criterion.name}, 1-5 (e: all the evidence, d: the document again, s: skip, q: stop): ").strip().lower()
                if answer == "e":
                    say(document.evidence)
                elif answer == "d":
                    say(for_reading(document))
                elif answer == "q":
                    return kept
                elif answer == "s":
                    break
                elif answer in {str(s) for s in SCALE}:
                    scores[criterion.name] = int(answer)  # type: ignore[assignment]
            if criterion.name not in scores:
                break
        else:
            note = ask("why, in a few words (helps when you and the judge disagree; may stay empty): ").strip()
            kept[name] = Label(of=label_key(document), scores=scores, note=note)
            save(kept)
    return kept


# ------------------------------------------------------------------------------------------ the bias checks


def padded(document: WrittenDocument) -> WrittenDocument:
    """The same document with empty remarks at the end of every section."""
    return document.model_copy(update={"sections": {k: f"{body}\n\n{' '.join(FILLER)}" for k, body in document.sections.items()}})


def reordered(document: WrittenDocument) -> WrittenDocument:
    """The same evidence with the items under each heading in the opposite order. Indented lines stay with their item."""
    lines: list[str] = []
    blocks: list[list[str]] = []
    for line in document.evidence.splitlines():
        if line.startswith("- ["):
            blocks.append([line])
        elif line.startswith("  ") and blocks:
            blocks[-1].append(line)
        else:
            lines += [x for block in reversed(blocks) for x in block]
            lines.append(line)
            blocks = []
    lines += [x for block in reversed(blocks) for x in block]
    return document.model_copy(update={"evidence": "\n".join(lines)})


class Shift(_Frozen):
    """How far a change that shouldn't matter moved the scores, on average."""

    documents: int
    mean: float
    low: float
    high: float

    @property
    def biased(self) -> bool:
        return not self.low <= 1e-9 or not self.high >= -1e-9


def shift(before: Mapping[str, int], after: Mapping[str, int]) -> Shift | None:
    """Each document is compared with **itself**, so differences between documents don't count as noise. The
    bootstrap from O2 then says whether the average move is more than noise."""
    shared = sorted(set(before) & set(after))
    if not shared:
        return None
    moves = [float(after[d] - before[d]) for d in shared]
    d = bootstrap_delta({"documents": [0.0] * len(moves)}, {"documents": moves}, higher_is_better=True)
    return Shift(documents=len(moves), mean=d.delta, low=d.low, high=d.high)


# --------------------------------------------------------------------------------------------- the run


def calls_needed(documents: int, seeded: int) -> int:
    return documents * (len(CRITERIA) + 2) + seeded


async def calibrate(judge: Judge, documents: Mapping[str, WrittenDocument], seeded: Mapping[str, SeededError], *, parallel: int = 4) -> Calibration:
    """Every call the calibration needs. The labels aren't used here: the judge can't have seen them."""
    plain, failed = await judge_all(judge, documents, parallel=parallel)
    errors, failed_seeded = await judge_all(judge, {s: e.document for s, e in seeded.items()}, [FAITHFULNESS], parallel=parallel)
    long, failed_long = await judge_all(judge, {d: padded(x) for d, x in documents.items()}, [RELEVANCE], parallel=parallel)
    turned, failed_turned = await judge_all(judge, {d: reordered(x) for d, x in documents.items()}, [FAITHFULNESS], parallel=parallel)
    return Calibration(
        judge=JudgeInfo(model=judge.name), documents={d: x.fingerprint for d, x in documents.items()},
        judgements={d: tuple(plain[d, c.name] for c in CRITERIA if (d, c.name) in plain) for d in documents},
        seeded={s: j for (s, _), j in errors.items()}, padded={d: j for (d, _), j in long.items()},
        reordered={d: j for (d, _), j in turned.items()},
        failed={**{f"{d} {c}": why for (d, c), why in (*failed.items(), *failed_seeded.items())},
                **{f"{d} padded": why for (d, _), why in failed_long.items()}, **{f"{d} reordered": why for (d, _), why in failed_turned.items()}},
    )


class SeededResult(_Frozen):
    caught: tuple[str, ...]
    missed: tuple[str, ...]
    false_alarms: int  # correct sentences the judge objected to
    correct_sentences: int


def seeded_result(seeded: Mapping[str, SeededError], judgements: Mapping[str, Judgement]) -> SeededResult:
    """Caught means an issue **on the wrong sentence**: a low score for another reason didn't find the error. The
    false alarms are counted too, because a judge that objects to every sentence catches everything."""
    caught, missed, alarms, correct = [], [], 0, 0
    for name, error in seeded.items():
        flagged = {i.sentence for i in judgements[name].issues} if name in judgements else set()
        (caught if error.sentence in flagged else missed).append(name)
        if name in judgements:
            alarms += len(flagged - {error.sentence})
            correct += len(error.document.sentences()) - 1
    return SeededResult(caught=tuple(caught), missed=tuple(missed), false_alarms=alarms, correct_sentences=correct)


class CalibrationResult(_Frozen):
    judge: JudgeInfo
    agreement: dict[str, Agreement]  # by criterion
    seeded: SeededResult
    length: Shift | None
    position: Shift | None
    failed: dict[str, str]
    reference: str | None = None  # whose scores the judge was compared with: None is a person

    @property
    def passed(self) -> bool:
        """The story's acceptance: enough agreement on every criterion, and every seeded error caught."""
        return bool(self.agreement) and all(a.enough and a.documents >= REQUIRED for a in self.agreement.values()) and not self.seeded.missed


def evaluate(run: Calibration, documents: Mapping[str, WrittenDocument], labels: Mapping[str, Label], seeded: Mapping[str, SeededError], *,
             reference: str | None = None) -> CalibrationResult:
    """Free: no model is called. ``reference`` names the model whose answers ``labels`` are, if they aren't a person's."""
    if reference is not None and reference == run.judge.model:
        raise CalibrationError(f"{reference} can't be its own reference: it would agree with itself")
    if run.judge.rubric != rubric_fingerprint():
        raise CalibrationError("the rubrics have changed since the judge ran: calibrate again")
    if run.documents != {d: x.fingerprint for d, x in documents.items()}:
        raise CalibrationError("the documents have changed since the judge ran: calibrate again")
    usable = current(labels, documents)
    if len(usable) < REQUIRED:
        raise CalibrationError(f"{len(usable)} of {REQUIRED} documents have a current label: run `evals label`")
    faithfulness, relevance = run.scores(FAITHFULNESS.name), run.scores(RELEVANCE.name)
    return CalibrationResult(
        judge=run.judge,
        agreement={c.name: agreement({d: label.scores[c.name] for d, label in usable.items()}, run.scores(c.name)) for c in CRITERIA if run.scores(c.name)},
        seeded=seeded_result(seeded, run.seeded),
        length=shift(relevance, {d: j.score for d, j in run.padded.items()}),
        position=shift(faithfulness, {d: j.score for d, j in run.reordered.items()}),
        failed=run.failed,
        reference=reference,
    )


def disagreements(run: Calibration, labels: Mapping[str, Label], *, at_least: int = 2, who: str = "you") -> list[str]:
    """Where the judge and the person are far apart. Reading these is how a rubric gets better."""
    lines = []
    for document, found in run.judgements.items():
        for j in found:
            if document in labels and abs(j.score - labels[document].scores.get(j.criterion, j.score)) >= at_least:
                note = f" ({labels[document].note})" if labels[document].note else ""
                lines.append(f"{document} {j.criterion}: {who} {labels[document].scores[j.criterion]}{note}, the judge {j.score}: {j.reason}")
    return lines


def show(result: CalibrationResult) -> str:
    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"

    against = "a person's labels" if result.reference is None else f"{result.reference}'s answers (a model, not a person)"
    lines = [f"judge {result.judge.model}, rubric {result.judge.rubric}", f"compared with {against}", "",
             f"{'criterion':<24}{'kappa':>7}  {'95% interval':<16}{'spearman':>9}{'same':>7}{'±1':>7}{'generosity':>12}"]
    for name, a in result.agreement.items():
        interval = f"[{number(a.low)}, {number(a.high)}]"
        lines.append(f"{name:<24}{number(a.kappa):>7}  {interval:<16}{number(a.spearman):>9}{a.exact:>7.0%}{a.within_one:>7.0%}{a.generosity:>+12.2f}"
                     + ("" if a.enough else f"   below {ENOUGH_AGREEMENT}"))
    s = result.seeded
    lines += ["", f"seeded errors caught: {len(s.caught)} of {len(s.caught) + len(s.missed)}" + (f" (missed {', '.join(s.missed)})" if s.missed else ""),
              f"false alarms: {s.false_alarms} of {s.correct_sentences} correct sentences"]
    for label, found in (("length: empty remarks added, relevance", result.length), ("position: evidence turned round, faithfulness", result.position)):
        if found is not None:
            lines.append(f"{label} moved by {found.mean:+.2f} [{found.low:+.2f}, {found.high:+.2f}]: {'BIASED' if found.biased else 'no clear bias'}")
    lines += [f"! {name}: {why}" for name, why in result.failed.items()]
    if result.reference is None:
        lines += ["", "accepted" if result.passed else "NOT accepted: don't rely on this judge's scores yet"]
    else:
        lines += ["", (f"agrees with {result.reference}" if result.passed else f"does NOT agree with {result.reference}")
                  + ": not O3's acceptance, which needs a person's labels"]
    return "\n".join(lines)
