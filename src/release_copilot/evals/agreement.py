"""Does the judge agree with a person? Until that is known, its scores are only numbers.

Two measures, because they answer different questions:

- **Weighted kappa:** do they give the same score, and is that more than chance? A judge that is always one point
  too generous loses here.
- **Spearman:** do they put the documents in the same order? The same judge gets a perfect 1.0 here.

To compare two writers, the order is enough. To say "4 or better is good enough", as O4's gate will, the scores
themselves have to mean the same, so kappa is the one the acceptance uses.
"""

import random
from collections.abc import Mapping, Sequence
from statistics import mean

from pydantic import BaseModel, ConfigDict

from release_copilot.evals.rubrics import SCALE

ENOUGH_AGREEMENT = 0.6
RESAMPLES = 2000


class Agreement(BaseModel):
    """One criterion, judge against person. ``None``: can't be computed, because the scores don't vary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    documents: int
    kappa: float | None
    low: float | None  # the 95% interval of kappa: with 20 documents it is wide
    high: float | None
    spearman: float | None
    exact: float  # share of documents with the same score
    within_one: float  # share at most one point apart
    generosity: float  # judge minus person, on average. Above 0: the judge is too kind

    @property
    def enough(self) -> bool:
        return self.kappa is not None and self.kappa >= ENOUGH_AGREEMENT


# ------------------------------------------------------------------------------------------- YOUR PART


def weighted_kappa(human: Sequence[int], judge: Sequence[int]) -> float | None:
    """Cohen's kappa with quadratic weights. ``human[i]`` and ``judge[i]`` are the two scores of document ``i``.
    The contract is in tests/test_judge.py (the ``kappa`` tests).

        kappa = 1 - observed / expected

    - ``observed``: how far apart the two scores of the **same** document are: the mean of ``(h - j) ** 2``. The square
      is the "quadratic weight": being 2 points apart counts 4 times as much as 1 point.
    - ``expected``: how far apart they would be **by chance**: the same mean, but over every pair of a human score and a
      judge score, whichever documents they belong to (``n * n`` pairs). That is what you'd get by shuffling the judge's
      scores, so it keeps each rater's habits: a judge that always says 4 agrees a lot by luck, and gets no credit.

    So 1 is perfect, 0 is no better than chance, and below 0 is worse than chance.

    Step by step: human ``[1, 2, 3, 4, 5]``, judge ``[2, 3, 4, 5, 5]``.
    observed = (1 + 1 + 1 + 1 + 0) / 5 = 0.8. Over all 25 pairs, expected = 100 / 25 = 4.0. kappa = 1 - 0.8 / 4.0 = 0.8.

    - ``None`` when ``expected`` is 0: both gave every document the same one score, so there is nothing to agree about.
      It is not 1.0, however good it looks.
    - ``ValueError`` if the lengths differ, there are no scores, or a score isn't in ``SCALE``.
    """
    if len(human) != len(judge) or not human:
        raise ValueError("both sides need the same number of scores, at least one")
    if any(type(score) is not int or score not in SCALE for score in (*human, *judge)):
        raise ValueError(f"scores must be in {SCALE}")

    n = len(human)
    observed = sum((h - j) ** 2 for h, j in zip(human, judge, strict=True)) / n
    expected = sum((h - j) ** 2 for h in human for j in judge) / (n * n)
    return None if expected == 0 else 1 - observed / expected


# ------------------------------------------------------------------------------------------- the rest


def _ranks(values: Sequence[float]) -> list[float]:
    """Ranks from 1; equal values share the average of their places. A 1-5 scale is full of ties."""
    ordered = sorted(values)
    return [ordered.index(v) + (ordered.count(v) + 1) / 2 for v in values]


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    """The correlation of the ranks. None if one side doesn't vary."""
    if len(a) != len(b) or not a:
        raise ValueError("both sides need the same number of scores, at least one")
    x, y = _ranks(a), _ranks(b)
    mx, my = mean(x), mean(y)
    spread = (sum((i - mx) ** 2 for i in x) * sum((i - my) ** 2 for i in y)) ** 0.5
    return sum((i - mx) * (j - my) for i, j in zip(x, y, strict=True)) / spread if spread else None


def agreement(human: Mapping[str, int], judge: Mapping[str, int], *, seed: int = 0) -> Agreement:
    """Over the documents both have scored. The interval redraws *documents*: in O2 the scenarios were fixed and the
    runs varied; here the 20 documents stand for all the documents the judge will ever see."""
    shared = sorted(set(human) & set(judge))
    if not shared:
        raise ValueError("no document has both a label and a judgement")
    h, j = [human[d] for d in shared], [judge[d] for d in shared]
    rng, kappas = random.Random(seed), []
    for _ in range(RESAMPLES):
        drawn = [rng.randrange(len(shared)) for _ in shared]
        value = weighted_kappa([h[i] for i in drawn], [j[i] for i in drawn])
        if value is not None:  # a redraw where nothing varies says nothing
            kappas.append(value)
    kappas.sort()
    gaps = [b - a for a, b in zip(h, j, strict=True)]
    return Agreement(
        documents=len(shared), kappa=weighted_kappa(h, j),
        low=kappas[int(0.025 * (len(kappas) - 1))] if kappas else None, high=kappas[int(0.975 * (len(kappas) - 1))] if kappas else None,
        spearman=spearman(h, j), exact=mean(float(g == 0) for g in gaps), within_one=mean(float(abs(g) <= 1) for g in gaps), generosity=mean(gaps),
    )


assert SCALE == (1, 2, 3, 4, 5), "the worked example and the thresholds are for a 1-5 scale"
