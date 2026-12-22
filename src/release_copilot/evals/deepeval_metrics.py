"""The same two questions asked with DeepEval's metrics, to compare with our own judge (O3).

DeepEval is optional and not a dependency yet: ``uv add --dev deepeval``. **Written from its documentation and not
run against the library yet**; ``tests/test_judge.py`` has a test that runs once it is installed.

What differs from our judge:

- ``FaithfulnessMetric`` splits the document into claims and returns the share that is truthful, 0 to 1. By default
  a claim the evidence simply doesn't mention counts as truthful; ``penalize_ambiguous_claims`` changes that.
- ``GEval`` takes criteria in plain words and returns 0 to 1.
- Neither says which sentence is wrong in a form code can check, so ``verdict_problems`` has nothing to work with.
"""

import asyncio
import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

from release_copilot.evals.document import WrittenDocument
from release_copilot.evals.rubrics import FAITHFULNESS, RELEVANCE

NAMES = {"deepeval_faithfulness": FAITHFULNESS.name, "deepeval_relevance": RELEVANCE.name}  # metric -> our criterion
QUESTION = "Write release notes for a change advisory board from the evidence."


class DeepEvalMissing(RuntimeError):
    """DeepEval isn't installed."""


class LibraryScore(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


def _metrics(model: BaseChatModel, name: str) -> tuple[dict[str, Any], Any]:
    # Both have to be set before the import. No usage statistics to a third party; and no reading of the .env files in
    # the working directory: DeepEval would copy them into os.environ, so real keys and settings would reach code
    # (and tests) that was built not to read them. Our settings read .env themselves, into Settings only.
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
    os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")
    try:
        from deepeval.metrics import (  # type: ignore[import-not-found]
            FaithfulnessMetric,
            GEval,
        )
        from deepeval.models import DeepEvalBaseLLM  # type: ignore[import-not-found]
        from deepeval.test_case import (  # type: ignore[import-not-found]
            LLMTestCase,
            SingleTurnParams,
        )
    except ImportError as exc:
        raise DeepEvalMissing("DeepEval isn't installed: uv add --dev deepeval") from exc

    class OurModel(DeepEvalBaseLLM):  # type: ignore[misc]
        """The judge role's model, so both judges differ only in method, not in model."""

        def load_model(self, *args: Any, **kwargs: Any) -> Any:  # annotated as DeepEvalBaseLLM; its docs return the wrapped model
            return model

        def get_model_name(self) -> str:
            return name

        def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
            return model.invoke(prompt).text if schema is None else model.with_structured_output(schema).invoke(prompt)

        async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
            return (await model.ainvoke(prompt)).text if schema is None else await model.with_structured_output(schema).ainvoke(prompt)

    ours = OurModel()
    return {
        "deepeval_faithfulness": FaithfulnessMetric(model=ours, include_reason=True, penalize_ambiguous_claims=True, async_mode=False),
        "deepeval_relevance": GEval(
            name="Relevance", criteria=f"{RELEVANCE.question} {RELEVANCE.looks_for}", model=ours, async_mode=False,
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT]),
    }, LLMTestCase


async def library_scores(model: BaseChatModel, name: str, document: WrittenDocument) -> tuple[LibraryScore, ...]:
    """Both metrics for one document. New metric objects each time: they keep their last score as state."""
    metrics, case_type = _metrics(model, name)
    case = case_type(input=QUESTION, actual_output=document.numbered(), retrieval_context=document.evidence.splitlines())
    scores = []
    for metric_name, metric in metrics.items():
        await asyncio.to_thread(metric.measure, case)
        scores.append(LibraryScore(metric=metric_name, score=metric.score, reason=metric.reason or ""))
    return tuple(scores)
