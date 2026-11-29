"""Deterministic chat model (and embeddings) for tests and offline runs (``RELEASE_COPILOT_LLM__PROVIDER=fake``).

- Replies come from a script (``responses``), consumed in order; the last one repeats once the script runs out.
- ``bind_tools`` works (the tools are recorded), so agents and ``with_structured_output`` run unchanged:
  script an ``AIMessage`` with ``tool_calls`` to answer as a tool call or a structured output.
- ``usage_metadata`` is filled (about 4 characters per token), so usage and cost tracking can be tested.
- A model name starting with ``fail`` raises ``openai.APIConnectionError``: use it to exercise fallbacks.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

import httpx
import openai
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


class FakeChatModel(BaseChatModel):
    model_name: str = "fake-model"
    # str first: AIMessage's validator crashes on a plain string instead of rejecting it, which breaks the union.
    responses: list[str | AIMessage] = Field(default_factory=lambda: ["ok"])
    calls: list[list[BaseMessage]] = Field(default_factory=list)  # every prompt received, for assertions
    bound_tools: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def bind_tools(self, tools: Sequence[dict[str, Any] | type | BaseTool | Any], **kwargs: Any) -> "FakeChatModel":  # type: ignore[override]
        clone = self.model_copy(update={"bound_tools": [convert_to_openai_tool(t) for t in tools]})
        # The clone shares the call log with the original, and the script position is derived from it, so every
        # binding reads one script, like one model behind many bindings. (Agents re-bind tools on every turn.)
        clone.calls = self.calls
        return clone

    def _next(self) -> AIMessage:
        position = len(self.calls) - 1  # this call is already logged
        reply = self.responses[min(position, len(self.responses) - 1)]
        return reply.model_copy(deep=True) if isinstance(reply, AIMessage) else AIMessage(content=reply)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.model_name.startswith("fail"):
            raise openai.APIConnectionError(request=httpx.Request("POST", "http://fake/v1/chat/completions"))
        self.calls.append(messages)
        message = self._next()
        prompt_tokens = sum(_tokens(str(m.content)) for m in messages)
        completion_tokens = _tokens(str(message.content) or str(message.tool_calls))
        message.usage_metadata = {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        message.response_metadata = {"model_name": self.model_name, "finish_reason": "stop"}
        return ChatResult(generations=[ChatGeneration(message=message)], llm_output={"model_name": self.model_name})


class KeywordEmbeddings(Embeddings):
    """Deterministic embeddings where texts that share words are similar: for memory tests and offline runs.

    ``DeterministicFakeEmbedding`` gives every text an unrelated random vector, so only identical texts match;
    semantic deduplication and recall need *near* matches. Here each word (lowercased, a plural ``s`` dropped,
    stop words skipped) adds 1 to a dimension chosen by a stable hash, and the vector is L2-normalised: the cosine
    similarity of two texts grows with the words they share. Not a language model: synonyms don't match.
    """

    _STOP = frozenset({
        "a", "an", "and", "applies", "are", "as", "at", "be", "before", "by", "for", "from", "in", "into", "is", "it",
        "its", "of", "on", "or", "the", "this", "to", "was", "with", "when",
    })

    def __init__(self, size: int = 256) -> None:
        self.size = size

    def _words(self, text: str) -> list[str]:
        words = (w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", text.lower()))
        return [w for w in words if w not in self._STOP]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in self._words(text):
            vector[int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "big") % self.size] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
