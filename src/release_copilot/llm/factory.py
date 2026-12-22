"""Model factory: one place that turns ``settings.llm`` into chat and embedding models (story F3).

- ``get_chat_model(role)``: the role's primary model, cached; carries ``metadata["copilot_role"]`` for usage/traces.
- ``get_resilient_model(role, prepare)``: primary plus the role's fallback; ``prepare`` (bind_tools,
  with_structured_output, ...) is applied to each model *before* ``with_fallbacks``, whose result has neither.
- ``get_embeddings()``: embeddings for memory and policy RAG.

Credentials and endpoints are validated by ``LLMSettings`` at startup, so the factory does not re-check them.
"""

from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings, ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from release_copilot.config import LLMSettings, RoleModel, get_settings, judge_provider_for
from release_copilot.llm.fake import FakeChatModel

Role = Literal["supervisor", "worker", "writer", "judge", "guard"]
ROLES: tuple[Role, ...] = ("supervisor", "worker", "writer", "judge", "guard")



def _anthropic_errors() -> tuple[tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    """Anthropic's transient errors and its base error, if its SDK is installed (it is optional: a Claude judge)."""
    try:
        import anthropic  # pyright: ignore[reportMissingImports]  (optional)
    except ImportError:
        return (), ()
    return (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError), (anthropic.APIError,)


# Worth retrying on another model. Not 400/401/403/404: those are bugs or config errors a fallback would hide.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
    *_anthropic_errors()[0],
)
# Anything a provider raises: for commands that report an error in a line instead of a traceback.
PROVIDER_ERRORS: tuple[type[BaseException], ...] = (openai.OpenAIError, *_anthropic_errors()[1])
# A judge thinks before it answers. Also the default when JUDGE__MODEL is set in the environment, which replaces the
# whole judge setting, the 120 s of LLMSettings' default with it.
JUDGE_TIMEOUT_SECONDS = 300.0
# Room for Claude's thinking and the answer, without streaming (larger values need it to avoid HTTP timeouts).
CLAUDE_MAX_TOKENS = 16_000


def _model_settings(role: Role) -> tuple[LLMSettings, RoleModel]:
    if role not in ROLES:
        raise ValueError(f"unknown model role: {role}")
    llm = get_settings().llm
    return llm, getattr(llm, role)


def _secret(value: SecretStr | None) -> SecretStr:
    assert value is not None, "validated by LLMSettings"
    return value


def _chat_model(role: Role, llm: LLMSettings, role_model: RoleModel, *, name: str, max_retries: int) -> BaseChatModel:
    metadata = {"copilot_role": role}
    if llm.provider == "fake":
        return FakeChatModel(model_name=name, metadata=metadata)

    default_timeout = JUDGE_TIMEOUT_SECONDS if role == "judge" else llm.timeout_seconds
    common: dict[str, Any] = {
        "timeout": role_model.timeout_seconds or default_timeout,
        "max_retries": max_retries,
        "metadata": metadata,
    }
    if role_model.temperature is not None:
        common["temperature"] = role_model.temperature

    if role == "judge":
        where = judge_provider_for(llm, name)
        if where == "openai_compatible":
            return ChatOpenAI(model=name, base_url=str(llm.judge_base_url), api_key=_secret(llm.judge_api_key), **common)
        if where == "anthropic":
            return _claude(name, llm, common)
    if llm.provider == "azure_openai":
        # On Azure the configured "model" is the deployment name.
        return AzureChatOpenAI(
            azure_deployment=name,
            azure_endpoint=str(llm.azure_endpoint),
            api_key=_secret(llm.azure_api_key),
            api_version=llm.azure_api_version,
            **common,
        )
    if llm.provider == "litellm":
        return ChatOpenAI(model=name, base_url=str(llm.litellm_base_url), api_key=_secret(llm.litellm_api_key), **common)
    return ChatOpenAI(model=name, api_key=_secret(llm.openai_api_key), **common)


def _claude(name: str, llm: LLMSettings, common: dict[str, Any]) -> BaseChatModel:
    """Claude through Anthropic's own SDK. Without ``anthropic_api_key`` the SDK finds the credentials itself: an
    ``ant auth login`` sign-in, or ANTHROPIC_API_KEY in the environment. Thinking is always on for current Claude
    models; ``judge_effort`` sets how much. No server-side fallback to another model: a judge must stay one model."""
    try:
        from langchain_anthropic import ChatAnthropic  # pyright: ignore[reportMissingImports]  (optional)
    except ImportError as exc:
        raise RuntimeError("a Claude judge needs langchain-anthropic: uv add langchain-anthropic") from exc
    common = {k: v for k, v in common.items() if k != "temperature"}  # refused by current Claude models
    if llm.anthropic_api_key is not None:
        common["api_key"] = llm.anthropic_api_key
    return ChatAnthropic(model=name, max_tokens=CLAUDE_MAX_TOKENS, effort=llm.judge_effort, **common)


def build_chat_model(role: Role, llm: LLMSettings) -> BaseChatModel:
    """The primary model for ``role`` under the given settings. Not cached: the evals (O2) compare several
    configurations in one process. The application itself uses ``get_chat_model``."""
    if role not in ROLES:
        raise ValueError(f"unknown model role: {role}")
    role_model: RoleModel = getattr(llm, role)
    return _chat_model(role, llm, role_model, name=role_model.model, max_retries=llm.max_retries)


@lru_cache
def get_chat_model(role: Role) -> BaseChatModel:
    """The primary model for ``role``, with the full retry budget. Cached per role; never calls the network."""
    llm, _ = _model_settings(role)
    return build_chat_model(role, llm)


def get_resilient_model(role: Role, prepare: Callable[[BaseChatModel], Runnable] | None = None) -> Runnable:
    """Primary with the role's fallback (if configured), with ``prepare`` applied to each model first.

    With a fallback, the primary retries only ``retries_before_fallback`` times, so an outage switches models in
    seconds instead of waiting through every primary retry; the fallback keeps the full ``max_retries``.
    """
    llm, role_model = _model_settings(role)
    prepare = prepare or (lambda model: model)
    if not role_model.fallback:
        return prepare(get_chat_model(role))

    primary = _chat_model(role, llm, role_model, name=role_model.model, max_retries=llm.retries_before_fallback)
    fallback = _chat_model(role, llm, role_model, name=role_model.fallback, max_retries=llm.max_retries)
    return prepare(primary).with_fallbacks([prepare(fallback)], exceptions_to_handle=TRANSIENT_ERRORS)


@lru_cache
def get_embeddings() -> Embeddings:
    llm = get_settings().llm
    if llm.provider == "fake":
        return DeterministicFakeEmbedding(size=llm.embedding_dimensions)
    common: dict[str, Any] = {
        "dimensions": llm.embedding_dimensions,
        "timeout": llm.timeout_seconds,
        "max_retries": llm.max_retries,
    }
    if llm.provider == "azure_openai":
        return AzureOpenAIEmbeddings(
            azure_deployment=llm.embedding_model,
            azure_endpoint=str(llm.azure_endpoint),
            api_key=_secret(llm.azure_api_key),
            api_version=llm.azure_api_version,
            **common,
        )
    if llm.provider == "litellm":
        return OpenAIEmbeddings(model=llm.embedding_model, base_url=str(llm.litellm_base_url), api_key=_secret(llm.litellm_api_key), **common)
    return OpenAIEmbeddings(model=llm.embedding_model, api_key=_secret(llm.openai_api_key), **common)
