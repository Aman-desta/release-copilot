"""Application settings, loaded once from the environment (and ``.env`` in the working directory).

Variables use the prefix ``RELEASE_COPILOT_``; nested models use ``__``, e.g. ``RELEASE_COPILOT_JIRA__API_TOKEN``.
Run commands from the repo root so ``.env`` is found; in containers, inject real environment variables instead.

Always load through ``get_settings()``: it fails fast at startup with an error that never contains input values.
"""

import re
from datetime import datetime
from functools import lru_cache
from typing import Literal, TypeVar
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

DB_URL_PREFIX = "postgresql+psycopg://"
SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")  # plain, unquoted Postgres identifier
PROD_SSLMODES = {"require", "verify-ca", "verify-full"}


class _Section(BaseModel):
    # str(ValidationError) must never echo raw values (they may be secrets). See also load_settings().
    model_config = ConfigDict(hide_input_in_errors=True, frozen=True)


class JiraSettings(_Section):
    base_url: AnyHttpUrl
    email: str
    api_token: SecretStr
    project_key: str


class GitHubSettings(_Section):
    base_url: AnyHttpUrl
    token: SecretStr
    owner: str
    repo: str


class AzureSettings(_Section):
    authority_url: AnyHttpUrl
    management_url: AnyHttpUrl
    tenant_id: str
    client_id: str
    client_secret: SecretStr
    subscription_id: str
    resource_group: str
    site: str


class SonarSettings(_Section):
    base_url: AnyHttpUrl
    token: SecretStr
    project_key: str


class ServiceNowSettings(_Section):
    base_url: AnyHttpUrl
    user: str
    password: SecretStr


class NotifySettings(_Section):
    # Incoming-webhook URLs carry their own credential, so they are secrets.
    teams_webhook_url: SecretStr | None = None
    slack_webhook_url: SecretStr | None = None

class RoleModel(_Section):
    model: str
    fallback: str | None = None
    temperature: float | None = None  # None = provider default (for reasoning models, usually 0)
    timeout_seconds: float | None = None  # None = LLMSettings.timeout_seconds


JudgeProvider = Literal["auto", "writer", "anthropic", "openai_compatible"]


class LLMSettings(_Section):
    provider: Literal["openai", "azure_openai", "litellm", "fake"] = "openai"

    openai_api_key: SecretStr | None = None

    azure_endpoint: AnyHttpUrl | None = None
    azure_api_key: SecretStr | None = None
    azure_api_version: str = "2024-10-21"

    litellm_base_url: AnyHttpUrl | None = None
    litellm_api_key: SecretStr | None = None

    # Per-request timeout and SDK retries (exponential backoff on connection errors, 408/409/429/5xx).
    # Worst-case latency of one call is about (retries + 1) x timeout + backoff, so keep these tight.
    timeout_seconds: float = 30.0
    max_retries: int = 3
    # When a role has a fallback, its primary retries only this often before the fallback takes over;
    # otherwise an outage waits through every primary retry first. The fallback keeps max_retries.
    retries_before_fallback: int = Field(default=1, ge=0)

    supervisor: RoleModel = Field(default_factory=lambda: RoleModel(model="gpt-4.1-mini", temperature=0.0))
    worker: RoleModel = Field(default_factory=lambda: RoleModel(model="gpt-4.1-mini", temperature=0.0))
    writer: RoleModel = Field(
        # Long release documents can legitimately take longer than a tool-calling turn.
        default_factory=lambda: RoleModel(model="gpt-4.1", fallback="gpt-4.1-mini", temperature=0.0, timeout_seconds=120.0)
    )
    # The judge must be at least as capable as the writer it grades; a reasoning model, so no temperature.
    # It should also be from another model family than the writer (``evals.judge.family_problem``), so it can have a
    # provider of its own (O3); ``judge_provider_for`` says which one a judge model is reached through.
    judge: RoleModel = Field(default_factory=lambda: RoleModel(model="o4-mini", timeout_seconds=120.0))
    # A model for one criterion, where ``judge.model`` isn't good enough at it (e.g. relevance=claude-sonnet-5-5).
    # It keeps the judge's other settings. The criterion names are checked by ``evals.judge.Judges``.
    judge_by_criterion: dict[str, str] = Field(default_factory=dict)
    judge_provider: JudgeProvider = "auto"
    # openai_compatible: any OpenAI-compatible endpoint and its key (Gemini, a LiteLLM proxy, a local server).
    judge_base_url: AnyHttpUrl | None = None
    judge_api_key: SecretStr | None = None
    # anthropic: Claude through Anthropic's own SDK. The key is optional: without it the SDK uses its own sign-in
    # (``ant auth login``) or ANTHROPIC_API_KEY in the environment. ``judge_effort``: how hard Claude thinks first.
    anthropic_api_key: SecretStr | None = None
    judge_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    allow_judge_same_as_writer: bool = False
    # G1: the prompt-injection classifier. Small and cheap: it reads every long untrusted text once.
    guard: RoleModel = Field(default_factory=lambda: RoleModel(model="gpt-4.1-nano", temperature=0.0))

    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 1536

    @model_validator(mode="after")
    def _provider_configuration(self) -> "LLMSettings":
        missing: list[str] = []
        if self.provider == "openai":
            if self.openai_api_key is None or not self.openai_api_key.get_secret_value():
                missing.append("openai_api_key")
        elif self.provider == "azure_openai":
            if self.azure_endpoint is None:
                missing.append("azure_endpoint")
            if self.azure_api_key is None or not self.azure_api_key.get_secret_value():
                missing.append("azure_api_key")
        elif self.provider == "litellm":
            if self.litellm_base_url is None:
                missing.append("litellm_base_url")
            if self.litellm_api_key is None or not self.litellm_api_key.get_secret_value():
                missing.append("litellm_api_key")

        if (self.judge_base_url is None) != (self.judge_api_key is None):
            raise ValueError("judge_base_url and judge_api_key must be set together")  # or a key would go to the wrong provider
        judges = {self.judge.model, *self.judge_by_criterion.values()}
        providers = {judge_provider_for(self, model) for model in judges}
        if "openai_compatible" in providers and self.judge_base_url is None:
            raise ValueError("judge_provider openai_compatible needs judge_base_url and judge_api_key")
        if self.judge_base_url is not None and providers != {"openai_compatible"}:
            raise ValueError(f"judge_base_url is set but a judge goes to {', '.join(sorted(providers - {'openai_compatible'}))}: set judge_provider to openai_compatible, or remove it")
        if "anthropic" in providers and self.judge.temperature is not None:
            raise ValueError("a Claude judge takes no temperature: current Claude models refuse it (use judge_effort)")
        if missing:
            raise ValueError(f"{self.provider} provider requires: {', '.join(missing)}")
        if not self.allow_judge_same_as_writer and self.writer.model in judges:
            raise ValueError("judge model must differ from writer model unless allow_judge_same_as_writer is true")
        return self


def judge_provider_for(llm: LLMSettings, model: str) -> Literal["writer", "anthropic", "openai_compatible"]:
    """Where a judge ``model`` is sent. ``auto``: to ``judge_base_url`` if one is set, to Anthropic for a ``claude-``
    model, otherwise to the writer's provider. The fake provider keeps every role offline, whatever the judge."""
    if llm.provider == "fake":
        return "writer"
    if llm.judge_provider != "auto":
        return llm.judge_provider
    if llm.judge_base_url is not None:
        return "openai_compatible"
    return "anthropic" if model.lower().startswith("claude") else "writer"


ContentMode = Literal["raw", "redacted", "hidden"]


class TracingSettings(_Section):
    """OpenTelemetry tracing (story O1). Off unless ``enabled``; each backend is on when its endpoint is set.

    ``content`` decides what prompts, tool output and exception messages look like in exported spans:
    ``redacted`` (default) runs the sanitizer over them, ``hidden`` replaces them with a size marker, ``raw``
    exports them unchanged (local debugging only: refused in production).
    """

    enabled: bool = False
    service_name: str = "release-copilot"
    content: ContentMode = "redacted"
    phoenix_endpoint: AnyHttpUrl | None = None  # OTLP/HTTP traces, e.g. http://localhost:6006/v1/traces
    phoenix_api_key: SecretStr | None = None  # sent as "Authorization: Bearer"; Phoenix requires it when auth is on
    langfuse_endpoint: AnyHttpUrl | None = None  # e.g. http://localhost:3000/api/public/otel/v1/traces
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None

    @model_validator(mode="after")
    def _langfuse_keys(self) -> "TracingSettings":
        if self.langfuse_endpoint is not None and not (self.langfuse_public_key and self.langfuse_secret_key):
            raise ValueError("langfuse_endpoint requires langfuse_public_key and langfuse_secret_key")
        return self


PiiDetectorName = Literal["regex", "presidio"]


class GuardSettings(_Section):
    """The sanitizer every untrusted text passes before a model, a store or an output sees it (story G1).

    ``pii_detectors``: ``regex`` (emails, Luhn-checked cards, SSNs, phone numbers) and ``presidio`` (adds names and
    other entities through spaCy NER). ``classifier``: ``llm`` adds the small-model injection classifier (role
    ``guard``) to the heuristics for texts of ``llm_min_chars`` or more; ``off`` uses the heuristics alone. A text
    whose injection score reaches ``quarantine_threshold`` is withheld.
    """

    # Presidio is optional (``uv add presidio-analyzer`` plus a spaCy model): without it, names are not detected.
    pii_detectors: tuple[PiiDetectorName, ...] = ("regex",)
    presidio_min_score: float = Field(default=0.5, ge=0.0, le=1.0)
    classifier: Literal["llm", "off"] = "llm"
    quarantine_threshold: float = Field(default=0.8, gt=0.0, le=1.0)
    llm_min_chars: int = Field(default=80, ge=1)


McpScope = Literal["evidence:read", "itsm:write"]


class McpClient(_Section):
    """One client allowed to call the MCP servers (story M1), with a static bearer token.

    Only the token's SHA-256 is stored: a leaked ``.env`` or config map gives no usable token. Make one with
    ``python -m release_copilot.mcp_servers token new <client_id> --scope evidence:read``; it prints the token once.
    """

    client_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scopes: tuple[McpScope, ...] = Field(min_length=1)
    expires_at: datetime | None = None  # timezone-aware; None = no expiry (rotate by hand)

    @field_validator("expires_at")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("expires_at needs a timezone, e.g. 2027-01-31T00:00:00Z")
        return value


class McpSettings(_Section):
    """The MCP servers (story M1): ``devops-evidence`` (read tools) and ``itsm`` (write tools), streamable HTTP.

    ``clients`` is JSON in the environment: ``RELEASE_COPILOT_MCP__CLIENTS='[{"client_id": "copilot", ...}]'``.
    With no clients, every request is refused (401). ``evidence_url`` / ``itsm_url`` are the URLs clients use (the
    OAuth resource ids in the 401 challenge); unset, ``http://{host}:{port}/mcp``. ``issuer_url`` names who issues
    tokens; unset, the server itself (static tokens from the ``token new`` command).

    The client side (story M2): ``tools_transport`` picks how the agents reach their tools. ``direct`` calls the T5
    tools in process; ``mcp`` calls the same tools on these servers (``evidence_url`` / ``itsm_url``), presenting
    ``client_token`` (a token issued by ``token new``, with the scopes of the servers it calls).
    """

    host: str = "127.0.0.1"
    evidence_port: int = Field(default=8101, ge=1, le=65535)
    itsm_port: int = Field(default=8102, ge=1, le=65535)
    evidence_url: AnyHttpUrl | None = None
    itsm_url: AnyHttpUrl | None = None
    issuer_url: AnyHttpUrl | None = None
    clients: tuple[McpClient, ...] = ()
    knowledge_dir: str = "knowledge"  # the release template and change policy served as resources (relative: cwd)
    tools_transport: Literal["direct", "mcp"] = "direct"
    client_token: SecretStr | None = None
    timeout_seconds: float = Field(default=30.0, gt=0, le=300)  # one tool call over MCP, end to end

    @model_validator(mode="after")
    def _unique_clients(self) -> "McpSettings":
        ids = [c.client_id for c in self.clients]
        hashes = [c.token_sha256 for c in self.clients]
        if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
            raise ValueError("mcp.clients: client ids and tokens must be unique")
        if self.tools_transport == "mcp" and self.client_token is None:
            raise ValueError("mcp.tools_transport=mcp needs mcp.client_token (issue one with `token new`)")
        return self


class DatabaseSettings(BaseSettings):
    """Only what reaching the database needs: what ``make migrate`` loads (Alembic, the checkpoint tables).

    Migrating needs no LLM key, no Jira token, no webhook: loading the full ``Settings`` would demand all of them.
    ``Settings`` extends this class, so the database rules are written once and the app gets them too.
    """

    model_config = SettingsConfigDict(
        env_prefix="RELEASE_COPILOT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
        frozen=True,
    )

    env: Literal["local", "test", "prod"] = "local"
    database_url: SecretStr
    db_schema: str = "copilot"
    # The long-term memory's pgvector column size (P2): fixed when ``make migrate`` creates the table, so it is a
    # database setting. ``Settings`` checks that the embeddings model produces vectors of this size.
    vector_dimensions: int = Field(default=1536, ge=1, le=16000)

    @field_validator("database_url")
    @classmethod
    def _psycopg3_driver(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith(DB_URL_PREFIX):
            raise ValueError(f"database_url must start with {DB_URL_PREFIX}")
        return value

    @field_validator("db_schema")
    @classmethod
    def _plain_identifier(cls, value: str) -> str:
        # The schema name is interpolated into SQL (search_path, Alembic, LangGraph setup): allow nothing that needs quoting.
        if not SCHEMA_NAME.fullmatch(value):
            raise ValueError("db_schema must match ^[a-z_][a-z0-9_]{0,62}$")
        return value

    @model_validator(mode="after")
    def _production_rules(self) -> "DatabaseSettings":
        if self.env == "prod":
            self._check_production()
        return self

    def _check_production(self) -> None:
        """Production-only rules. ``Settings`` extends this, so both classes run one check in one order."""
        url = urlsplit(self.database_url.get_secret_value())
        if url.username is not None and unquote(url.username) == "postgres":
            raise ValueError("production database connections must not use the postgres superuser")
        if parse_qs(url.query).get("sslmode", [""])[0] not in PROD_SSLMODES:
            raise ValueError(f"production database_url needs sslmode in {sorted(PROD_SSLMODES)}")

    def database_conninfo(self) -> str:
        """Plain libpq URL (``postgresql://``) for psycopg and the LangGraph checkpointer/store."""
        return self.database_url.get_secret_value().replace(DB_URL_PREFIX, "postgresql://", 1)


class Settings(DatabaseSettings):
    """Everything the app needs: the database (inherited) plus the integrations, models and tracing."""

    jira: JiraSettings
    github: GitHubSettings
    azure: AzureSettings
    sonar: SonarSettings
    servicenow: ServiceNowSettings
    notify: NotifySettings = Field(default_factory=NotifySettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)
    guard: GuardSettings = Field(default_factory=GuardSettings)
    mcp: McpSettings = Field(default_factory=McpSettings)

    @model_validator(mode="after")
    def _vectors_fit(self) -> "Settings":
        if self.llm.embedding_dimensions != self.vector_dimensions:
            raise ValueError("llm.embedding_dimensions must equal vector_dimensions: the memory's pgvector column has that size")
        return self

    def _check_production(self) -> None:
        # Tracing first, then the database rules (DatabaseSettings), then the integrations.
        if self.tracing.content == "raw":
            raise ValueError("production traces can't export raw content: set tracing.content to redacted or hidden")
        super()._check_production()
        insecure = [name for name, value in self.integration_urls() if not value.startswith("https://")]
        if self.mcp.tools_transport == "mcp":  # the agents' tool calls carry the bearer token: never in clear text
            insecure += [f"mcp.{name}" for name in ("evidence_url", "itsm_url")
                         if not str(getattr(self.mcp, name) or "").startswith("https://")]
        if insecure:
            raise ValueError(f"production integration URLs must use https: {', '.join(insecure)}")

    def integration_urls(self) -> list[tuple[str, str]]:
        """Every URL the app calls, by setting name. Webhook URLs are secrets: never log the values."""
        urls: list[tuple[str, str]] = []
        for section_name in ("jira", "github", "azure", "sonar", "servicenow", "notify", "tracing"):
            section = getattr(self, section_name)
            for field_name in type(section).model_fields:
                value = getattr(section, field_name)
                if isinstance(value, AnyHttpUrl):
                    urls.append((f"{section_name}.{field_name}", str(value)))
                elif isinstance(value, SecretStr) and field_name.endswith("_url"):
                    urls.append((f"{section_name}.{field_name}", value.get_secret_value()))
        return urls


class SettingsError(RuntimeError):
    """Invalid configuration. The message lists field locations and reasons only, never input values."""


S = TypeVar("S", bound=DatabaseSettings)


def _load(cls: type[S], overrides: dict[str, object]) -> S:
    try:
        return cls(**overrides)  # type: ignore[arg-type]
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'settings'}: {e['msg']}" for e in exc.errors())
        # "from None" drops the original exception, whose .errors() still holds the raw (secret) inputs.
        raise SettingsError(f"Invalid configuration ({exc.error_count()} errors): {problems}") from None


def load_settings(**overrides: object) -> Settings:
    return _load(Settings, overrides)


def load_database_settings(**overrides: object) -> DatabaseSettings:
    """The database settings alone, for ``make migrate``: no integration or model configuration needed."""
    return _load(DatabaseSettings, overrides)


@lru_cache
def get_settings() -> Settings:
    return load_settings()
