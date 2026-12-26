"""The Toolbox: owns the integration clients and hands each agent exactly the tools it may use.

    async with Toolbox.from_settings() as box:
        evidence_tools = box.tools(domains={"jira", "github"})          # read-only by default
        writer_tools = box.tools(domains={"jira"}, access={"read", "write"})

Read-only is the default: a caller has to ask for write tools explicitly, so evidence workers can't get them
by accident. High-risk writes (change requests, approvals, slot swaps) are not tools at all: they're
deterministic workflow steps behind human approval (A6–A8).

Every write-capable client gets the Toolbox's ``ActionGate`` (G2): each of its writes is checked against the
action policy first, whoever calls it (``integrations/audit.py``, ``guard/actions.py``).
"""

from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from langchain_core.tools import BaseTool

from release_copilot.config import Settings, get_settings
from release_copilot.guard.actions import ActionGate, ActionPolicy, load_action_policy
from release_copilot.guard.injection import InjectionClassifier
from release_copilot.guard.sanitizer import Sanitizer
from release_copilot.integrations import clients
from release_copilot.integrations.azure import AzureAppServiceClient
from release_copilot.integrations.github import GitHubClient
from release_copilot.integrations.jira import JiraClient
from release_copilot.integrations.notify import Notifier
from release_copilot.integrations.servicenow import ServiceNowClient
from release_copilot.integrations.sonar import SonarClient
from release_copilot.tools.base import Access

DOMAINS = ("jira", "github", "sonar", "azure", "servicenow")


class ToolSource(Protocol):
    """Where agents get their tools: the ``Toolbox`` (in process) or ``McpTools`` (the same tools over MCP, M2).

    Both filter the same way, so per-agent tool filtering (a worker gets exactly its spec's read tools) is one rule
    whatever the transport."""

    def tools(self, *, domains: Collection[str] | None = None, access: Collection[Access] = ("read",)) -> list[BaseTool]: ...


@dataclass
class Toolbox:
    settings: Settings
    jira: JiraClient
    github: GitHubClient
    sonar: SonarClient
    azure: AzureAppServiceClient
    servicenow: ServiceNowClient
    notifiers: list[Notifier] = field(default_factory=list)  # Teams/Slack: not tools, the approval step's cards (A7)
    # G1: every tool result and the collected evidence pass it. Regexes and heuristics unless built from settings.
    sanitizer: Sanitizer = field(default_factory=Sanitizer)
    # G2: the rules every write is checked against; the gate is built from it and given to each writing client.
    action_policy: ActionPolicy = field(default_factory=load_action_policy)
    gate: ActionGate = field(init=False, repr=False)
    _built: list[BaseTool] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.gate = ActionGate(self.action_policy, servicenow=self.servicenow, integration_hosts=integration_hosts(self.settings))
        for client in (self.jira, self.github, self.azure, self.servicenow, *self.notifiers):
            client.action_gate = self.gate  # type: ignore[attr-defined]  (read by @audited)

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        classifier: InjectionClassifier | None = None,
    ) -> "Toolbox":
        """The clients from settings, and the sanitizer from ``settings.guard``. ``classifier`` is the injection
        classifier (a model, so the caller builds it: ``LlmInjectionClassifier(get_chat_model("guard"))``)."""
        s = settings or get_settings()
        return cls(
            settings=s,
            jira=clients.jira_client(s, transport=transport),
            github=clients.github_client(s, transport=transport),
            sonar=clients.sonar_client(s, transport=transport),
            azure=clients.azure_client(s, transport=transport),
            servicenow=clients.servicenow_client(s, transport=transport),
            notifiers=clients.notifiers(s, transport=transport),
            sanitizer=Sanitizer.from_settings(s.guard, classifier=classifier),
        )

    async def aclose(self) -> None:
        for client in (self.jira, self.github, self.sonar, self.azure, self.servicenow, *self.notifiers):
            await client.aclose()

    async def __aenter__(self) -> "Toolbox":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def all_tools(self) -> list[BaseTool]:
        if self._built is None:
            from release_copilot.tools import azure, github, jira, servicenow, sonar

            builders: list[Callable[[Toolbox], list[BaseTool]]] = [jira.build, github.build, sonar.build, azure.build, servicenow.build]
            self._built = [tool for build in builders for tool in build(self)]
            names = [t.name for t in self._built]
            duplicates = {n for n in names if names.count(n) > 1}
            if duplicates:
                raise ValueError(f"duplicate tool names: {sorted(duplicates)}")
        return self._built

    def tools(self, *, domains: Collection[str] | None = None, access: Collection[Access] = ("read",)) -> list[BaseTool]:
        """Tools filtered by domain and access. Read-only unless ``access`` explicitly includes ``"write"``."""
        return filter_tools(self.all_tools(), domains=domains, access=access)


def filter_tools(tools: Iterable[BaseTool], *, domains: Collection[str] | None, access: Collection[Access]) -> list[BaseTool]:
    """``tools`` whose metadata has an ``access`` in ``access`` and (unless None) a ``domain`` in ``domains``."""
    unknown = set(domains or ()) - set(DOMAINS)
    if unknown:
        raise ValueError(f"unknown tool domains: {sorted(unknown)}")
    return [t for t in tools if _meta(t, "access") in access and (domains is None or _meta(t, "domain") in domains)]


def integration_hosts(settings: Settings) -> tuple[str, ...]:
    """The hosts of the configured systems: links to them (the evidence) are allowed in what the copilot writes."""
    urls = (settings.jira.base_url, settings.github.base_url, settings.sonar.base_url, settings.servicenow.base_url,
            settings.azure.management_url)
    return tuple(sorted({u.host for u in urls if u.host}))


def _meta(tool: BaseTool, key: str) -> Any:
    return (tool.metadata or {}).get(key)
