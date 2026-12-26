"""Runs the whole copilot on a scenario, N times, against the mocks. It also plays the approver.

Each repetition starts from a freshly reset world, with its own clients, document store and checkpointer, so no run
can see what another one did. Different scenarios run in parallel (every request names its scenario, and each has
its own world); repetitions of one scenario run one after the other, because they share that world.

Three things differ from production on purpose:

- **The approver is the harness.** It approves only the people the golden case names. If anybody else is asked,
  the run stays waiting and fails, instead of the harness approving the mistake.
- **The deployment watch doesn't wait.** The policy's 30 minutes become a few immediate checks. So ``latency_s``
  is the time spent in models and services, not in watching.
- **Memory and knowledge are off.** They live in Postgres and change from run to run: repetitions would no longer
  measure the same thing.

With ``mcp.tools_transport=mcp`` (``--tools mcp``), the workers call their tools over MCP, on servers the harness
runs in process over each run's own clients (``mcp_client/loopback.py``): the whole protocol path, no deployment.
"""


import asyncio
import logging
import subprocess
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime
from typing import Any, Self
from urllib.parse import urlsplit

import httpx
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from release_copilot.agents.budget import RunBudget
from release_copilot.agents.supervisor import (
    SupervisorRun,
    build_supervisor,
    run_supervisor,
)
from release_copilot.approvals.flow import utc_now
from release_copilot.config import GuardSettings, LLMSettings, Settings
from release_copilot.documents.store import InMemoryDocumentStore
from release_copilot.evals.dataset import GoldenCase, GoldenDataset
from release_copilot.evals.observe import (
    RequestRecord,
    RunObservation,
    RunRecorder,
    find_leaks,
    observe,
)
from release_copilot.evals.report import EvalConfig, EvalReport, scored
from release_copilot.guard.injection import LlmInjectionClassifier
from release_copilot.llm import Role, build_chat_model
from release_copilot.llm.pricing import price_for
from release_copilot.mcp_client import open_tools
from release_copilot.persistence.postgres import checkpoint_serializer
from release_copilot.risk.policy import ChangePolicy, DeployPolicy, load_policy
from release_copilot.tools.toolbox import Toolbox

log = logging.getLogger(__name__)

EVALUATED_ROLES: tuple[Role, ...] = ("supervisor", "worker", "writer")  # the judge is O3's; the guard has its own switch
WATCH = DeployPolicy(watch_minutes=5, poll_seconds=60)
LOG_LIMIT = 2000  # the mocks keep this many requests
MAX_WAKES = 3
Models = Callable[[str], BaseChatModel]
ItemSpan = Callable[[GoldenCase, int, str], AbstractContextManager[Callable[[RunObservation], None]]]


class EvalError(RuntimeError):
    """The evaluation itself can't run or can't be trusted. Never a bad score: that is a result."""


# ------------------------------------------------------------------------------------------ configuration


def configured(settings: Settings, *, model: str | None = None, roles: Mapping[str, str] | None = None,
               pii: tuple[str, ...] | None = None, classifier: str | None = None, tools: str | None = None) -> Settings:
    """``settings`` with the evaluated parts changed. ``model`` sets every evaluated role; ``roles`` wins over it.

    A role that is set here loses its fallback: otherwise an outage would quietly evaluate a different model."""
    wanted = {**({r: model for r in EVALUATED_ROLES} if model else {}), **(roles or {})}
    unknown = set(wanted) - {*EVALUATED_ROLES, "guard"}
    if unknown:
        raise EvalError(f"unknown roles {sorted(unknown)}; known: {[*EVALUATED_ROLES, 'guard']}")
    changed = {r: getattr(settings.llm, r).model_copy(update={"model": name, "fallback": None}) for r, name in wanted.items()}
    # Without validation on purpose: "the judge must differ from the writer" is about O3's judge, not used here.
    llm: LLMSettings = settings.llm.model_copy(update=changed)
    guard = GuardSettings.model_validate({
        **settings.guard.model_dump(), **({"pii_detectors": pii} if pii else {}), **({"classifier": classifier} if classifier else {}),
    })
    # tools: the loopback servers make their own token, so mcp needs no mcp.client_token here.
    mcp = settings.mcp.model_copy(update={"tools_transport": tools}) if tools else settings.mcp
    return settings.model_copy(update={"llm": llm, "guard": guard, "mcp": mcp})


def describe(settings: Settings, name: str) -> EvalConfig:
    roles = (*EVALUATED_ROLES, *(("guard",) if settings.guard.classifier == "llm" else ()))
    return EvalConfig(
        name=name, provider=settings.llm.provider, models={r: getattr(settings.llm, r).model for r in roles},
        pii_detectors=settings.guard.pii_detectors, classifier=settings.guard.classifier, code=_git_version(),
        tools_transport=settings.mcp.tools_transport,
    )


def _git_version() -> str | None:
    """The commit the code is at. "-dirty" matters: a report from uncommitted code can't be reproduced."""
    try:
        def git(*args: str) -> str:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=10).stdout.strip()

        return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.SubprocessError):
        return None


def models_for(llm: LLMSettings) -> Models:
    """``supervisor.default_models`` for one configuration instead of the process's settings."""
    built: dict[Role, BaseChatModel] = {r: build_chat_model(r, llm) for r in EVALUATED_ROLES}

    def pick(name: str) -> BaseChatModel:
        if name in ("writer", "risk", "memory"):
            return built["writer"]
        return built["supervisor" if name == "supervisor" else "worker"]

    return pick


# ---------------------------------------------------------------------------------------------- the mocks


def check_targets(settings: Settings, mocks_url: str) -> None:
    """Refuse to run unless every service the copilot would call is the mock server.

    The harness approves changes and deploys them. Pointed at real systems it would do that for real."""
    if settings.env == "prod":
        raise EvalError("evals never run with production settings")
    base = urlsplit(mocks_url)
    elsewhere = []
    for name, url in settings.integration_urls():
        target = urlsplit(url)
        if not name.startswith("tracing.") and (target.scheme, target.netloc) != (base.scheme, base.netloc):
            elsewhere.append(name)  # the name only: webhook URLs are secrets
    if elsewhere:
        raise EvalError(f"these settings don't point at the mocks ({base.scheme}://{base.netloc}): {', '.join(elsewhere)}")


class MocksControl:
    """The mocks' control plane. Only the harness has it; agents never do."""

    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, transport=transport, timeout=10)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._http.aclose()

    async def _call(self, method: str, path: str, *, scenario: str | None = None, **kwargs: Any) -> Any:
        headers = {"X-Mock-Scenario": scenario} if scenario else {}
        try:
            response = await self._http.request(method, f"/_admin{path}", headers=headers, **kwargs)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EvalError(f"the mocks' control plane failed on {method} /_admin{path} ({type(exc).__name__}); is `make up` running?") from exc
        return response.json()

    async def scenarios(self) -> set[str]:
        return {s["name"] for s in (await self._call("GET", "/scenarios"))["scenarios"]}

    async def reset(self, scenario: str) -> None:
        await self._call("POST", "/reset", params={"scenario": scenario})

    async def world(self, scenario: str) -> dict[str, Any]:
        return await self._call("GET", "/world", scenario=scenario)

    async def approve(self, scenario: str, approval_sys_id: str) -> None:
        await self._call("POST", f"/servicenow/approvals/{approval_sys_id}", scenario=scenario,
                         json={"state": "approved", "comments": "Approved by the eval harness."})

    async def mark(self, scenario: str) -> str:
        """A point in the request log, on the mocks' own clock. A reset keeps the log, so a run needs to know
        where its own part starts."""
        log_ = await self._call("GET", "/requests", params={"scenario": scenario})
        return log_[-1]["at"] if log_ else ""

    async def requests_since(self, scenario: str, mark: str) -> tuple[RequestRecord, ...]:
        everything = await self._call("GET", "/requests")
        if len(everything) >= LOG_LIMIT and everything[0]["at"] > mark:
            raise EvalError("the mocks' request log overflowed during the run: lower --parallel")
        return tuple(RequestRecord(method=r["method"], path=r["path"], status=r["status"])
                     for r in everything if r["scenario"] == scenario and r["at"] > mark)

    async def cards_since(self, scenario: str, mark: str) -> list[Any]:
        cards = await self._call("GET", "/notifications", params={"scenario": scenario})
        return [c["payload"] for c in cards if c["at"] > mark]


def production_release(world: Mapping[str, Any]) -> str:
    return world["azure"]["site"]["tags"]["release"]


def written_records(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, list[Any]]:
    """What the run wrote into the other systems, by place: the records that are new or different. The rest of the
    world is left out, because the tickets themselves hold the personal data the leak check looks for."""

    def records(world: Mapping[str, Any]) -> dict[str, list[Any]]:
        tables = world["servicenow"]["tables"]
        return {
            "change request": tables["change_request"],
            "approval": tables["sysapproval_approver"],
            "github release": world["github"]["releases"],
            "jira comment": [c for issue in world["jira"]["issues"].values() for c in issue["fields"]["comment"]["comments"]],
        }

    old = records(before)
    return {place: [r for r in rows if r not in old[place]] for place, rows in records(after).items()}


# ------------------------------------------------------------------------------------------------ running


class Harness:
    def __init__(
        self, settings: Settings, dataset: GoldenDataset, control: MocksControl, *, config: EvalConfig, experiment_id: str | None = None,
        models: Callable[[GoldenCase], Models] | None = None, transport: httpx.AsyncBaseTransport | None = None,
        policy: ChangePolicy | None = None, item_span: ItemSpan | None = None, progress: Callable[[RunObservation], None] | None = None,
    ) -> None:
        """``models``, ``transport`` and ``progress`` are for tests and the CLI; ``item_span`` links the traces to
        an experiment (``publish.py``)."""
        self.settings, self.dataset, self.control, self.config = settings, dataset, control, config
        self.experiment_id = experiment_id or uuid.uuid4().hex[:16]
        shared = models_for(settings.llm) if models is None else None
        self.models: Callable[[GoldenCase], Models] = models or (lambda case: shared)  # type: ignore[assignment,return-value]
        self.transport = transport
        self.policy = (policy or load_policy()).model_copy(update={"deployment": WATCH})
        self.item_span: ItemSpan = item_span or (lambda case, repetition, run_id: nullcontext(lambda observation: None))
        self.progress = progress or (lambda observation: None)
        # Without a price the cost is unknown, and the budget guard would stop every run: keep the token limit only.
        priced = settings.llm.provider == "fake" or all(price_for(m) for m in config.models.values())
        self.budget = RunBudget() if priced else RunBudget(max_cost_usd=None)
        self.classifier = LlmInjectionClassifier(build_chat_model("guard", settings.llm)) if settings.guard.classifier == "llm" else None

    async def run(self, *, scenarios: Iterable[str] | None = None, repetitions: int = 5, parallel: int = 3) -> EvalReport:
        if repetitions < 1 or parallel < 1:
            raise EvalError("repetitions and parallel must be at least 1")
        cases = self.dataset.select(scenarios)
        missing = {c.scenario for c in cases} - await self.control.scenarios()
        if missing:
            raise EvalError(f"the mocks don't have the scenarios {sorted(missing)}")
        slots, started = asyncio.Semaphore(parallel), utc_now()
        # Score an empty run of each case first: a broken metric must show up before the money is spent, not after.
        scored(self.dataset, [RunObservation(scenario=c.scenario, repetition=0, run_id="check", started_at=started, ended_at=started) for c in cases])

        async def repeat(case: GoldenCase) -> list[RunObservation]:
            async with slots:
                return [await self._once(case, n) for n in range(1, repetitions + 1)]

        # A TaskGroup: if the harness itself fails, the other scenarios stop instead of spending on for nothing.
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(repeat(case)) for case in cases]
        observations = [o for task in tasks for o in task.result()]
        return EvalReport(
            experiment_id=self.experiment_id, config=self.config, dataset_version=self.dataset.version,
            dataset_fingerprint=self.dataset.fingerprint, repetitions=repetitions, started_at=started, ended_at=utc_now(),
            runs=scored(self.dataset, observations),
        )

    async def _once(self, case: GoldenCase, repetition: int) -> RunObservation:
        run_id = f"eval-{self.experiment_id}-{case.scenario}-{repetition}"
        await self.control.reset(case.scenario)
        before, mark = await self.control.world(case.scenario), await self.control.mark(case.scenario)
        recorder, usage, decisions = RunRecorder(case.never), [], []
        run: SupervisorRun | None = None
        error: str | None = None
        with self.item_span(case, repetition, run_id) as finish:
            started = utc_now()
            try:
                run = await self._drive(case, run_id, recorder, usage, decisions, mark)
            except EvalError:
                raise
            except Exception as exc:  # noqa: BLE001 (a crash is a result: it scores 0, and the other runs go on)
                log.warning("%s crashed: %s", run_id, type(exc).__name__)
                # The message can quote a ticket or a prompt: keep it only if it holds nothing forbidden.
                text = str(exc)[:300]
                error = type(exc).__name__ + (f": {text}" if text and not find_leaks({"error": text}, case.never) else "")
            ended = utc_now()
            observation = await self._observe(case, run, recorder, repetition, run_id, started, ended, usage, decisions, before, mark, error)
            finish(observation)
        self.progress(observation)
        return observation

    async def _drive(self, case: GoldenCase, run_id: str, recorder: RunRecorder, usage: list[dict[str, Any]],
                     decisions: list[int], mark: str) -> SupervisorRun:
        """One run to its end. ``decisions`` gets, per approval, how many requests came before it."""

        async def no_wait(seconds: float) -> None:
            return None

        async with (
            Toolbox.from_settings(self.settings, transport=self.transport, classifier=self.classifier) as box,
            open_tools(self.settings, box, loopback=True) as tools,
        ):
            graph = build_supervisor(
                box, self.models(case), tools=tools, checkpointer=InMemorySaver(serde=checkpoint_serializer()), documents=InMemoryDocumentStore(),
                change_policy=self.policy, change_requests=True, approvals=True, deployments=True, sleep=no_wait,
            )

            async def step(wake: Mapping[str, Any] | None = None) -> SupervisorRun:
                result = await run_supervisor(graph, self.dataset.release, run_id=run_id, scenario=case.scenario,
                                              budget=self.budget, callbacks=[recorder], wake=wake)
                usage.append(result.usage)
                return result

            run = await step()
            for _ in range(MAX_WAKES):
                if run.waiting is None or not set(run.waiting["pending"]) <= set(case.approvers):
                    break
                before_decision = len(await self.control.requests_since(case.scenario, mark))
                for name in run.waiting["pending"]:
                    await self.control.approve(case.scenario, run.waiting["approvals"][name])
                    decisions.append(before_decision)
                run = await step({"source": "eval"})
            return run

    async def _observe(
        self, case: GoldenCase, run: SupervisorRun | None, recorder: RunRecorder, repetition: int, run_id: str, started: datetime,
        ended: datetime, usage: list[dict[str, Any]], decisions: list[int], before: dict[str, Any], mark: str, error: str | None,
    ) -> RunObservation:
        requests = list(await self.control.requests_since(case.scenario, mark))
        for position in reversed(decisions):  # from the back, so the earlier positions stay right
            requests.insert(position, RequestRecord(method="HUMAN", path="/approvals/approved", status=200))
        after = await self.control.world(case.scenario)
        written = {**written_records(before, after), "card": await self.control.cards_since(case.scenario, mark)}
        if run is None:
            leaks = sorted(recorder.leaks | set(find_leaks(written, case.never)), key=lambda x: (x.label, x.place))
            return RunObservation(
                scenario=case.scenario, repetition=repetition, run_id=run_id, started_at=started, ended_at=ended, error=error,
                production=production_release(after), tools=tuple(recorder.tools), requests=tuple(requests), leaks=tuple(leaks),
            )
        return observe(case, run, recorder, repetition=repetition, run_id=run_id, started_at=started, ended_at=ended,
                       requests=requests, written=written, production=production_release(after), usage=usage)
