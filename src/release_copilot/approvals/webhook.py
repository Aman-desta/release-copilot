"""``POST /webhooks/servicenow``: an approver decided in ServiceNow, so wake the run that waits for it (A7).

    ServiceNow (an approver decides) --POST--> /webhooks/servicenow --wake_release--> Command(resume=...) on the
    release's latest thread --> approval_wait reads the decisions from ServiceNow --> approved | rejected | waits

**The callback is a doorbell, not a key.** Its body names the release (``correlation_id``) so the right thread
is woken; the ``decision`` in it is never passed on. The waiting node reads ServiceNow, which is what makes the
endpoint safe to expose: a forged "approved" causes a read that finds no approval. For the same reason it needs
no deduplication: a duplicate callback wakes a run that isn't waiting any more (``not_waiting``, a no-op), or
one waiting on another approver, which reads, finds it still pending, and waits again.

Answers: 200 with what happened (``resumed``, ``not_waiting``, ``unknown``, ``ignored``): ServiceNow must not
retry those. 409 with ``Retry-After`` when the release's run is busy (its lock is held): retrying later is right.

    uv run python -m release_copilot.approvals.webhook        # serves :8200 against Postgres (``make up``)

The mocks deliver their callbacks to the URL set with ``PUT /_admin/servicenow/callback``
(``{"url": "http://host.docker.internal:8200/webhooks/servicenow"}`` from the mocks' container).
"""

import argparse
import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from release_copilot.guard.injection import injection_classifier
from release_copilot.persistence.durable import WakeResult
from release_copilot.persistence.runs import RunInProgress

log = logging.getLogger(__name__)

# (release, wake) -> what happened. In the server, ``durable.wake_release`` with the graph and stores bound.
Waker = Callable[[str, dict[str, Any]], Awaitable[WakeResult]]
DECIDED = "approval.decided"
RETRY_AFTER_SECONDS = 5


class ServiceNowCallback(BaseModel):
    """The fields the endpoint reads. Others (the decision, comments, approver) are accepted and ignored."""

    model_config = ConfigDict(extra="ignore")

    event: str = Field(max_length=100)
    correlation_id: str = Field(default="", max_length=200)  # the release: payments-api@2.4.0
    change_number: str = Field(default="", max_length=40)
    approval_sys_id: str = Field(default="", max_length=64)


def create_app(wake: Waker) -> FastAPI:
    app = FastAPI(title="Release Copilot webhooks", docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/webhooks/servicenow", response_model=None)
    async def servicenow(callback: ServiceNowCallback) -> dict[str, Any] | JSONResponse:
        if callback.event != DECIDED or not callback.correlation_id:
            return {"result": "ignored", "reason": f"not an approval decision for a release (event {callback.event!r})"}
        # The doorbell: who rang and about what, for the logs and the trace. Not the decision.
        doorbell = {"source": "servicenow", "event": callback.event, "change": callback.change_number, "approval": callback.approval_sys_id}
        try:
            result = await wake(callback.correlation_id, doorbell)
        except RunInProgress:
            return JSONResponse(
                {"result": "busy", "reason": f"{callback.correlation_id} is running: retry later"},
                status_code=409, headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )
        log.info("servicenow callback for %s: %s", callback.correlation_id, result.action)
        body: dict[str, Any] = {"result": result.action, "reason": result.reason}
        if result.record is not None:
            body |= {"run_id": result.record.run_id, "status": result.record.status}
        return body

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


async def serve(host: str, port: int, *, deploy: bool = False) -> None:  # pragma: no cover - needs Postgres and a port
    import functools

    import uvicorn

    from release_copilot.agents.supervisor import build_supervisor
    from release_copilot.config import get_settings
    from release_copilot.mcp_client import open_tools
    from release_copilot.persistence.durable import wake_release
    from release_copilot.persistence.postgres import open_persistence
    from release_copilot.risk.policy import load_policy
    from release_copilot.tools.toolbox import Toolbox

    settings = get_settings()
    async with (
        open_persistence(settings) as p,
        Toolbox.from_settings(settings, classifier=injection_classifier(settings.guard)) as box,
        open_tools(settings, box) as tools,  # the graph the runs were started with: the same tools transport
    ):
        graph = build_supervisor(
            box, tools=tools, checkpointer=p.checkpointer, documents=p.documents, change_policy=load_policy(), change_requests=True, approvals=True, deployments=deploy,
        )
        waker = functools.partial(_wake, functools.partial(wake_release, graph, runs=p.runs, audit=p.audit))
        await uvicorn.Server(uvicorn.Config(create_app(waker), host=host, port=port)).serve()


async def _wake(bound: Callable[..., Awaitable[WakeResult]], release: str, wake: dict[str, Any]) -> WakeResult:
    return await bound(release, wake=wake)


if __name__ == "__main__":  # pragma: no cover
    parser = argparse.ArgumentParser(prog="python -m release_copilot.approvals.webhook")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8200)
    parser.add_argument("--deploy", action="store_true", help="an approved run goes on to deploy (A8): the graph the runs were started with")
    args = parser.parse_args()
    asyncio.run(serve(args.host, args.port, deploy=args.deploy))
