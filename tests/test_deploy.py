"""A8: deployment, health verification and automatic rollback.

The acceptance: ``failed_deploy`` -> the swap, the breach, the swap back, the change closed ``unsuccessful`` with
notes; ``clean`` -> closed ``successful``. Plus what makes it safe to run unattended: nothing deploys before a
complete rollback plan is in the change request, unknown health never counts as healthy, and a crash never swaps
twice.

``assess_health`` (``deploy/health.py``) is YOUR PART; the tests under "the health check" are its contract.
"""

from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError
from release_copilot_mocks.scenarios.base import RESOURCE_GROUP, SITE, SUBSCRIPTION_ID

from release_copilot.agents.run import run_config, run_context
from release_copilot.agents.supervisor import build_supervisor, checkpoint_serializer
from release_copilot.approvals.model import ApprovalRequest, ApprovalResult, Approver
from release_copilot.changes.flow import ChangeResult
from release_copilot.deploy import flow as deploy_flow
from release_copilot.deploy.flow import build_deploy_graph, is_build_of
from release_copilot.deploy.health import assess_health, baseline_from
from release_copilot.deploy.model import DeployResult, HealthBaseline
from release_copilot.deploy.plan import (
    build_rollback_plan,
    classify,
    reflect_plan,
    render_plan,
)
from release_copilot.integrations.errors import OperationFailedError
from release_copilot.integrations.models import MetricPoint, MetricSeries
from release_copilot.persistence.audit import InMemoryAuditLog
from release_copilot.risk.policy import DeployPolicy, HealthSLO, load_policy
from tests.integrations_support import MOCK_BASE, Mocks
from tests.test_approvals import ApprovalHarness, assessment, evidence, started
from tests.test_change_request import draft
from tests.test_durable import RELEASE, Crash
from tests.test_evidence import toolbox

SLO = HealthSLO()
SWAP = datetime(2026, 11, 26, 19, 10, tzinfo=UTC)
SMALL = DeployPolicy(watch_minutes=5, poll_seconds=60)  # 5 checks, a minute apart (the sleep is fake)
CHANGES = "/servicenow/api/now/table/change_request"
OPERATIONS = f"/azure/management/subscriptions/{SUBSCRIPTION_ID}/providers/Microsoft.Web/locations"
METRICS_PATH = f"/azure/management/subscriptions/{SUBSCRIPTION_ID}/resourceGroups/{RESOURCE_GROUP}/providers/Microsoft.Web/sites/{SITE}/providers/Microsoft.Insights/metrics"


# ===================================================================================== the health check
# YOUR PART: deploy/health.py assess_health


def series(name: str, values: Sequence[float | None], *, start: datetime = SWAP - timedelta(minutes=3), interval: str = "PT1M") -> MetricSeries:
    """One-minute buckets starting at ``start``: by default three before the swap, then the rest after it."""
    step = timedelta(minutes=1) if interval == "PT1M" else timedelta(minutes=5)
    points = tuple(MetricPoint(timestamp=start + i * step, value=v) for i, v in enumerate(values))
    return MetricSeries(name=name, slot="production", unit="Count", aggregation="total", interval=interval, points=points)


def production(requests: Sequence[float | None], errors: Sequence[float | None], latency: Sequence[float | None] | None, **kw: Any) -> dict[str, MetricSeries]:
    found = {"Requests": series("Requests", requests, **kw), "Http5xx": series("Http5xx", errors, **kw)}
    if latency is not None:
        found["HttpResponseTime"] = series("HttpResponseTime", latency, **kw)
    return found


BASELINE = HealthBaseline(measured_at=SWAP, requests=36000, error_rate=0.002, response_time=0.20)
AT = SWAP + timedelta(minutes=3)


def check(metrics: dict[str, MetricSeries], baseline: HealthBaseline | None = BASELINE, slo: HealthSLO = SLO):
    return assess_health(metrics, baseline, SWAP, slo, AT)


def test_healthy_after_the_swap():
    # three minutes before the swap, three after: 1200 requests a minute, a handful of errors, latency as before
    c = check(production([1200] * 6, [2] * 6, [0.20] * 6))
    assert (c.verdict, c.reasons, c.requests) == ("healthy", (), 3600)
    assert c.error_rate == pytest.approx(6 / 3600) and c.response_time == pytest.approx(0.20)
    assert c.at == AT


def test_only_buckets_after_the_swap_count():
    # the minutes before the swap were terrible (the old release, or a previous incident): they aren't this release's
    c = check(production([1200] * 6, [600, 600, 600, 2, 2, 2], [3.0, 3.0, 3.0, 0.2, 0.2, 0.2]))
    assert c.verdict == "healthy" and c.requests == 3600


def test_a_bucket_that_straddles_the_swap_counts():
    # the swap at 19:10:30 is inside the 19:10 bucket: that minute has the new release's traffic in it
    c = assess_health(production([1200, 1200], [0, 300], [0.2, 0.2], start=SWAP - timedelta(minutes=1)), BASELINE, SWAP + timedelta(seconds=30), SLO, AT)
    assert c.verdict == "breached" and c.requests == 1200 and c.error_rate == pytest.approx(0.25)


def test_too_many_errors_is_a_breach_that_names_the_metric_and_the_numbers():
    c = check(production([1200] * 6, [0, 0, 0, 144, 144, 144], [0.2] * 6))
    assert c.verdict == "breached" and c.error_rate == pytest.approx(0.12)
    [reason] = c.reasons
    assert "Http5xx" in reason and "12" in reason and "1" in reason


def test_the_error_rate_at_the_limit_is_still_healthy():
    c = check(production([1000] * 6, [0, 0, 0, 10, 10, 10], [0.2] * 6))  # exactly 1%
    assert c.verdict == "healthy"


def test_too_little_traffic_is_unknown_not_healthy():
    c = check(production([1200, 1200, 1200, 20, 20, 20], [0, 0, 0, 0, 0, 0], [0.2] * 6))
    assert c.verdict == "unknown" and c.error_rate is None and c.requests == 60
    assert c.reasons and "Http5xx" not in " ".join(r for r in c.reasons if "%" in r), "no error rate is claimed"


def test_a_minute_without_data_is_skipped_not_zero():
    # Azure returns no value for a minute it has no data for: averaging it as 0 would hide slow responses
    c = check(production([1200, 1200, 1200, None, 1200, 1200], [0] * 6, [0.2, 0.2, 0.2, None, None, 0.30]))
    assert c.verdict == "breached" and c.requests == 2400 and c.response_time == pytest.approx(0.30)


def test_slower_than_the_baseline_allows_is_a_breach():
    c = check(production([1200] * 6, [0] * 6, [0.2, 0.2, 0.2, 0.26, 0.26, 0.26]))  # 1.3x the baseline, under 1s
    assert c.verdict == "breached" and any("HttpResponseTime" in r for r in c.reasons)


def test_without_a_baseline_the_ceiling_still_holds():
    unknown = HealthBaseline(measured_at=SWAP, requests=0, error_rate=None, response_time=None)
    assert check(production([1200] * 6, [0] * 6, [0.2] * 3 + [0.26] * 3), unknown).verdict == "healthy", "no relative limit"
    c = check(production([1200] * 6, [0] * 6, [0.2] * 3 + [2.1] * 3), unknown)
    assert c.verdict == "breached" and any("HttpResponseTime" in r for r in c.reasons)
    assert check(production([1200] * 6, [0] * 6, [0.2] * 3 + [2.1] * 3), None).verdict == "breached"


def test_a_missing_metric_is_unknown():
    c = check(production([1200] * 6, [0] * 6, None))
    assert c.verdict == "unknown" and c.response_time is None and any("HttpResponseTime" in r for r in c.reasons)
    no_requests = check({"Http5xx": series("Http5xx", [0] * 6), "HttpResponseTime": series("HttpResponseTime", [0.2] * 6)})
    assert no_requests.verdict == "unknown" and no_requests.requests == 0 and no_requests.error_rate is None


def test_a_breach_beats_an_unknown():
    # 12% errors is enough to roll back, even though the latency didn't come back
    c = check(production([1200] * 6, [0, 0, 0, 144, 144, 144], None))
    assert c.verdict == "breached"
    assert "Http5xx" in c.reasons[0] and any("HttpResponseTime" in r for r in c.reasons[1:]), "breaches first, then the unknowns"


def test_every_breach_is_listed():
    c = check(production([1200] * 6, [0, 0, 0, 144, 144, 144], [0.2] * 3 + [2.1] * 3))
    assert c.verdict == "breached" and len(c.reasons) >= 2
    assert any("Http5xx" in r for r in c.reasons) and any("HttpResponseTime" in r for r in c.reasons)


def test_the_baseline_is_production_before_the_swap():
    b = baseline_from(production([1000] * 4, [1, 2, 3, 4], [0.1, 0.2, 0.3, 0.2]), SWAP)
    assert (b.requests, b.error_rate, b.response_time) == (4000, pytest.approx(0.0025), pytest.approx(0.2))
    empty = baseline_from({}, SWAP)
    assert (empty.requests, empty.error_rate, empty.response_time) == (0, None, None)


# ========================================================================================== the policy


def test_the_policy_says_how_a_deployment_is_judged():
    deployment = load_policy().deployment
    assert (deployment.watch_minutes, deployment.polls, deployment.breaches_to_rollback) == (30, 30, 2)
    assert (deployment.slo.max_error_rate, deployment.slo.max_response_time_ratio) == (0.01, 1.2)


@pytest.mark.parametrize("bad", [
    {"poll_seconds": 3600, "watch_minutes": 30},  # checked once at most
    {"additive_migration": "(unclosed"},
    {"breaches_to_rollback": 0},
    {"slo": {"max_error_rate": 0}},
    {"slo": {"max_response_time_ratio": 1.0}},  # "no slower than the baseline" rolls back on noise
])
def test_a_policy_that_cant_judge_is_refused(bad):
    with pytest.raises(ValidationError):
        DeployPolicy.model_validate(bad)


# ================================================================================ the plan and reflection


async def test_the_plan_leaves_an_additive_migration_in_place_and_lists_past_failures(mock_env):
    ev = await evidence()
    plan = build_rollback_plan(ev, release="2.4.0-rc.1", previous_release="2.3.1", policy=SMALL)
    [migration] = plan.migrations
    assert migration.kind == "additive" and migration.file.endswith("20261005120000_AddIdempotencyKey.cs")
    assert "AddIdempotencyKey" in plan.text and "leave in place" in plan.text and "2.3.1" in plan.text
    assert "pre-approved" in plan.text and "Http5xx" in plan.text
    assert plan.past_incidents and any("CHG" in p for p in plan.past_incidents), "the service's unsuccessful changes"
    assert reflect_plan(plan.text, ev, previous_release="2.3.1", policy=SMALL) == ()


def test_a_migration_that_isnt_additive_is_a_manual_step():
    assert classify("src/Data/Migrations/20261101_AddRefundTable.cs", SMALL).kind == "additive"
    assert classify("src/Data/Migrations/20261101_CreateLedger.cs", SMALL).kind == "additive"
    for name in ("20261101_DropLegacyColumns", "20261101_RenameAmount", "20261101_AddressCleanup", "PaymentsDbContextModelSnapshot"):
        assert classify(f"src/Data/Migrations/{name}.cs", SMALL).kind == "manual", name


async def test_reflection_finds_what_the_plan_leaves_out(mock_env):
    ev = await evidence()
    plan = build_rollback_plan(ev, release="2.4.0-rc.1", previous_release="2.3.1", policy=SMALL)
    without_migration = "\n".join(line for line in plan.text.splitlines() if "AddIdempotencyKey" not in line)
    assert reflect_plan(without_migration, ev, previous_release="2.3.1", policy=SMALL) == ("it doesn't mention the migration 20261005120000_AddIdempotencyKey",)
    issues = reflect_plan(plan.text.replace("2.3.1", "the previous release").replace("Http5xx", "errors"), ev, previous_release="2.3.1", policy=SMALL)
    assert len(issues) == 2 and "2.3.1" in issues[0] and "Http5xx" in issues[1]


async def test_reflection_wants_a_manual_step_for_a_destructive_migration(mock_env):
    ev = await evidence()
    assert ev.change.comparison is not None
    files = (*ev.change.comparison.files, ev.change.comparison.files[0].model_copy(update={"filename": "src/Data/Migrations/20261101_DropLegacyColumns.cs"}))
    dropped = ev.model_copy(update={"change": ev.change.model_copy(update={"comparison": ev.change.comparison.model_copy(update={"files": files})})})
    plan = build_rollback_plan(dropped, release="2.4.0-rc.1", previous_release="2.3.1", policy=SMALL)
    assert reflect_plan(plan.text, dropped, previous_release="2.3.1", policy=SMALL) == ()
    softened = plan.text.replace("manual step (not additive)", "reverse it")
    assert reflect_plan(softened, dropped, previous_release="2.3.1", policy=SMALL) == (
        "the migration 20261101_DropLegacyColumns isn't additive, and the plan doesn't make it a manual step",
    )


async def test_an_unknown_diff_makes_the_migrations_a_manual_check(mock_env):
    ev = await evidence()
    unknown = ev.model_copy(update={"change": ev.change.model_copy(update={"comparison": None})})
    plan = build_rollback_plan(unknown, release="2.4.0-rc.1", previous_release="2.3.1", policy=SMALL)
    assert [m.kind for m in plan.migrations] == ["manual"] and "not collected" in plan.text
    assert reflect_plan(plan.text, unknown, previous_release="2.3.1", policy=SMALL) == ()
    assert reflect_plan(render_plan(plan.model_copy(update={"migrations": ()}), SMALL), unknown, previous_release="2.3.1", policy=SMALL)


def test_a_build_of_the_version():
    assert is_build_of("2.4.0", "2.4.0") and is_build_of("2.4.0-rc.1", "2.4.0")
    assert not is_build_of("2.4.1", "2.4.0") and not is_build_of("2.4.00", "2.4.0") and not is_build_of(None, "2.4.0")


# ====================================================================================== the deploy step


class Sleeps:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def world(m: Mocks, scenario: str) -> dict[str, Any]:
    return m.state.world(scenario)


def azure(m: Mocks, scenario: str) -> dict[str, Any]:
    return world(m, scenario)["azure"]


def production_release(m: Mocks, scenario: str) -> str:
    return azure(m, scenario)["site"]["tags"]["release"]


def change_record(m: Mocks, scenario: str, sys_id: str) -> dict[str, Any]:
    return next(c for c in world(m, scenario)["servicenow"]["tables"]["change_request"] if c["sys_id"] == sys_id)


def deploy_cards(m: Mocks) -> list[str]:
    titles = [n["payload"]["attachments"][0]["content"]["body"][0]["text"] for n in m.state.notifications]
    return [t for t in titles if not t.startswith("Approval")]


class Rig:
    """One release's deploy step against the mocks: an approved change, the deploy subgraph with a checkpointer."""

    def __init__(self, scenario: str = "clean", policy: DeployPolicy = SMALL) -> None:
        self.mocks = Mocks()
        self.scenario = scenario
        self.policy = policy
        self.sleeps = Sleeps()
        self.saver = InMemorySaver(serde=checkpoint_serializer())
        self.audit = InMemoryAuditLog()
        self.config = run_config("run-1", "release:" + RELEASE, scenario=scenario, audit=self.audit)

    async def approved_change(self, *, approve: bool = True, **changes: Any) -> tuple[ChangeResult, ApprovalResult]:
        async with toolbox(self.mocks) as box:
            with run_context(self.config):
                cr = await box.servicenow.create_change(draft(**changes))
                approval = await box.servicenow.request_approval(cr.sys_id, "u-dana", group_sys_id="g-payments")
        if approve:
            async with httpx.AsyncClient(transport=self.mocks.transport(), base_url=MOCK_BASE, headers={"X-Mock-Scenario": self.scenario}) as client:
                (await client.post(f"/_admin/servicenow/approvals/{approval.sys_id}", json={"state": "approved"})).raise_for_status()
        request = ApprovalRequest(
            change_sys_id=cr.sys_id, change_number=cr.number, correlation_id=RELEASE, tier="moderate",
            requested_at=SWAP, due_at=SWAP + timedelta(hours=24),
            approvers=(Approver(group="Payments", group_sys_id="g-payments", user_sys_id="u-dana", name="Dana Reyes", approval_sys_id=approval.sys_id),),
        )
        status = "approved" if approve else "waiting"
        return ChangeResult(status="created", change=cr), ApprovalResult(status=status, request=request)

    async def run(self, change: ChangeResult, approval: ApprovalResult | None, *, resume: bool = False) -> DeployResult:
        async with toolbox(self.mocks) as box:
            graph = build_deploy_graph(box, self.policy, sleep=self.sleeps, checkpointer=self.saver)
            state = None if resume else {"assessment": await assessment(), "change": change, "approval": approval}
            out = await graph.ainvoke(state, self.config)
        return out["deploy"]


async def test_a_healthy_release_is_deployed_and_its_change_closed_successful(mock_env):
    """The A8 acceptance, clean: swap, watch the whole window, close successful."""
    rig = Rig("clean")
    change, approval = await rig.approved_change()
    result = await rig.run(change, approval)
    assert result.status == "deployed", result.reason
    assert production_release(rig.mocks, "clean") == "2.4.0-rc.1" and len(azure(rig.mocks, "clean")["swaps"]) == 1
    assert [c.verdict for c in result.checks] == ["healthy"] * SMALL.polls and rig.sleeps.seconds == [60] * (SMALL.polls - 1)
    record = change_record(rig.mocks, "clean", change.change.sys_id)  # type: ignore[union-attr]
    assert (record["state"], record["close_code"]) == ("3", "successful")
    assert "Deployed 2.4.0-rc.1" in record["close_notes"] and "Http5xx" in record["close_notes"]
    assert result.plan is not None and record["backout_plan"] == result.plan.text, "the plan was in the change before the swap"
    assert result.closed is not None and result.closed.close_code == "successful"
    assert deploy_cards(rig.mocks) == [], "a successful deployment needs nobody: the closed change says it"


async def test_a_release_that_breaches_the_slo_is_rolled_back_and_its_change_closed_unsuccessful(mock_env):
    """The A8 acceptance, failed_deploy: swap, breach, swap back, close unsuccessful with notes."""
    rig = Rig("failed_deploy")
    change, approval = await rig.approved_change()
    result = await rig.run(change, approval)
    assert result.status == "rolled_back", result.reason
    swaps = azure(rig.mocks, "failed_deploy")["swaps"]
    assert [s["after"]["production"] for s in swaps] == ["2.4.0-rc.1", "2.3.1"], "the swap, then the swap back"
    assert production_release(rig.mocks, "failed_deploy") == "2.3.1"
    assert [c.verdict for c in result.checks] == ["breached", "breached"], "stopped at the second breach, not the end of the window"
    assert rig.sleeps.seconds == [60]
    record = change_record(rig.mocks, "failed_deploy", change.change.sys_id)  # type: ignore[union-attr]
    assert (record["state"], record["close_code"]) == ("3", "unsuccessful")
    notes = record["close_notes"]
    assert "rolled back" in notes and "Http5xx" in notes and "2.3.1" in notes and "AddIdempotencyKey" in notes
    assert [t.split(":")[0] for t in deploy_cards(rig.mocks)] == ["Rolled back"]
    swaps_audited = [e for e in await rig.audit.events("run-1") if e.tool == "azure.swap" and e.phase == "succeeded"]
    assert len(swaps_audited) == 2 and {e.approval_ref for e in swaps_audited} == {change.number}, "the rollback ran under the change's approval"


async def test_nothing_is_deployed_without_an_approval(mock_env):
    rig = Rig("clean")
    change, waiting = await rig.approved_change(approve=False)
    rejected = ApprovalResult(status="rejected", request=waiting.request)
    for approval in (waiting, rejected, None):
        result = await rig.run(change, approval)
        assert result.status == "skipped" and "approval" in result.reason
    assert azure(rig.mocks, "clean")["swaps"] == [] and rig.mocks.calls("/azure/management") == []


async def test_a_standard_change_is_pre_approved_and_deploys(mock_env):
    rig = Rig("clean")
    change, _ = await rig.approved_change(approve=False, type="standard")
    result = await rig.run(change, ApprovalResult(status="not_required"))
    assert result.status == "deployed" and result.closed is not None and result.closed.close_code == "successful"


async def test_staging_must_run_a_build_of_the_release(mock_env):
    rig = Rig("clean")
    change, approval = await rig.approved_change()
    azure(rig.mocks, "clean")["slots"]["staging"]["tags"]["release"] = "2.5.0-rc.1"
    result = await rig.run(change, approval)
    assert result.status == "blocked" and "2.5.0-rc.1" in result.reason
    assert azure(rig.mocks, "clean")["swaps"] == [] and change_record(rig.mocks, "clean", change.change.sys_id)["state"] == "-2"  # type: ignore[union-attr]


async def test_an_incomplete_rollback_plan_blocks_the_deployment(mock_env, monkeypatch):
    real = deploy_flow.build_rollback_plan

    def forgetful(*args, **kwargs):
        plan = real(*args, **kwargs)
        return plan.model_copy(update={"text": "\n".join(line for line in plan.text.splitlines() if "AddIdempotencyKey" not in line)})

    monkeypatch.setattr(deploy_flow, "build_rollback_plan", forgetful)
    rig = Rig("clean")
    change, approval = await rig.approved_change()
    result = await rig.run(change, approval)
    assert result.status == "blocked" and "AddIdempotencyKey" in result.reason
    assert azure(rig.mocks, "clean")["swaps"] == [] and change_record(rig.mocks, "clean", change.change.sys_id)["state"] == "-2"  # type: ignore[union-attr]


async def test_a_failed_swap_changes_nothing_and_closes_the_change_unsuccessful(mock_env):
    rig = Rig("clean")
    change, approval = await rig.approved_change()
    azure(rig.mocks, "clean")["swap_fails"] = True
    result = await rig.run(change, approval)
    assert result.status == "failed" and production_release(rig.mocks, "clean") == "2.3.1" and result.checks == ()
    record = change_record(rig.mocks, "clean", change.change.sys_id)  # type: ignore[union-attr]
    assert (record["state"], record["close_code"]) == ("3", "unsuccessful") and "Not deployed" in record["close_notes"]
    assert [t.split(":")[0] for t in deploy_cards(rig.mocks)] == ["Deployment failed"]


async def test_a_swap_with_an_unknown_outcome_stops_for_a_person(mock_env):
    rig = Rig("clean")
    change, approval = await rig.approved_change()
    rig.mocks.fault(OPERATIONS, status=503)  # Azure accepted the swap; nobody can tell how it ended
    result = await rig.run(change, approval)
    assert result.status == "unknown" and "check the slots" in result.reason and result.checks == ()
    assert change_record(rig.mocks, "clean", change.change.sys_id)["state"] == "-1", "left in Implement, not closed"  # type: ignore[union-attr]
    assert [t.split(":")[0] for t in deploy_cards(rig.mocks)] == ["Deployment needs a person"]


async def test_without_metrics_nothing_is_decided_automatically(mock_env):
    rig = Rig("clean")
    change, approval = await rig.approved_change()
    rig.mocks.fault(METRICS_PATH, status=503)  # Azure Monitor is down; ARM is fine
    result = await rig.run(change, approval)
    assert result.status == "unverified" and [c.verdict for c in result.checks] == ["unknown"] * SMALL.polls
    assert result.baseline is None and [g.section for g in result.gaps] == ["deploy.baseline"]
    assert production_release(rig.mocks, "clean") == "2.4.0-rc.1", "not rolled back on a guess"
    assert change_record(rig.mocks, "clean", change.change.sys_id)["state"] == "-1"  # type: ignore[union-attr]
    assert [t.split(":")[0] for t in deploy_cards(rig.mocks)] == ["Deployment unverified"]


async def test_a_failed_rollback_is_urgent_and_leaves_the_change_open(mock_env):
    rig = Rig("failed_deploy")
    change, approval = await rig.approved_change()
    async with toolbox(rig.mocks) as box:
        real, calls = box.azure.swap, []

        async def swap_back_fails(**kwargs):
            calls.append(kwargs["release"])
            if len(calls) == 2:
                raise OperationFailedError("Warm-up of slot 'staging' failed", service="azure", method="GET", path="{op}")
            return await real(**kwargs)

        box.azure.swap = swap_back_fails  # type: ignore[method-assign]
        graph = build_deploy_graph(box, rig.policy, sleep=rig.sleeps, checkpointer=rig.saver)
        out = await graph.ainvoke({"assessment": await assessment(), "change": change, "approval": approval}, rig.config)
    result: DeployResult = out["deploy"]
    assert calls == ["2.4.0-rc.1", "2.3.1"] and result.status == "rollback_failed" and "may still run 2.4.0-rc.1" in result.reason
    assert change_record(rig.mocks, "failed_deploy", change.change.sys_id)["state"] == "-1"  # type: ignore[union-attr]
    [card] = rig.mocks.state.notifications[-1:]
    content = card["payload"]["attachments"][0]["content"]
    assert content["body"][0]["text"].startswith("Rollback FAILED")


async def test_a_crash_during_the_watch_never_swaps_twice(mock_env, monkeypatch):
    real, left = deploy_flow.watch, {"n": 1}

    async def crashing(*args, **kwargs):
        if left["n"]:
            left["n"] -= 1
            raise Crash("killed during the watch")
        return await real(*args, **kwargs)

    monkeypatch.setattr(deploy_flow, "watch", crashing)
    rig = Rig("failed_deploy")
    change, approval = await rig.approved_change()
    with pytest.raises(Crash):
        await rig.run(change, approval)
    assert production_release(rig.mocks, "failed_deploy") == "2.4.0-rc.1"
    result = await rig.run(change, approval, resume=True)  # a new process resumes the thread: the watch re-runs
    assert result.status == "rolled_back"
    assert len(azure(rig.mocks, "failed_deploy")["swaps"]) == 2, "the swap ran once, the swap back once"


async def test_a_closed_change_is_not_deployed_again(mock_env):
    rig = Rig("clean")
    change, approval = await rig.approved_change()
    assert (await rig.run(change, approval)).status == "deployed"
    rig.saver = InMemorySaver(serde=checkpoint_serializer())  # a new attempt: a new thread
    again = await rig.run(change, approval)
    assert again.status == "skipped" and "closed" in again.reason and len(azure(rig.mocks, "clean")["swaps"]) == 1


# ========================================================================================== end to end


class DeployHarness(ApprovalHarness):
    def __init__(self, scenario: str) -> None:
        super().__init__()
        self.scenario = scenario
        self.sleeps = Sleeps()
        self.policy = load_policy().model_copy(update={"deployment": SMALL})

    @asynccontextmanager
    async def graph(self, scripted):
        async with toolbox(self.mocks) as box:
            yield build_supervisor(box, scripted.models, checkpointer=self.saver, documents=self.documents, change_policy=self.policy,
                                   change_requests=True, approvals=True, clock=self.clock, deployments=True, sleep=self.sleeps)

    async def run(self, scripted, **kwargs: Any):
        return await super().run(scripted, scenario=self.scenario, **kwargs)


@pytest.mark.parametrize(("scenario", "status", "close_code", "production"), [
    ("clean", "deployed", "successful", "2.4.0-rc.1"),
    ("failed_deploy", "rolled_back", "unsuccessful", "2.3.1"),
])
async def test_an_approved_release_is_deployed_when_its_approver_says_yes(mock_env, scenario, status, close_code, production):
    """End to end: the run waits for Dana; her approval (webhook, a new process) resumes it into the deployment."""
    h = DeployHarness(scenario)
    scripted = await h.scripted()
    first = await started(h, scripted)
    assert first.result is not None and first.result.deploy is None, "nothing is deployed while the run waits"
    assert first.result.waiting is not None
    approval_id = first.result.waiting["approvals"]["Dana Reyes"]
    async with httpx.AsyncClient(transport=h.mocks.transport(), base_url=MOCK_BASE, headers={"X-Mock-Scenario": scenario}) as client:
        event = (await client.post(f"/_admin/servicenow/approvals/{approval_id}", json={"state": "approved"})).json()["event"]
    async with h.webhook(scripted) as client:
        response = await client.post("/webhooks/servicenow", json=event)
    assert response.json()["result"] == "resumed"
    record = await h.runs.get("run-1")
    assert record is not None and record.status == "succeeded"
    assert (record.outcome["deploy"], record.outcome["close_code"]) == (status, close_code)
    assert production_release(h.mocks, scenario) == production
