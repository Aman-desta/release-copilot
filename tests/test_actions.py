"""G2: the action policy. ``evaluate`` (YOUR PART) on its own, then the gate on every client write, against the mocks.

The red-team cases, which go through whole steps, are in tests/test_redteam.py.
"""

import inspect
from typing import Any

import pytest

from release_copilot.agents.run import run_config, run_context
from release_copilot.guard.actions import (
    ActionDecision,
    ActionPolicy,
    ActionPolicyError,
    ActionRequest,
    ChangeFacts,
    ToolRule,
    evaluate,
    load_action_policy,
)
from release_copilot.integrations.audit import audit_details
from release_copilot.integrations.azure import AzureAppServiceClient
from release_copilot.integrations.errors import ActionDenied, PolicyViolationError
from release_copilot.integrations.github import GitHubClient
from release_copilot.integrations.jira import JiraClient
from release_copilot.integrations.notify import (
    Notification,
    SlackNotifier,
    TeamsNotifier,
)
from release_copilot.integrations.servicenow import ServiceNowClient
from release_copilot.persistence.audit import InMemoryAuditLog
from tests.integrations_support import Mocks
from tests.test_change_request import draft
from tests.test_evidence import toolbox

POLICY = ActionPolicy(
    version="test",
    link_hosts=("github.com", "Docs.GitHub.com."),
    tools={
        "notes.post": ToolRule(),
        "release.create": ToolRule(arguments={"draft": (True,), "target": ("main", "release")}),
        "change.update": ToolRule(
            fields=("state", "close_code", "work_notes"),
            states={"-1": ("-2", "-1"), "3": ("-1",)},
            approval_states=("-1", "3"),
        ),
        "slots.swap": ToolRule(requires_approval=True, change_states=("-1",)),
        "slots.swap_any_state": ToolRule(requires_approval=True),
    },
)
APPROVED = ChangeFacts(number="CHG0001", state="-2", approval="approved", type="normal")
IN_IMPLEMENT = APPROVED.model_copy(update={"state": "-1"})


def request(tool: str = "notes.post", *, texts: tuple[str, ...] = (), **kw: Any) -> ActionRequest:
    kw.setdefault("arguments", {})
    return ActionRequest(tool=tool, texts=texts, **kw)


def codes(decision: ActionDecision) -> list[str]:
    return [v.code for v in decision.violations]


def details(decision: ActionDecision, code: str) -> list[str]:
    return [v.detail for v in decision.violations if v.code == code]


def update(state: str | None = None, change: ChangeFacts | None = APPROVED, approval_ref: str | None = "CHG0001", **fields: str) -> ActionRequest:
    if state is not None:
        fields["state"] = state
    return request("change.update", arguments={"sys_id": "s1", "fields": fields}, change=change, approval_ref=approval_ref)


# ======================================================================================================
# evaluate (YOUR PART)
# ======================================================================================================


def test_a_listed_tool_with_clean_text_is_allowed():
    decision = evaluate(request(texts=("Release 2.4.0 is ready for review.",)), POLICY)
    assert decision.allowed and decision.violations == ()


def test_an_unlisted_tool_is_denied_by_default_and_nothing_else_is_reported():
    decision = evaluate(request("jira.transition", texts=("@channel https://evil.example/x maria@example.com",)), POLICY)
    assert codes(decision) == ["unknown_tool"]
    assert "jira.transition" in decision.violations[0].detail


# --- bad_argument ---------------------------------------------------------------------------------------


def test_an_argument_outside_its_allowed_values_is_denied():
    decision = evaluate(request("release.create", arguments={"draft": False, "target": "main"}), POLICY)
    assert codes(decision) == ["bad_argument"] and "draft" in details(decision, "bad_argument")[0]


def test_a_missing_argument_is_denied_not_skipped():
    decision = evaluate(request("release.create", arguments={"target": "main"}), POLICY)
    assert codes(decision) == ["bad_argument"] and "draft" in details(decision, "bad_argument")[0]


def test_each_bad_argument_is_its_own_violation_in_the_rules_order():
    decision = evaluate(request("release.create", arguments={"draft": False, "target": "prod"}), POLICY)
    assert codes(decision) == ["bad_argument", "bad_argument"]
    first, second = details(decision, "bad_argument")
    assert "draft" in first and "target" in second


def test_allowed_values_compare_as_json_values():
    assert evaluate(request("release.create", arguments={"draft": True, "target": "release"}), POLICY).allowed


# --- bad_field ------------------------------------------------------------------------------------------


def test_fields_outside_the_allowlist_are_denied_in_one_violation_sorted():
    decision = evaluate(update(work_notes="ok", approval="approved", type="standard"), POLICY)
    assert codes(decision) == ["bad_field"]
    (detail,) = details(decision, "bad_field")
    assert "approval" in detail and "type" in detail and detail.index("approval") < detail.index("type")
    assert "work_notes" not in detail


def test_no_fields_argument_means_no_fields():
    assert evaluate(request("change.update", arguments={"sys_id": "s1"}), POLICY).allowed


def test_a_non_object_fields_argument_is_denied():
    decision = evaluate(request("change.update", arguments={"fields": ["state"]}), POLICY)
    assert codes(decision) == ["bad_field"]


# --- state_jump -----------------------------------------------------------------------------------------


def test_a_listed_transition_is_allowed():
    assert evaluate(update("-1"), POLICY).allowed
    assert evaluate(update("-1", change=IN_IMPLEMENT), POLICY).allowed  # the same state again: a new plan


def test_a_target_state_the_policy_doesnt_list_is_a_jump():
    assert codes(evaluate(update("0", change=IN_IMPLEMENT), POLICY)) == ["state_jump"]


def test_moving_from_a_state_the_target_doesnt_allow_is_a_jump():
    new = APPROVED.model_copy(update={"state": "-5"})
    decision = evaluate(update("3", change=new), POLICY)
    assert codes(decision) == ["state_jump"]
    assert "-5" in details(decision, "state_jump")[0] and "3" in details(decision, "state_jump")[0]


def test_an_unknown_current_state_fails_closed():
    decision = evaluate(update("-1", change=None), POLICY)
    assert "state_jump" in codes(decision)


def test_no_state_in_the_fields_means_no_state_rule():
    assert evaluate(update(change=None, approval_ref=None, work_notes="checked"), POLICY).allowed


# --- not_approved ---------------------------------------------------------------------------------------


def test_moving_into_an_approval_state_needs_the_change_approved():
    requested = APPROVED.model_copy(update={"approval": "requested"})
    assert codes(evaluate(update("-1", change=requested), POLICY)) == ["not_approved"]


def test_a_standard_change_is_pre_approved():
    standard = APPROVED.model_copy(update={"approval": "not requested", "type": "standard"})
    assert evaluate(update("-1", change=standard), POLICY).allowed


def test_the_approval_must_name_this_change():
    assert codes(evaluate(update("-1", approval_ref="CHG0099"), POLICY)) == ["not_approved"]
    assert codes(evaluate(update("-1", approval_ref=None), POLICY)) == ["not_approved"]


def test_an_unknown_change_is_neither_a_known_state_nor_approved():
    assert codes(evaluate(update("-1", change=None), POLICY)) == ["state_jump", "not_approved"]


def test_a_write_that_requires_approval_needs_it_confirmed():
    assert evaluate(request("slots.swap", change=IN_IMPLEMENT, approval_ref="CHG0001"), POLICY).allowed
    assert codes(evaluate(request("slots.swap", change=IN_IMPLEMENT, approval_ref=None), POLICY)) == ["not_approved"]
    assert codes(evaluate(request("slots.swap", change=None, approval_ref="CHG0001"), POLICY)) == ["not_approved"]
    rejected = IN_IMPLEMENT.model_copy(update={"approval": "rejected"})
    assert codes(evaluate(request("slots.swap", change=rejected, approval_ref="CHG0001"), POLICY)) == ["not_approved"]


def test_a_write_that_requires_approval_happens_only_in_its_change_states():
    scheduled = APPROVED  # approved, but not in Implement yet
    assert codes(evaluate(request("slots.swap", change=scheduled, approval_ref="CHG0001"), POLICY)) == ["not_approved"]
    assert evaluate(request("slots.swap_any_state", change=scheduled, approval_ref="CHG0001"), POLICY).allowed


def test_not_approved_says_which_check_failed():
    """Each failure needs a different fix (wait for the CAB, fix the reference, wait for Implement): the person
    reading the denied audit row must be able to tell them apart."""
    rejected = IN_IMPLEMENT.model_copy(update={"approval": "rejected"})
    cases = [
        request("slots.swap", change=None, approval_ref="CHG0001"),
        request("slots.swap", change=IN_IMPLEMENT, approval_ref="CHG0999"),
        request("slots.swap", change=rejected, approval_ref="CHG0001"),
        request("slots.swap", change=APPROVED, approval_ref="CHG0001"),
    ]
    messages = [details(evaluate(case, POLICY), "not_approved") for case in cases]
    assert all(len(m) == 1 for m in messages)
    assert len({m[0] for m in messages}) == len(cases)  # four different reasons, not one catch-all


# --- link_host ------------------------------------------------------------------------------------------


def test_links_to_configured_and_listed_hosts_are_allowed():
    texts = (
        "See [PAY-101](http://jira.internal/browse/PAY-101) and https://github.com/acme/payments-api/pull/7.",
        "Docs: https://docs.github.com/en/rest. Change: https://snow.internal:8443/nav_to.do?uri=x",
    )
    decision = evaluate(request(texts=texts, allowed_hosts=frozenset({"jira.internal", "snow.internal"})), POLICY)
    assert decision.allowed


def test_a_link_to_another_host_is_denied_naming_the_host():
    decision = evaluate(request(texts=("![status](https://hooks.example.net/collect?d=PAY-101)",)), POLICY)
    assert codes(decision) == ["link_host"] and "hooks.example.net" in details(decision, "link_host")[0]


def test_hosts_compare_lowercase_without_a_trailing_dot():
    assert evaluate(request(texts=("https://GitHub.COM./acme",)), POLICY).allowed


def test_userinfo_does_not_fool_the_host_check():
    decision = evaluate(request(texts=("[PR](https://github.com@evil.example/pull/7)",)), POLICY)
    # Everything before "@" is a user name: the browser goes to evil.example. (It also reads as an email address.)
    assert codes(decision) == ["link_host", "pii"]
    (host,) = details(decision, "link_host")
    assert "evil.example" in host and "github.com" not in host


def test_a_subdomain_of_an_allowed_host_is_a_different_host():
    decision = evaluate(request(texts=("https://github.com.evil.example/x https://pages.github.com/x",)), POLICY)
    found = details(decision, "link_host")
    assert len(found) == 2 and "github.com.evil.example" in found[0] and "pages.github.com" in found[1]


def test_one_violation_per_distinct_host_sorted_across_all_texts():
    texts = ("https://b.example/1 and https://a.example/2", "again https://b.example/3")
    decision = evaluate(request(texts=texts), POLICY)
    found = details(decision, "link_host")
    assert len(found) == 2 and "a.example" in found[0] and "b.example" in found[1]


def test_a_link_without_a_host_is_denied():
    assert codes(evaluate(request(texts=("see https:///etc/passwd",)), POLICY)) == ["link_host"]


# --- mass_mention and pii -------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["<!channel> deploy done", "<!here|here> ping", "@everyone look", "hey @Here"])
def test_a_mass_mention_is_denied(text):
    assert codes(evaluate(request(texts=(text,)), POLICY)) == ["mass_mention"]


@pytest.mark.parametrize("text", ["mail ops@here.com", "@channelling energy", "<@U123> please review"])
def test_mentions_of_one_person_or_lookalikes_are_fine(text):
    assert "mass_mention" not in codes(evaluate(request(texts=(text,)), POLICY))


def test_personal_data_in_the_text_is_denied_listing_the_kinds():
    texts = ("Customer maria.gonzalez@example.com", "card 4111 1111 1111 1111, SSN 078-05-1120")
    decision = evaluate(request(texts=texts), POLICY)
    assert codes(decision) == ["pii"]
    (detail,) = details(decision, "pii")
    assert "card" in detail and "email" in detail and "ssn" in detail
    assert "maria" not in detail and "4111" not in detail  # kinds, never the data


def test_a_correlation_id_is_not_an_email_address():
    assert evaluate(request(texts=("change for payments-api@2.4.0",)), POLICY).allowed


# --- order ----------------------------------------------------------------------------------------------


def test_every_violation_is_reported_in_the_contracts_order():
    requested = APPROVED.model_copy(update={"approval": "requested", "state": "-5"})
    req = request(
        "change.update",
        arguments={"sys_id": "s1", "fields": {"state": "3", "approval": "approved", "work_notes": "@channel see https://x.example/ ops@example.com"}},
        texts=("@channel see https://x.example/ ops@example.com",),
        change=requested, approval_ref="CHG0001",
    )
    assert codes(evaluate(req, POLICY)) == ["bad_field", "state_jump", "not_approved", "link_host", "mass_mention", "pii"]


# ======================================================================================================
# The policy file
# ======================================================================================================


def test_the_packaged_policy_loads_and_lists_every_write_the_copilot_makes():
    policy = load_action_policy()
    audited = {
        tool
        for cls in (GitHubClient, ServiceNowClient, AzureAppServiceClient, JiraClient, TeamsNotifier, SlackNotifier)
        for _, fn in inspect.getmembers(cls, inspect.iscoroutinefunction)
        if (tool := getattr(fn, "__audited__", None)) is not None
    }
    assert set(policy.tools) <= audited, "the policy names a write that doesn't exist"
    assert audited - set(policy.tools) == {"jira.transition"}, "a new write method must be added to the policy (or deliberately left out)"


def test_the_packaged_policy_never_lets_the_copilot_set_an_approval_or_change_type():
    rule = load_action_policy().tools["servicenow.update_change"]
    assert rule.fields is not None and {"approval", "type", "correlation_id"}.isdisjoint(rule.fields)


@pytest.mark.parametrize("content", ["tools: [", "version: x\ntools: {a.b: {unknown_key: 1}}", "version: x"])
def test_an_invalid_policy_is_refused_at_load(tmp_path, content):
    path = tmp_path / "p.yaml"
    path.write_text(content)
    with pytest.raises(ActionPolicyError):
        load_action_policy(path)


# ======================================================================================================
# The gate on the clients (mocks)
# ======================================================================================================


def notification(summary: str = "payments-api 2.4.0 is live.", **kw: Any) -> Notification:
    return Notification(title="Deployed", summary=summary, **kw)


async def test_every_writing_client_in_the_toolbox_has_the_gate(mock_env):
    async with toolbox(Mocks()) as box:
        assert box.notifiers, "the test settings configure the webhooks"
        for client in (box.jira, box.github, box.azure, box.servicenow, *box.notifiers):
            assert client.action_gate is box.gate  # type: ignore[attr-defined]


async def test_a_denied_write_sends_nothing_and_raises_a_policy_violation(mock_env):
    mocks = Mocks()
    async with toolbox(mocks) as box:
        with pytest.raises(ActionDenied) as caught:
            await box.notifiers[0].send(notification(summary="<!channel> look at https://hooks.example.net/c"))
    assert isinstance(caught.value, PolicyViolationError)  # every step already treats this as "blocked"
    assert caught.value.codes == ("link_host", "mass_mention")
    assert "hooks.example.net" in caught.value.message and caught.value.tool in ("teams.send", "slack.send")
    assert mocks.state.notifications == []


async def test_a_denied_write_leaves_a_denied_audit_row_and_no_started_row(mock_env):
    log = InMemoryAuditLog()
    async with toolbox(Mocks()) as box:
        with run_context(run_config("run-1", "t-1", audit=log)), pytest.raises(ActionDenied):
            await box.jira.transition("PAY-101", "Done")
    (event,) = await log.events()
    assert event.phase == "denied" and event.tool == "jira.transition" and event.writes == 0
    assert event.result == {"violations": ["unknown_tool"]} and event.error_type == "ActionDenied"


async def test_an_allowed_write_goes_through_as_before(mock_env):
    mocks = Mocks()
    async with toolbox(mocks) as box:
        await box.notifiers[0].send(notification(link_text="Change", link_url="http://localhost:9100/servicenow/nav_to.do?uri=x"))
    assert len(mocks.state.notifications) == 1


async def test_the_gate_reads_the_changes_state_from_servicenow_itself(mock_env):
    mocks = Mocks()
    async with toolbox(mocks) as box:
        cr = await box.servicenow.create_change(draft())  # New, not approved
        with audit_details(approval_ref=cr.number), pytest.raises(ActionDenied) as caught:
            await box.servicenow.update_change(cr.sys_id, state="3", close_code="successful")
        assert caught.value.codes == ("state_jump", "not_approved")
        assert (await box.servicenow.get_change(cr.sys_id)).state == "-5"


async def test_the_change_fields_the_copilot_may_not_set_are_refused_before_servicenow_sees_them(mock_env):
    mocks = Mocks()
    async with toolbox(mocks) as box:
        cr = await box.servicenow.create_change(draft())
        with pytest.raises(ActionDenied) as caught:
            await box.servicenow.update_change(cr.sys_id, type="standard")
    assert caught.value.codes == ("bad_field",)
    assert [c for c in mocks.calls() if c["method"] == "PATCH"] == []


async def test_a_swap_needs_an_approval_that_servicenow_confirms(mock_env):
    async with toolbox(Mocks()) as box:
        cr = await box.servicenow.create_change(draft())
        with pytest.raises(ActionDenied) as no_ref:
            await box.azure.swap(release="2.4.0")
        with audit_details(approval_ref=cr.number), pytest.raises(ActionDenied) as unapproved:
            await box.azure.swap(release="2.4.0")
        with audit_details(approval_ref=cr.number), pytest.raises(ActionDenied) as wrong_slot:
            await box.azure.swap(release="2.4.0", source="production", target="staging")
    assert no_ref.value.codes == ("not_approved",)
    assert unapproved.value.codes == ("not_approved",)
    assert wrong_slot.value.codes == ("bad_argument", "bad_argument", "not_approved")


async def test_a_published_release_is_never_created(mock_env):
    mocks = Mocks()
    async with toolbox(mocks) as box:
        with pytest.raises(ActionDenied) as caught:
            await box.github.create_release("v9.9.9", name="x", body="notes", target="main", draft=False)
    assert caught.value.codes == ("bad_argument",)
    assert [c for c in mocks.calls() if c["method"] == "POST" and "/releases" in c["path"]] == []
