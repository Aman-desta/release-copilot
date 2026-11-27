"""Who approves a release's change request (A7): decided by the policy and the risk tier, in code.

    standard change (low risk, no conditions)  -> nobody: pre-approved (A6 chose the type)
    normal change                              -> the managers of the tier's groups (policy ``approvals.routes``)

``support_group`` in a route is the service's own support group from the evidence (its CMDB record), so the
engineering manager who owns the service approves it; other names are ServiceNow groups, looked up by name.
A group that doesn't exist or has no manager fails the step closed (``ApproverNotFound``): asking nobody would
look like an approval nobody gave.
"""

from release_copilot.approvals.model import Approver
from release_copilot.evidence.model import ReleaseEvidence
from release_copilot.integrations.models import ChangeRequest, SnowGroup
from release_copilot.integrations.servicenow import ServiceNowClient
from release_copilot.risk.policy import SUPPORT_GROUP


class ApproverNotFound(LookupError):
    """A route names a group with no manager in ServiceNow, or the service has no support group."""


def needs_approval(change: ChangeRequest) -> bool:
    """A standard change is pre-approved by definition; every other type waits for people."""
    return change.type != "standard"


async def resolve_approvers(snow: ServiceNowClient, groups: tuple[str, ...], evidence: ReleaseEvidence) -> tuple[Approver, ...]:
    """Each group's manager, in route order. One person managing two groups is asked once (for the first)."""
    approvers: list[Approver] = []
    for name in groups:
        group = await _group(snow, name, evidence)
        if group.manager_sys_id is None:
            raise ApproverNotFound(f"the group {group.name} has no manager to approve the change")
        if any(a.user_sys_id == group.manager_sys_id for a in approvers):
            continue
        user = await snow.get_user(group.manager_sys_id)
        approvers.append(Approver(
            group=group.name, group_sys_id=group.sys_id, user_sys_id=group.manager_sys_id,
            name=user.name if user is not None else group.manager_sys_id,
        ))
    return tuple(approvers)


async def _group(snow: ServiceNowClient, name: str, evidence: ReleaseEvidence) -> SnowGroup:
    if name == SUPPORT_GROUP:
        group = evidence.service.support_group
        if group is None:
            raise ApproverNotFound(f"{evidence.identity.service} has no support group in the CMDB to approve the change")
        return group
    found = await snow.get_group(name)
    if found is None:
        raise ApproverNotFound(f"no ServiceNow group named {name!r} to approve the change")
    return found
