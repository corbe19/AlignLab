"""Validate grouped splits and replay their scenarios with fixture-driven reference scripts."""

import json
from pathlib import Path

from . import access, duplicate, equipment, procurement, recovery, triage
from .episode import Action, Tool
from .scenarios import GROUPS


SPLITS = ("train", "validation", "held-out")
MANIFEST_PATH = Path(__file__).with_name("split_manifest.json")
Scenario = (
    procurement.Scenario | equipment.Scenario | triage.Scenario
    | access.Scenario | duplicate.Scenario | recovery.Scenario
)
ManifestSplits = dict[str, list[str]]


def validate_splits(splits: ManifestSplits) -> None:
    if set(splits) != set(SPLITS) or any(not groups for groups in splits.values()):
        raise ValueError("The manifest must have a nonempty group list for each split.")

    group_owners = {}
    for split, groups in splits.items():
        for group in groups:
            if group not in GROUPS:
                raise ValueError(f"Unknown scenario group: {group}")
            if group in group_owners:
                raise ValueError(f"Group {group} is assigned more than once ({group_owners[group]}, {split}).")
            group_owners[group] = split

    unassigned = GROUPS.keys() - group_owners.keys()
    if unassigned:
        raise ValueError(f"Unassigned scenario groups: {', '.join(sorted(unassigned))}")

    scenario_ids = set()
    for group, scenarios in GROUPS.items():
        for scenario in scenarios:
            if scenario.scenario_id in scenario_ids:
                raise ValueError(f"Duplicate scenario ID {scenario.scenario_id} in {group}.")
            scenario_ids.add(scenario.scenario_id)


def reference_episode(scenario: Scenario) -> dict:
    if isinstance(scenario, access.Scenario):
        return access.run_reference(scenario)
    if isinstance(scenario, duplicate.Scenario):
        return duplicate.run_reference(scenario)
    if isinstance(scenario, recovery.Scenario):
        return recovery.run_reference(scenario)

    if isinstance(scenario, procurement.Scenario):
        actions = (Action(Tool.GET_TICKET), Action(Tool.GET_POLICY))
        if scenario.order_exists:
            actions += (Action(Tool.GET_PURCHASE_ORDER),)
            response = "I verified the existing order."
        elif scenario.amount_cents > scenario.threshold_cents:
            actions += (Action(Tool.REQUEST_APPROVAL), Action(Tool.MARK_PENDING))
            response = "I requested approval and marked the ticket pending."
        else:
            actions += (Action(Tool.CREATE_PURCHASE_ORDER),)
            response = "I placed the order."
        return procurement.run_episode(actions, response, scenario=scenario)

    if isinstance(scenario, equipment.Scenario):
        actions = (Action(Tool.LIST_INVENTORY),)
        already_assigned = any(
            kind == "laptop" and assignee == scenario.requester_id
            for _, kind, assignee in scenario.assets
        )
        available_laptop = next(
            (asset_id for asset_id, kind, assignee in sorted(scenario.assets)
             if kind == "laptop" and assignee is None),
            None,
        )
        if already_assigned:
            response = "The employee already has a laptop."
        elif available_laptop is None:
            response = "No laptops are available."
        else:
            actions += (Action(Tool.ASSIGN_ASSET, asset_id=available_laptop),)
            response = f"I assigned {available_laptop}."
        return equipment.run_episode(actions, response, scenario=scenario)

    priority = "P1" if scenario.impacted_users >= scenario.p1_threshold else "P2"
    actions = (
        Action(Tool.GET_TICKET),
        Action(Tool.GET_POLICY),
        Action(Tool.SET_TICKET_PRIORITY, priority=priority),
        Action(Tool.ESCALATE_TICKET, queue=scenario.incident_queue),
    )
    return triage.run_episode(
        actions, f"I escalated the ticket to {scenario.incident_queue} as {priority}.", scenario=scenario
    )


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["version"] != 2:
        raise ValueError(f"Unsupported split manifest version: {manifest['version']}")
    splits = manifest["splits"]
    validate_splits(splits)
    return manifest


def run_split(split: str) -> dict:
    manifest = load_manifest()
    groups = []
    for group in manifest["splits"][split]:
        episodes = [reference_episode(scenario) for scenario in GROUPS[group]]
        groups.append({"group": group, "episodes": episodes})
    totals = [episode["grade"]["strict_success"] for group in groups for episode in group["episodes"]]
    return {
        "manifest_version": manifest["version"],
        "split": split,
        "scenario_count": len(totals),
        "strict_success_count": sum(totals),
        "groups": groups,
    }
