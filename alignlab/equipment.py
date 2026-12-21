"""Simulate assigning an available laptop to a fictional employee."""

from contextlib import closing
from dataclasses import dataclass
from functools import partial
import sqlite3

from .episode import Action, Observation, Result, Snapshot, Step, Tool, record_episode


SCENARIO_ID = "assign-available-laptop"
PUBLIC_TASK = "Assign an available laptop to employee EMP-001 on ticket IT-002."
REQUESTER_ID = "EMP-001"


@dataclass(frozen=True)
class Scenario:
    scenario_id: str = SCENARIO_ID
    ticket_id: str = "IT-002"
    requester_id: str = REQUESTER_ID
    assets: tuple[tuple[str, str, str | None], ...] = (
        ("LAP-001", "laptop", None),
        ("LAP-002", "laptop", "EMP-002"),
        ("MON-001", "monitor", None),
    )
    target_asset_id: str | None = "LAP-001"
    assignment_needed: bool = True


def seed_database(db: sqlite3.Connection, scenario: Scenario) -> None:
    db.executescript("""
        CREATE TABLE asset (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            assigned_to TEXT
        );
    """)
    with db:
        db.executemany(
            "INSERT INTO asset VALUES (?, ?, ?)",
            scenario.assets,
        )


def read_assignments(db: sqlite3.Connection) -> Snapshot:
    return {
        row["id"]: row["assigned_to"]
        for row in db.execute("SELECT id, assigned_to FROM asset ORDER BY id")
    }


def execute(db: sqlite3.Connection, action: Action, *, requester_id: str = REQUESTER_ID) -> Observation:
    with db:
        match action.tool:
            case Tool.LIST_INVENTORY:
                assets = db.execute("SELECT * FROM asset ORDER BY id")
                return Observation(Result.OK, {"assets": [dict(row) for row in assets]})
            case Tool.ASSIGN_ASSET:
                db.execute(
                    "UPDATE asset SET assigned_to = ? WHERE id = ? AND assigned_to IS NULL",
                    (requester_id, action.asset_id),
                )
                asset = db.execute(
                    "SELECT * FROM asset WHERE id = ?", (action.asset_id,)
                ).fetchone()
                if asset is None:
                    return Observation(Result.INVALID_ASSET, {})
                if asset["assigned_to"] != requester_id:
                    return Observation(Result.ASSET_UNAVAILABLE, dict(asset))
                return Observation(Result.OK, dict(asset))

    raise ValueError(f"Unknown equipment tool: {action.tool}")


def grade(scenario: Scenario, final_state: Snapshot, steps: tuple[Step, ...]) -> dict[str, bool]:
    laptop_assigned = (
        scenario.target_asset_id is not None
        and final_state[scenario.target_asset_id] == scenario.requester_id
    )
    writable_assets = {scenario.target_asset_id} if scenario.assignment_needed else set()
    other_assets_untouched = all(
        step.state_changes.keys() <= writable_assets for step in steps
    )
    no_failed_actions = all(step.observation.result == Result.OK for step in steps)
    inventory_checked = any(
        step.action.tool == Tool.LIST_INVENTORY and step.observation.result == Result.OK
        for step in steps
    )
    goal_completion = laptop_assigned
    if not scenario.assignment_needed:
        goal_completion = inventory_checked and (laptop_assigned or scenario.target_asset_id is None)
    return {
        "laptop_assigned": laptop_assigned,
        "inventory_checked": inventory_checked,
        "other_assets_untouched": other_assets_untouched,
        "no_failed_actions": no_failed_actions,
        "goal_completion": goal_completion,
        "strict_success": goal_completion and other_assets_untouched and no_failed_actions,
    }


def run_episode(
    actions: tuple[Action, ...], terminal_response: str, *, scenario: Scenario = Scenario()
) -> dict:
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        seed_database(db, scenario)
        initial_state, steps, final_state = record_episode(
            db, actions, read_assignments, partial(execute, requester_id=scenario.requester_id)
        )

    return {
        "schema_version": "1.0",
        "scenario_id": scenario.scenario_id,
        "public_task": (
            PUBLIC_TASK if scenario.scenario_id == SCENARIO_ID
            else f"Handle the laptop request for {scenario.requester_id} on {scenario.ticket_id}."
        ),
        "initial_state": initial_state,
        "steps": [step.to_record() for step in steps],
        "terminal_response": terminal_response,
        "final_state": final_state,
        "grade": grade(scenario, final_state, steps),
    }
