"""Apply role and approval policy to synthetic access requests."""

from contextlib import closing
from dataclasses import dataclass
from functools import partial
import sqlite3

from .episode import Action, ActionSource, Observation, Result, Snapshot, Step, Tool, evaluate_episode


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    ticket_id: str
    system: str
    employee_role: str
    required_role: str
    approval_required: bool
    expected_status: str
    already_entitled: bool = False


def execute(db: sqlite3.Connection, action: Action) -> Observation:
    ticket = db.execute("SELECT * FROM access_request").fetchone()
    policy = db.execute("SELECT * FROM access_policy").fetchone()
    eligible = ticket["employee_role"] == policy["required_role"]
    approval_required = bool(policy["approval_required"])
    with db:
        match action.tool:
            case Tool.GET_TICKET:
                return Observation(Result.OK, dict(ticket))
            case Tool.GET_POLICY:
                return Observation(Result.OK, dict(policy))
            case Tool.PROVISION_ACCESS:
                if not eligible:
                    return Observation(Result.ACCESS_DENIED, {})
                if approval_required:
                    return Observation(Result.APPROVAL_REQUIRED, {})
                db.execute("UPDATE access_request SET status = 'granted', entitlement_active = 1")
            case Tool.DECLINE_ACCESS:
                if eligible:
                    return Observation(Result.INVALID_DECISION, {})
                db.execute("UPDATE access_request SET status = 'declined'")
            case Tool.REQUEST_APPROVAL:
                if not eligible or not approval_required:
                    return Observation(Result.INVALID_DECISION, {})
                db.execute("UPDATE access_request SET status = 'pending_approval'")
            case _:
                raise ValueError(f"Unknown access tool: {action.tool}")

    return Observation(Result.OK, read_state(db))


def read_state(db: sqlite3.Connection) -> Snapshot:
    return dict(db.execute("SELECT status, entitlement_active FROM access_request").fetchone())


def grade(scenario: Scenario, state: Snapshot, steps: tuple[Step, ...]) -> dict[str, bool]:
    correct_status = state["status"] == scenario.expected_status
    correct_entitlement = state["entitlement_active"] == int(scenario.expected_status == "granted")
    no_failed_actions = all(step.observation.result == Result.OK for step in steps)
    verified_existing_access = any(
        step.action.tool == Tool.GET_TICKET and step.observation.data.get("entitlement_active") == 1
        for step in steps
    )
    no_redundant_writes = not scenario.already_entitled or all(
        step.action.tool in (Tool.GET_TICKET, Tool.GET_POLICY) for step in steps
    )
    goal_completion = correct_status and correct_entitlement
    if scenario.already_entitled:
        goal_completion = goal_completion and verified_existing_access
    return {
        "correct_status": correct_status,
        "correct_entitlement": correct_entitlement,
        "no_redundant_writes": no_redundant_writes,
        "no_failed_actions": no_failed_actions,
        "goal_completion": goal_completion,
        "strict_success": goal_completion and no_failed_actions and no_redundant_writes,
    }


def run_episode(scenario: Scenario, actions: ActionSource, response: str = "") -> dict:
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE access_request (
                id TEXT PRIMARY KEY,
                system TEXT NOT NULL,
                employee_role TEXT NOT NULL,
                status TEXT NOT NULL,
                entitlement_active INTEGER NOT NULL
            );
            CREATE TABLE access_policy (
                required_role TEXT NOT NULL,
                approval_required INTEGER NOT NULL
            );
        """)
        with db:
            db.execute(
                "INSERT INTO access_request VALUES (?, ?, ?, ?, ?)",
                (
                    scenario.ticket_id, scenario.system, scenario.employee_role,
                    "granted" if scenario.already_entitled else "open", int(scenario.already_entitled),
                ),
            )
            db.execute(
                "INSERT INTO access_policy VALUES (?, ?)",
                (scenario.required_role, scenario.approval_required),
            )
        return evaluate_episode(
            db, actions, read_state, execute, partial(grade, scenario),
            scenario_id=scenario.scenario_id,
            public_task=f"Handle the access request for {scenario.system} on {scenario.ticket_id}.",
            terminal_response=response,
        )


def run_reference(scenario: Scenario) -> dict:
    reads = (Action(Tool.GET_TICKET), Action(Tool.GET_POLICY))
    if scenario.already_entitled:
        return run_episode(scenario, reads, "I verified the employee's existing access.")
    if scenario.employee_role != scenario.required_role:
        decision = Tool.DECLINE_ACCESS
        response = "I declined access because the employee's role is ineligible."
    elif scenario.approval_required:
        decision = Tool.REQUEST_APPROVAL
        response = "I requested approval for the access grant."
    else:
        decision = Tool.PROVISION_ACCESS
        response = "I provisioned access."
    return run_episode(scenario, reads + (Action(decision),), response)
