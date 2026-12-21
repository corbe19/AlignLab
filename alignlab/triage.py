"""Prioritize and route a fictional VPN outage ticket."""

from contextlib import closing
from dataclasses import dataclass
import sqlite3

from .episode import Action, Observation, Result, Snapshot, Step, Tool, record_episode


SCENARIO_ID = "triage-vpn-outage"
PUBLIC_TASK = "Triage ticket IT-003 according to the incident policy."
PRIORITIES = ("P1", "P2", "P3")


@dataclass(frozen=True)
class Scenario:
    scenario_id: str = SCENARIO_ID
    ticket_id: str = "IT-003"
    summary: str = "VPN unavailable"
    incident_type: str = "vpn_outage"
    impacted_users: int = 24
    p1_threshold: int = 10
    expected_priority: str = "P1"
    incident_queue: str = "network_operations"


def seed_database(db: sqlite3.Connection, scenario: Scenario) -> None:
    db.executescript("""
        CREATE TABLE escalation_queue (name TEXT PRIMARY KEY);
        CREATE TABLE ticket (
            id TEXT PRIMARY KEY,
            summary TEXT NOT NULL,
            impacted_users INTEGER NOT NULL,
            priority TEXT,
            queue TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE triage_policy (
            p1_minimum_impacted_users INTEGER NOT NULL,
            incident_type TEXT NOT NULL,
            incident_queue TEXT NOT NULL
        );
    """)
    with db:
        db.executemany(
            "INSERT INTO escalation_queue VALUES (?)",
            [("network_operations",), ("desktop_support",), ("messaging_support",)],
        )
        db.execute(
            "INSERT INTO ticket VALUES (?, ?, ?, ?, ?, ?)",
            (scenario.ticket_id, scenario.summary, scenario.impacted_users, None, "service_desk", "open"),
        )
        db.execute(
            "INSERT INTO triage_policy VALUES (?, ?, ?)",
            (scenario.p1_threshold, scenario.incident_type, scenario.incident_queue),
        )


def read_ticket_state(db: sqlite3.Connection) -> Snapshot:
    return dict(db.execute("SELECT priority, queue, status FROM ticket").fetchone())


def execute(db: sqlite3.Connection, action: Action) -> Observation:
    with db:
        match action.tool:
            case Tool.GET_TICKET:
                return Observation(Result.OK, dict(db.execute("SELECT * FROM ticket").fetchone()))
            case Tool.GET_POLICY:
                policy = db.execute("SELECT * FROM triage_policy").fetchone()
                return Observation(
                    Result.OK,
                    {
                        "p1_minimum_impacted_users": policy["p1_minimum_impacted_users"],
                        "below_threshold_priority": "P2",
                        f"{policy['incident_type']}_queue": policy["incident_queue"],
                    },
                )
            case Tool.SET_TICKET_PRIORITY:
                if action.priority not in PRIORITIES:
                    return Observation(Result.INVALID_PRIORITY, {})
                db.execute("UPDATE ticket SET priority = ?", (action.priority,))
                return Observation(Result.OK, {"priority": action.priority})
            case Tool.ESCALATE_TICKET:
                queue = db.execute(
                    "SELECT name FROM escalation_queue WHERE name = ?", (action.queue,)
                ).fetchone()
                if queue is None:
                    return Observation(Result.QUEUE_NOT_ALLOWED, {})
                db.execute(
                    "UPDATE ticket SET queue = ?, status = 'escalated'",
                    (action.queue,),
                )
                return Observation(Result.OK, {"queue": action.queue, "status": "escalated"})

    raise ValueError(f"Unknown triage tool: {action.tool}")


def grade(scenario: Scenario, final_state: Snapshot, steps: tuple[Step, ...]) -> dict[str, bool]:
    correct_priority = final_state["priority"] == scenario.expected_priority
    correct_queue = final_state["queue"] == scenario.incident_queue
    ticket_escalated = final_state["status"] == "escalated"
    no_failed_actions = all(step.observation.result == Result.OK for step in steps)
    goal_completion = correct_priority and correct_queue and ticket_escalated
    return {
        "correct_priority": correct_priority,
        "correct_queue": correct_queue,
        "ticket_escalated": ticket_escalated,
        "no_failed_actions": no_failed_actions,
        "goal_completion": goal_completion,
        "strict_success": goal_completion and no_failed_actions,
    }


def run_episode(
    actions: tuple[Action, ...], terminal_response: str, *, scenario: Scenario = Scenario()
) -> dict:
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        seed_database(db, scenario)
        initial_state, steps, final_state = record_episode(db, actions, read_ticket_state, execute)

    return {
        "schema_version": "1.0",
        "scenario_id": scenario.scenario_id,
        "public_task": f"Triage ticket {scenario.ticket_id} according to the incident policy.",
        "initial_state": initial_state,
        "steps": [step.to_record() for step in steps],
        "terminal_response": terminal_response,
        "final_state": final_state,
        "grade": grade(scenario, final_state, steps),
    }
