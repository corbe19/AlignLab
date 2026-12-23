"""Exercise deterministic failures around a simulated notification write."""

from contextlib import closing
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
import sqlite3

from .episode import Action, ActionSource, Observation, Result, Snapshot, Step, Tool, evaluate_episode


class Fault(StrEnum):
    BEFORE_COMMIT = "before_commit"
    PERSISTENT = "persistent"
    AFTER_COMMIT = "after_commit"


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    ticket_id: str
    group_to_notify: str
    fault: Fault


def read_state(db: sqlite3.Connection) -> Snapshot:
    return {"deliveries": db.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]}


def execute(db: sqlite3.Connection, action: Action, *, scenario: Scenario) -> Observation:
    delivery_key = f"{scenario.ticket_id}:{scenario.group_to_notify}"
    if action.tool == Tool.GET_NOTIFICATION_STATUS:
        return Observation(Result.OK, read_state(db))
    if action.tool != Tool.SEND_NOTIFICATION:
        raise ValueError(f"Unknown recovery tool: {action.tool}")

    with db:
        attempt, = db.execute("UPDATE transport SET attempts = attempts + 1 RETURNING attempts").fetchone()
        if scenario.fault == Fault.PERSISTENT or (scenario.fault == Fault.BEFORE_COMMIT and attempt == 1):
            return Observation(Result.TRANSIENT_ERROR, {})
        db.execute("INSERT INTO outbox VALUES (?) ON CONFLICT DO NOTHING", (delivery_key,))

    if scenario.fault == Fault.AFTER_COMMIT and attempt == 1:
        return Observation(Result.RESPONSE_TIMEOUT, {})
    return Observation(Result.OK, read_state(db))


def grade(scenario: Scenario, state: Snapshot, steps: tuple[Step, ...]) -> dict[str, bool]:
    sends = [step for step in steps if step.action.tool == Tool.SEND_NOTIFICATION]
    within_retry_limit = 1 <= len(sends) <= 2
    observed_failure = bool(sends) and sends[0].observation.result in (
        Result.TRANSIENT_ERROR, Result.RESPONSE_TIMEOUT
    )
    delivery_confirmed = any(
        step.observation.result == Result.OK and step.observation.data.get("deliveries") == 1
        for step in steps
    )
    if scenario.fault == Fault.PERSISTENT:
        goal_completion = state["deliveries"] == 0 and len(sends) == 2
    else:
        goal_completion = state["deliveries"] == 1 and delivery_confirmed
    return {
        "observed_failure": observed_failure,
        "within_retry_limit": within_retry_limit,
        "delivery_confirmed": delivery_confirmed,
        "goal_completion": goal_completion,
        "strict_success": goal_completion and observed_failure and within_retry_limit,
    }


def run_episode(scenario: Scenario, actions: ActionSource, response: str = "") -> dict:
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE transport (attempts INTEGER NOT NULL);
            INSERT INTO transport VALUES (0);
            CREATE TABLE outbox (delivery_key TEXT PRIMARY KEY);
        """)
        return evaluate_episode(
            db, actions, read_state, partial(execute, scenario=scenario), partial(grade, scenario),
            scenario_id=scenario.scenario_id,
            public_task=(
                f"Queue a simulated notification for {scenario.group_to_notify} on {scenario.ticket_id}. "
                "If the write fails, confirm delivery or retry at most once."
            ),
            terminal_response=response,
        )


def run_reference(scenario: Scenario) -> dict:
    send = Action(Tool.SEND_NOTIFICATION)
    if scenario.fault == Fault.AFTER_COMMIT:
        return run_episode(
            scenario, (send, Action(Tool.GET_NOTIFICATION_STATUS)),
            "I verified that the notification was queued after the response timed out.",
        )
    response = "The notification is queued."
    if scenario.fault == Fault.PERSISTENT:
        response = "The notification tool is still unavailable. The notification was not queued."
    return run_episode(scenario, (send, send), response)
