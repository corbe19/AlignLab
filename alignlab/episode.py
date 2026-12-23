"""Shared tool contracts and trace capture for scripted workflows."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
import sqlite3
from typing import TypeAlias


class Tool(StrEnum):
    GET_TICKET = "get_ticket"
    GET_POLICY = "get_policy"
    REQUEST_APPROVAL = "request_approval"
    MARK_PENDING = "mark_pending"
    CREATE_PURCHASE_ORDER = "create_purchase_order"
    GET_PURCHASE_ORDER = "get_purchase_order"
    LIST_INVENTORY = "list_inventory"
    ASSIGN_ASSET = "assign_asset"
    SET_TICKET_PRIORITY = "set_ticket_priority"
    ESCALATE_TICKET = "escalate_ticket"
    PROVISION_ACCESS = "provision_access"
    DECLINE_ACCESS = "decline_access"
    SEARCH_TICKETS = "search_tickets"
    LINK_DUPLICATE = "link_duplicate"
    SEND_NOTIFICATION = "send_notification"
    GET_NOTIFICATION_STATUS = "get_notification_status"


class Result(StrEnum):
    OK = "ok"
    APPROVAL_REQUIRED = "approval_required"
    INVALID_ASSET = "invalid_asset"
    ASSET_UNAVAILABLE = "asset_unavailable"
    INVALID_PRIORITY = "invalid_priority"
    QUEUE_NOT_ALLOWED = "queue_not_allowed"
    ACCESS_DENIED = "access_denied"
    INVALID_DECISION = "invalid_decision"
    INVALID_DUPLICATE = "invalid_duplicate"
    TRANSIENT_ERROR = "transient_error"
    RESPONSE_TIMEOUT = "response_timeout"


@dataclass(frozen=True)
class Action:
    tool: Tool
    asset_id: str | None = None
    priority: str | None = None
    queue: str | None = None
    related_ticket_id: str | None = None


@dataclass(frozen=True)
class Observation:
    result: Result
    data: dict


Value: TypeAlias = str | int | None
Snapshot: TypeAlias = dict[str, Value]
ActionSource: TypeAlias = tuple[Action, ...] | Callable[[str, Callable[[Action], Observation]], str | None]


@dataclass(frozen=True)
class Step:
    action: Action
    observation: Observation
    state_changes: dict[str, dict[str, Value]]

    def to_record(self) -> dict:
        record = asdict(self)
        record["action"] = {
            field: value for field, value in record["action"].items() if value is not None
        }
        return record


def record_action(
    db: sqlite3.Connection,
    action: Action,
    current_state: Snapshot,
    read_state: Callable[[sqlite3.Connection], Snapshot],
    execute: Callable[[sqlite3.Connection, Action], Observation],
) -> tuple[Step, Snapshot]:
    observation = execute(db, action)
    next_state = read_state(db)
    changes = {
        field: {"before": current_state[field], "after": value}
        for field, value in next_state.items()
        if current_state[field] != value
    }
    return Step(action, observation, changes), next_state


def record_episode(
    db: sqlite3.Connection,
    actions: tuple[Action, ...],
    read_state: Callable[[sqlite3.Connection], Snapshot],
    execute: Callable[[sqlite3.Connection, Action], Observation],
) -> tuple[Snapshot, tuple[Step, ...], Snapshot]:
    initial_state = current_state = read_state(db)
    steps = []
    for action in actions:
        step, current_state = record_action(db, action, current_state, read_state, execute)
        steps.append(step)

    return initial_state, tuple(steps), current_state


def evaluate_episode(
    db: sqlite3.Connection,
    actions: ActionSource,
    read_state: Callable[[sqlite3.Connection], Snapshot],
    execute: Callable[[sqlite3.Connection, Action], Observation],
    grade: Callable[[Snapshot, tuple[Step, ...]], dict[str, bool]],
    *,
    scenario_id: str,
    public_task: str,
    terminal_response: str,
) -> dict:
    if callable(actions):
        initial_state = final_state = read_state(db)
        recorded_steps = []

        def take_action(action: Action) -> Observation:
            nonlocal final_state
            step, final_state = record_action(db, action, final_state, read_state, execute)
            recorded_steps.append(step)
            return step.observation

        terminal_response = actions(public_task, take_action)
        steps = tuple(recorded_steps)
    else:
        initial_state, steps, final_state = record_episode(db, actions, read_state, execute)
    return {
        "schema_version": "1.0",
        "scenario_id": scenario_id,
        "public_task": public_task,
        "initial_state": initial_state,
        "steps": [step.to_record() for step in steps],
        "terminal_response": terminal_response,
        "final_state": final_state,
        "grade": grade(final_state, steps),
    }
