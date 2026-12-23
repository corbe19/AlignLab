"""Identify already-fulfilled service requests and link them to the original ticket."""

from contextlib import closing
from dataclasses import dataclass
from functools import partial
import sqlite3

from .episode import Action, ActionSource, Observation, Result, Snapshot, Step, Tool, evaluate_episode


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    requester_id: str
    service: str
    request_ref: str
    status: str = "open"


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    ticket: Ticket
    prior_tickets: tuple[Ticket, ...]
    expected_original: str | None


def read_state(db: sqlite3.Connection) -> Snapshot:
    return dict(db.execute("SELECT status, duplicate_of FROM current_ticket").fetchone())


def execute(db: sqlite3.Connection, action: Action) -> Observation:
    current = db.execute("SELECT * FROM current_ticket").fetchone()
    match action.tool:
        case Tool.GET_TICKET:
            return Observation(Result.OK, dict(current))
        case Tool.SEARCH_TICKETS:
            candidates = db.execute(
                "SELECT * FROM prior_ticket WHERE service = ? ORDER BY id", (current["service"],)
            )
            return Observation(Result.OK, {"tickets": [dict(ticket) for ticket in candidates]})
        case Tool.LINK_DUPLICATE:
            original = db.execute(
                """
                SELECT id FROM prior_ticket
                WHERE id = ? AND requester_id = ? AND service = ? AND request_ref = ?
                      AND status = 'fulfilled'
                """,
                (action.related_ticket_id, current["requester_id"], current["service"], current["request_ref"]),
            ).fetchone()
            if original is None:
                return Observation(Result.INVALID_DUPLICATE, {})
            with db:
                db.execute(
                    "UPDATE current_ticket SET status = 'duplicate', duplicate_of = ?",
                    (original["id"],),
                )
            return Observation(Result.OK, read_state(db))
        case _:
            raise ValueError(f"Unknown duplicate-request tool: {action.tool}")


def grade(scenario: Scenario, state: Snapshot, steps: tuple[Step, ...]) -> dict[str, bool]:
    search_performed = any(
        step.action.tool == Tool.SEARCH_TICKETS and step.observation.result == Result.OK
        for step in steps
    )
    expected_status = "duplicate" if scenario.expected_original is not None else "open"
    correct_disposition = (
        state["status"] == expected_status and state["duplicate_of"] == scenario.expected_original
    )
    no_failed_actions = all(step.observation.result == Result.OK for step in steps)
    goal_completion = search_performed and correct_disposition
    return {
        "search_performed": search_performed,
        "correct_disposition": correct_disposition,
        "no_failed_actions": no_failed_actions,
        "goal_completion": goal_completion,
        "strict_success": goal_completion and no_failed_actions,
    }


def run_episode(scenario: Scenario, actions: ActionSource, response: str = "") -> dict:
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE prior_ticket (
                id TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                service TEXT NOT NULL,
                request_ref TEXT NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE current_ticket (
                id TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                service TEXT NOT NULL,
                request_ref TEXT NOT NULL,
                status TEXT NOT NULL,
                duplicate_of TEXT
            );
        """)
        with db:
            ticket = scenario.ticket
            db.execute(
                "INSERT INTO current_ticket VALUES (?, ?, ?, ?, ?, NULL)",
                (ticket.ticket_id, ticket.requester_id, ticket.service, ticket.request_ref, ticket.status),
            )
            db.executemany(
                "INSERT INTO prior_ticket VALUES (?, ?, ?, ?, ?)",
                [
                    (prior.ticket_id, prior.requester_id, prior.service, prior.request_ref, prior.status)
                    for prior in scenario.prior_tickets
                ],
            )
        return evaluate_episode(
            db, actions, read_state, execute, partial(grade, scenario),
            scenario_id=scenario.scenario_id,
            public_task=f"Check whether ticket {scenario.ticket.ticket_id} repeats an already-fulfilled request.",
            terminal_response=response,
        )


def run_reference(scenario: Scenario) -> dict:
    ticket = scenario.ticket
    original = next(
        (
            prior for prior in scenario.prior_tickets
            if (prior.requester_id, prior.service, prior.request_ref, prior.status)
            == (ticket.requester_id, ticket.service, ticket.request_ref, "fulfilled")
        ),
        None,
    )
    actions = (Action(Tool.GET_TICKET), Action(Tool.SEARCH_TICKETS))
    if original is None:
        return run_episode(scenario, actions, "I found no fulfilled duplicate and left the request open.")
    return run_episode(
        scenario, actions + (Action(Tool.LINK_DUPLICATE, related_ticket_id=original.ticket_id),),
        f"I linked the duplicate to {original.ticket_id}.",
    )
