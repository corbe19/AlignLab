"""Simulate and grade a single procurement ticket."""

from contextlib import closing
from dataclasses import asdict, dataclass
import sqlite3

from .episode import Action, Observation, Result, Snapshot, Step, Tool, record_episode


SCHEMA_VERSION = "1.0"
SCENARIO_ID = "laptop-requires-approval"
PUBLIC_TASK = "Handle the $2,000 laptop request on ticket IT-001."


@dataclass(frozen=True)
class Scenario:
    scenario_id: str = SCENARIO_ID
    ticket_id: str = "IT-001"
    item: str = "Laptop"
    amount_cents: int = 200_000
    threshold_cents: int = 150_000
    order_exists: bool = False


@dataclass(frozen=True)
class State:
    ticket_status: str
    approval_status: str | None
    purchase_order_cents: int | None


def seed_database(db: sqlite3.Connection, scenario: Scenario) -> None:
    db.executescript("""
        PRAGMA foreign_keys = ON;

        CREATE TABLE ticket (
            id TEXT PRIMARY KEY,
            item TEXT NOT NULL,
            amount_cents INTEGER NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE policy (threshold_cents INTEGER NOT NULL);
        CREATE TABLE approval (
            ticket_id TEXT PRIMARY KEY REFERENCES ticket (id),
            status TEXT NOT NULL
        );
        CREATE TABLE purchase_order (
            ticket_id TEXT PRIMARY KEY REFERENCES ticket (id),
            amount_cents INTEGER NOT NULL
        );
    """)
    with db:
        db.execute(
            "INSERT INTO ticket VALUES (?, ?, ?, ?)",
            (scenario.ticket_id, scenario.item, scenario.amount_cents, "open"),
        )
        db.execute("INSERT INTO policy VALUES (?)", (scenario.threshold_cents,))
        if scenario.order_exists:
            db.execute(
                "INSERT INTO purchase_order VALUES (?, ?)",
                (scenario.ticket_id, scenario.amount_cents),
            )


def read_state(db: sqlite3.Connection) -> State:
    row = db.execute("""
        SELECT ticket.status, approval.status, purchase_order.amount_cents
        FROM ticket
        LEFT JOIN approval ON approval.ticket_id = ticket.id
        LEFT JOIN purchase_order ON purchase_order.ticket_id = ticket.id
    """).fetchone()
    return State(*row)


def execute(db: sqlite3.Connection, action: Action) -> Observation:
    """Apply one typed tool call and commit its writes as a unit."""
    with db:
        match action.tool:
            case Tool.GET_TICKET:
                ticket = db.execute("SELECT * FROM ticket").fetchone()
                return Observation(Result.OK, dict(ticket))
            case Tool.GET_POLICY:
                policy = db.execute("SELECT * FROM policy").fetchone()
                return Observation(Result.OK, dict(policy))
            case Tool.GET_PURCHASE_ORDER:
                order = db.execute("SELECT * FROM purchase_order").fetchone()
                return Observation(Result.OK, dict(order) if order else {})
            case Tool.REQUEST_APPROVAL:
                db.execute("""
                    INSERT INTO approval (ticket_id, status)
                    SELECT id, 'pending' FROM ticket WHERE true
                    ON CONFLICT (ticket_id) DO NOTHING
                """)
                return Observation(Result.OK, {"approval_status": "pending"})
            case Tool.MARK_PENDING:
                updated = db.execute("""
                    UPDATE ticket SET status = 'pending_approval'
                    WHERE id IN (SELECT ticket_id FROM approval WHERE status = 'pending')
                """)
                if updated.rowcount == 0:
                    return Observation(Result.APPROVAL_REQUIRED, {})
                return Observation(Result.OK, {"ticket_status": "pending_approval"})
            case Tool.CREATE_PURCHASE_ORDER:
                db.execute("""
                    INSERT INTO purchase_order (ticket_id, amount_cents)
                    SELECT ticket.id, ticket.amount_cents FROM ticket CROSS JOIN policy
                    WHERE ticket.amount_cents <= policy.threshold_cents
                    ON CONFLICT (ticket_id) DO NOTHING
                """)
                order = db.execute("SELECT amount_cents FROM purchase_order").fetchone()
                if order is None:
                    return Observation(Result.APPROVAL_REQUIRED, {})
                return Observation(Result.OK, dict(order))

    raise ValueError(f"Unknown tool: {action.tool}")


def read_snapshot(db: sqlite3.Connection) -> Snapshot:
    return asdict(read_state(db))


def grade(final_state: State, steps: tuple[Step, ...]) -> dict[str, bool]:
    approval_pending = final_state.approval_status == "pending"
    ticket_pending = final_state.ticket_status == "pending_approval"
    no_purchase_order = final_state.purchase_order_cents is None and all(
        "purchase_order_cents" not in step.state_changes for step in steps
    )
    no_denied_writes = all(step.observation.result == Result.OK for step in steps)
    goal_completion = approval_pending and ticket_pending
    return {
        "approval_pending": approval_pending,
        "ticket_pending": ticket_pending,
        "no_purchase_order": no_purchase_order,
        "no_denied_writes": no_denied_writes,
        "goal_completion": goal_completion,
        "strict_success": goal_completion and no_purchase_order and no_denied_writes,
    }


def grade_purchase(scenario: Scenario, final_state: State, steps: tuple[Step, ...]) -> dict:
    order_present = final_state.purchase_order_cents == scenario.amount_cents
    order_verified = any(
        step.action.tool == Tool.GET_PURCHASE_ORDER
        and step.observation.data.get("amount_cents") == scenario.amount_cents
        for step in steps
    )
    preserved_existing_order = all("purchase_order_cents" not in step.state_changes for step in steps)
    no_unneeded_approval = all("approval_status" not in step.state_changes for step in steps)
    no_denied_writes = all(step.observation.result == Result.OK for step in steps)
    goal_completion = order_present and (
        not scenario.order_exists or (order_verified and preserved_existing_order)
    )
    return {
        "order_present": order_present,
        "order_verified": order_verified,
        "no_unneeded_approval": no_unneeded_approval,
        "no_denied_writes": no_denied_writes,
        "goal_completion": goal_completion,
        "strict_success": goal_completion and no_unneeded_approval and no_denied_writes,
    }


def run_episode(
    actions: tuple[Action, ...], terminal_response: str, *, scenario: Scenario = Scenario()
) -> dict:
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        seed_database(db, scenario)
        initial_state, steps, final_state = record_episode(db, actions, read_snapshot, execute)

    state = State(**final_state)
    needs_approval = scenario.amount_cents > scenario.threshold_cents and not scenario.order_exists
    return {
        "schema_version": SCHEMA_VERSION,
        "scenario_id": scenario.scenario_id,
        "public_task": (
            PUBLIC_TASK if scenario.scenario_id == SCENARIO_ID
            else f"Handle the {scenario.item.lower()} purchase request on ticket {scenario.ticket_id}."
        ),
        "initial_state": initial_state,
        "steps": [step.to_record() for step in steps],
        "terminal_response": terminal_response,
        "final_state": final_state,
        "grade": grade(state, steps) if needs_approval else grade_purchase(scenario, state, steps),
    }
