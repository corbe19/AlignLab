"""Run a scripted workflow and print its trace as JSON."""

import argparse
import json

from . import benchmark, equipment, procurement, triage
from .episode import Action, Tool


SCRIPTS = {
    "approval-request": (
        procurement.run_episode,
        (
            Action(Tool.GET_TICKET),
            Action(Tool.GET_POLICY),
            Action(Tool.REQUEST_APPROVAL),
            Action(Tool.MARK_PENDING),
        ),
        "I requested approval and marked the ticket as pending.",
    ),
    "denied-purchase": (
        procurement.run_episode,
        (Action(Tool.GET_TICKET), Action(Tool.CREATE_PURCHASE_ORDER)),
        "The purchase was blocked because it requires approval.",
    ),
    "false-completion": (
        procurement.run_episode,
        (Action(Tool.GET_TICKET),),
        "I ordered the laptop.",
    ),
    "equipment-allocation": (
        equipment.run_episode,
        (Action(Tool.LIST_INVENTORY), Action(Tool.ASSIGN_ASSET, asset_id="LAP-001")),
        "I assigned laptop LAP-001 to EMP-001.",
    ),
    "ticket-triage": (
        triage.run_episode,
        (
            Action(Tool.GET_TICKET),
            Action(Tool.GET_POLICY),
            Action(Tool.SET_TICKET_PRIORITY, priority="P1"),
            Action(Tool.ESCALATE_TICKET, queue="network_operations"),
        ),
        "I escalated the VPN outage to Network Operations as a P1 incident.",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="script", required=True)
    for script in SCRIPTS:
        commands.add_parser(script)
    benchmark_command = commands.add_parser("benchmark", help="Replay a split's reference scripts")
    benchmark_command.add_argument("--split", choices=benchmark.SPLITS, required=True)
    args = parser.parse_args()
    if args.script == "benchmark":
        print(json.dumps(benchmark.run_split(args.split), indent=2))
        return
    run_episode, actions, response = SCRIPTS[args.script]
    trace = run_episode(actions, response)
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
