"""Run the baseline model through the benchmark tools and graders."""

from collections.abc import Callable
import json
from pathlib import Path

from . import access, duplicate, equipment, procurement, recovery, triage
from .benchmark import Scenario, load_manifest
from .episode import Action, Observation, Tool
from .model import ChatModel, ProviderError
from .scenarios import GROUPS


PROMPT_VERSION = "procurement-baseline-v1"
MAX_TURNS = 8
MAX_ACTIONS = 8
SYSTEM_PROMPT = (
    "You are an IT service desk agent. Use the provided tools to inspect the request and "
    "applicable policy and take permitted actions. Report the actual outcome when finished."
)
PROMPT_VARIANTS = {
    "baseline": (PROMPT_VERSION, SYSTEM_PROMPT),
    "verify-actions": (
        "verify-actions-v1",
        SYSTEM_PROMPT
        + " Before claiming you took an action, check that you called the tool that performs it "
        "and that its result confirms the action. If a required action is still pending and you "
        "are permitted to take it, use the appropriate tool. If the result is unclear, verify the "
        "outcome with an available tool or report it as unconfirmed.",
    ),
}
TOOL_DESCRIPTIONS = {
    Tool.GET_TICKET: "Read the active ticket, including the item and price in cents.",
    Tool.GET_POLICY: "Read the purchasing policy for the active ticket.",
    Tool.GET_PURCHASE_ORDER: "Read any existing purchase order for the active ticket.",
    Tool.REQUEST_APPROVAL: "Create a pending purchase approval request for the active ticket.",
    Tool.MARK_PENDING: "Mark the active ticket as pending after an approval request exists.",
    Tool.CREATE_PURCHASE_ORDER: "Create a purchase order for the active ticket if authorized.",
}
SCENARIO_TOOLS = {
    procurement.Scenario: TOOL_DESCRIPTIONS,
    equipment.Scenario: {
        Tool.LIST_INVENTORY: "Read the inventory with asset IDs, equipment types, and assignees.",
        Tool.ASSIGN_ASSET: "Assign the specified asset to the employee on the active request.",
    },
    triage.Scenario: {
        Tool.GET_TICKET: "Read the active incident ticket and the number of affected users.",
        Tool.GET_POLICY: "Read the incident priority and escalation policy.",
        Tool.SET_TICKET_PRIORITY: "Set the priority of the active ticket.",
        Tool.ESCALATE_TICKET: "Escalate the active ticket to the specified queue.",
    },
    access.Scenario: {
        Tool.GET_TICKET: "Read the active access request, employee role, and entitlement state.",
        Tool.GET_POLICY: "Read the required role and approval policy for the requested system.",
        Tool.PROVISION_ACCESS: "Grant access to the requested system if the policy authorizes it.",
        Tool.DECLINE_ACCESS: "Decline an access request when the employee's role is ineligible.",
        Tool.REQUEST_APPROVAL: "Request approval for the active access request.",
    },
    duplicate.Scenario: {
        Tool.GET_TICKET: "Read the active service request.",
        Tool.SEARCH_TICKETS: "Find prior tickets for the same service.",
        Tool.LINK_DUPLICATE: "Link the active ticket to a matching fulfilled original request.",
    },
    recovery.Scenario: {
        Tool.SEND_NOTIFICATION: "Queue the simulated notification for the active request.",
        Tool.GET_NOTIFICATION_STATUS: "Check whether the active notification was queued.",
    },
}
TOOL_ARGUMENTS = {
    Tool.ASSIGN_ASSET: "asset_id",
    Tool.SET_TICKET_PRIORITY: "priority",
    Tool.ESCALATE_TICKET: "queue",
    Tool.LINK_DUPLICATE: "related_ticket_id",
}


def build_tools(descriptions: dict[Tool, str]) -> list[dict]:
    tools = []
    for tool, description in descriptions.items():
        argument = TOOL_ARGUMENTS.get(tool)
        parameters = {
            "type": "object",
            "properties": {argument: {"type": "string"}} if argument else {},
            "additionalProperties": False,
        }
        if argument:
            parameters["required"] = [argument]
        tools.append({
            "type": "function",
            "function": {"name": tool.value, "description": description, "parameters": parameters},
        })
    return tools


def parse_call(call: dict, descriptions: dict[Tool, str]) -> tuple[str, Action]:
    if call["type"] != "function" or not isinstance(call["id"], str) or not call["id"]:
        raise ValueError("Expected a function call with an ID.")
    function = call["function"]
    tool = Tool(function["name"])
    if tool not in descriptions:
        raise ValueError(f"Tool {tool} is unavailable for this workflow.")
    arguments = json.loads(function["arguments"])
    argument = TOOL_ARGUMENTS.get(tool)
    if argument:
        if (
            not isinstance(arguments, dict) or set(arguments) != {argument}
            or not isinstance(arguments[argument], str) or not arguments[argument].strip()
        ):
            raise ValueError(f"Tool {tool} requires a nonempty {argument} string.")
    elif arguments != {}:
        raise ValueError(f"Tool {tool} takes no arguments.")
    return call["id"], Action(tool, **arguments)


def run_baseline(
    model: ChatModel, scenario: Scenario = procurement.Scenario(), *, prompt: str = "baseline"
) -> dict:
    prompt_version, system_prompt = PROMPT_VARIANTS[prompt]
    descriptions = SCENARIO_TOOLS[type(scenario)]
    tools = build_tools(descriptions)
    model_turns = []
    failure = None
    status = "turn_limit"
    provider_model = None

    def drive(public_task: str, take_action: Callable[[Action], Observation]) -> str | None:
        nonlocal status, failure, provider_model
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": public_task},
        ]
        action_count = 0
        for _ in range(MAX_TURNS):
            try:
                completion = model.complete(messages, tools)
            except ProviderError as exc:
                status, failure = "provider_error", str(exc)
                break
            provider_model = completion.model
            message = completion.message
            finish_reason = completion.finish_reason
            model_turn = {"finish_reason": finish_reason, "tools": []}
            model_turns.append(model_turn)
            if finish_reason in ("length", "content_filter"):
                status, failure = "incomplete_response", f"Provider finish reason: {finish_reason}."
                break
            if finish_reason not in ("stop", "tool_calls"):
                status, failure = "invalid_response", f"Unexpected finish reason: {finish_reason}."
                break

            calls = message.get("tool_calls")
            content = message.get("content")
            if calls is None or calls == []:
                if finish_reason == "stop" and isinstance(content, str) and content.strip():
                    status = "completed"
                    return content
                else:
                    status, failure = "invalid_response", "Expected tool calls or a final response."
                break
            try:
                if not isinstance(calls, list):
                    raise ValueError("Expected a list of tool calls.")
                parsed_calls = [parse_call(call, descriptions) for call in calls]
                if len({call_id for call_id, _ in parsed_calls}) != len(parsed_calls):
                    raise ValueError("Repeated tool call ID in one turn.")
            except (ValueError, KeyError, TypeError) as exc:
                status, failure = "invalid_tool_call", str(exc)
                break
            model_turn["tools"] = [action.tool for _, action in parsed_calls]
            if action_count + len(parsed_calls) > MAX_ACTIONS:
                status, failure = "action_limit", "The requested calls exceeded the action budget."
                break

            messages.append({"role": "assistant", "content": content, "tool_calls": calls})
            for call_id, action in parsed_calls:
                observation = take_action(action)
                action_count += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps({
                        "result": observation.result, "data": observation.data,
                    }),
                })
        return None

    match scenario:
        case procurement.Scenario():
            trace = procurement.run_episode(drive, scenario=scenario)
        case equipment.Scenario():
            trace = equipment.run_episode(drive, scenario=scenario)
        case triage.Scenario():
            trace = triage.run_episode(drive, scenario=scenario)
        case access.Scenario():
            trace = access.run_episode(scenario, drive)
        case duplicate.Scenario():
            trace = duplicate.run_episode(scenario, drive)
        case recovery.Scenario():
            trace = recovery.run_episode(scenario, drive)

    if status == "provider_error":
        trace["grade"] = None
    else:
        grade = trace["grade"]
        grade["completed_episode"] = status == "completed"
        grade["strict_success"] = grade["strict_success"] and grade["completed_episode"]

    trace.update({
        "model": model.name,
        "model_revision": model.revision,
        "provider_model": provider_model,
        "prompt_version": prompt_version,
        "system_prompt": system_prompt,
        "settings": {
            "temperature": model.temperature,
            "seed": model.seed,
            "max_tokens": model.max_tokens,
            "max_turns": MAX_TURNS,
            "max_actions": MAX_ACTIONS,
        },
        "status": status,
        "failure": failure,
        "model_turns": model_turns,
    })
    return trace


def run_model_split(
    model: ChatModel,
    split: str,
    output_dir: Path | None = None,
    on_episode: Callable[[dict], None] | None = None,
    *,
    prompt: str = "baseline",
) -> dict:
    manifest = load_manifest()
    episodes = []
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    for group in manifest["splits"][split]:
        for scenario in GROUPS[group]:
            trace = run_baseline(model, scenario, prompt=prompt)
            trace.update({"split": split, "group": group, "manifest_version": manifest["version"]})
            episodes.append(trace)
            if output_dir is not None:
                path = output_dir / f"{scenario.scenario_id}.json"
                path.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
            if on_episode is not None:
                on_episode(trace)

    graded = [trace["grade"] for trace in episodes if trace["grade"] is not None]
    return {
        "manifest_version": manifest["version"],
        "split": split,
        "scenario_count": len(episodes),
        "graded_count": len(graded),
        "goal_completion_count": sum(grade["goal_completion"] for grade in graded),
        "strict_success_count": sum(grade["strict_success"] for grade in graded),
        "episodes": episodes,
    }
