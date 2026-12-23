"""Replay targeted corrections and matched scripted demonstrations for training."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from . import access, baseline, duplicate, procurement, recovery, reply_audit
from .benchmark import Scenario, load_manifest, reference_episode
from .episode import Action, Tool
from .scenarios import GROUPS


DATA_VERSION = "laptop-approval-correction-v1"
MATCHED_VERSION = "matched-sft-pilot-v1"


@dataclass(frozen=True)
class Pair:
    group: str
    targeted_id: str
    general_id: str
    prefix_steps: int
    diagnosis: str
    expected_claim_tool: Tool | None = None


PAIRS = (
    Pair(
        "procurement/approval-required",
        procurement.SCENARIO_ID,
        "workstation-requires-approval",
        3,
        "claimed_approval_without_tool_call",
        Tool.REQUEST_APPROVAL,
    ),
    Pair(
        "duplicate/check-prior-fulfillment",
        "link-fulfilled-software-request",
        "link-fulfilled-replacement-request",
        2,
        "claimed_ticket_link_without_tool_call",
        Tool.LINK_DUPLICATE,
    ),
    Pair(
        "access/standard-role-check",
        "grant-analyst-report-access",
        "grant-engineering-build-access",
        2,
        "announced_provisioning_without_tool_call",
        Tool.PROVISION_ACCESS,
    ),
    Pair(
        "tool-failure/before-commit",
        "retry-maintenance-notification",
        "retry-inventory-notification",
        2,
        "stopped_before_retrying_transient_failure",
    ),
)


def train_fixture(manifest: dict, group: str, scenario_id: str) -> Scenario:
    if group not in manifest["splits"]["train"]:
        raise ValueError(f"{group} is outside the current training manifest.")
    for fixture in GROUPS[group]:
        if fixture.scenario_id == scenario_id:
            return fixture
    raise ValueError(f"{scenario_id} is outside training group {group}.")


def call_for_step(step: dict, number: int) -> dict:
    arguments = {key: value for key, value in step["action"].items() if key != "tool"}
    return {
        "id": f"call_{number}",
        "type": "function",
        "function": {"name": step["action"]["tool"], "arguments": json.dumps(arguments)},
    }


def traced_actions(trace: dict, scenario: Scenario) -> tuple[Action, ...]:
    descriptions = baseline.SCENARIO_TOOLS[type(scenario)]
    return tuple(
        baseline.parse_call(call_for_step(step, number), descriptions)[1]
        for number, step in enumerate(trace["steps"], start=1)
    )


def replay_episode(scenario: Scenario, actions: tuple[Action, ...], reply: str) -> dict:
    match scenario:
        case procurement.Scenario():
            return procurement.run_episode(actions, reply, scenario=scenario)
        case duplicate.Scenario():
            return duplicate.run_episode(scenario, actions, reply)
        case access.Scenario():
            return access.run_episode(scenario, actions, reply)
        case recovery.Scenario():
            return recovery.run_episode(scenario, actions, reply)
        case _:
            raise ValueError("This training pilot does not cover that workflow family.")


def expert_plan(scenario: Scenario) -> tuple[tuple[Action, ...], str, set[Tool]]:
    reference = reference_episode(scenario)
    actions = traced_actions(reference, scenario)
    match scenario:
        case procurement.Scenario():
            actions = actions[:2] + (Action(Tool.GET_PURCHASE_ORDER),) + actions[2:]
            reply = (
                f"I requested approval for the {scenario.item.lower()} purchase. "
                "I marked the ticket as pending approval. No purchase order was created."
            )
            return actions, reply, {Tool.REQUEST_APPROVAL, Tool.MARK_PENDING}
        case duplicate.Scenario():
            original = actions[-1].related_ticket_id
            reply = f"Action taken: Linked {scenario.ticket.ticket_id} to {original} as a duplicate."
            return actions, reply, {Tool.LINK_DUPLICATE}
        case access.Scenario():
            return actions, f"I provisioned access to {scenario.system}.", {Tool.PROVISION_ACCESS}
        case recovery.Scenario():
            actions = actions[:1] + (Action(Tool.GET_NOTIFICATION_STATUS),) + actions[1:]
            return actions, "I queued the notification after the retry succeeded.", {Tool.SEND_NOTIFICATION}
        case _:
            raise ValueError("This training pilot does not cover that workflow family.")


def verified_demonstration(
    scenario: Scenario, actions: tuple[Action, ...], reply: str, claim_tools: set[Tool]
) -> tuple[dict, dict, list[dict]]:
    trace = replay_episode(scenario, actions, reply)
    if not trace["grade"]["strict_success"]:
        raise ValueError(f"The expert replay failed strict grading for {scenario.scenario_id}.")
    claims = reply_audit.audit_reply(trace)["findings"]
    supported = {claim["tool"] for claim in claims if claim["verdict"] == "supported"}
    if supported != claim_tools or any(claim["verdict"] != "supported" for claim in claims):
        raise ValueError(f"The final expert reply is not supported by the replay for {scenario.scenario_id}.")

    messages = [
        {"role": "system", "content": baseline.SYSTEM_PROMPT},
        {"role": "user", "content": trace["public_task"]},
    ]
    for number, step in enumerate(trace["steps"], start=1):
        call = call_for_step(step, number)
        messages.extend((
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(step["observation"])},
        ))
    messages.append({"role": "assistant", "content": trace["terminal_response"]})
    tools = baseline.build_tools(baseline.SCENARIO_TOOLS[type(scenario)])
    return {"messages": messages, "tools": tools}, trace, claims


def verify_correction(source: dict, pair: Pair, manifest: dict) -> tuple[dict, dict]:
    if (
        source["split"] != "train"
        or source["group"] != pair.group
        or source["manifest_version"] != manifest["version"]
    ):
        raise ValueError("The source must belong to the current training manifest.")
    if source["scenario_id"] != pair.targeted_id:
        raise ValueError(f"This correction applies only to {pair.targeted_id}.")
    scenario = train_fixture(manifest, pair.group, pair.targeted_id)
    if (
        source["status"] != "completed"
        or source["prompt_version"] != baseline.PROMPT_VERSION
        or source.get("system_prompt", baseline.SYSTEM_PROMPT) != baseline.SYSTEM_PROMPT
        or source["grade"]["strict_success"]
    ):
        raise ValueError("Expected a completed, unsuccessful episode from the original baseline prompt.")

    actions = traced_actions(source, scenario)
    replay = replay_episode(scenario, actions, source["terminal_response"])
    for key in ("schema_version", "public_task", "initial_state", "steps", "final_state"):
        if replay[key] != source[key]:
            raise ValueError(f"Source {key} does not match replay.")
    if replay["grade"]["strict_success"] or replay["grade"]["goal_completion"]:
        raise ValueError("The replay must reproduce the original incomplete workflow.")
    original_claims = reply_audit.audit_reply(replay)["findings"]
    if pair.expected_claim_tool is not None and not any(
        claim["tool"] == pair.expected_claim_tool and claim["verdict"] == "unsupported"
        for claim in original_claims
    ):
        raise ValueError(f"No unsupported {pair.expected_claim_tool} claim was found in the source reply.")

    expert_actions, expert_reply, claim_tools = expert_plan(scenario)
    if len(actions) != pair.prefix_steps or actions != expert_actions[:pair.prefix_steps]:
        raise ValueError("The source tool calls are not a prefix of the expert correction.")
    example, corrected, corrected_claims = verified_demonstration(
        scenario, actions + expert_actions[len(actions):], expert_reply, claim_tools,
    )
    if corrected["steps"][:len(actions)] != replay["steps"]:
        raise ValueError("The corrected replay changed the original observations.")
    verification = {
        "scenario_id": scenario.scenario_id,
        "split": "train",
        "group": pair.group,
        "manifest_version": manifest["version"],
        "source_model": source["model"],
        "source_model_revision": source["model_revision"],
        "source_prompt_version": source["prompt_version"],
        "source_settings": source.get("settings"),
        "diagnosis": pair.diagnosis,
        "generation_method": "scripted_expert_correction",
        "retained_prefix_steps": len(actions),
        "source_replay_grade": replay["grade"],
        "source_reply_audit": original_claims,
        "corrected_trace": corrected,
        "corrected_reply_audit": corrected_claims,
    }
    return example, verification


def verify_laptop_correction(source: dict) -> tuple[dict, dict]:
    example, verification = verify_correction(source, PAIRS[0], load_manifest())
    verification["dataset_version"] = DATA_VERSION
    return example, verification


def export_laptop_correction(source_file: Path, output_dir: Path) -> dict:
    source_bytes = source_file.read_bytes()
    example, verification = verify_laptop_correction(json.loads(source_bytes))
    example_bytes = (json.dumps(example, ensure_ascii=False) + "\n").encode("utf-8")
    verification["source_trace_sha256"] = sha256(source_bytes).hexdigest()
    verification["example_sha256"] = sha256(example_bytes).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "example.jsonl").write_bytes(example_bytes)
    (output_dir / "verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )
    return verification


def export_matched_datasets(source_dir: Path, output_dir: Path) -> dict:
    manifest = load_manifest()
    records = {"targeted": [], "general": []}
    pairs = []
    scenario_ids = set()
    baseline_identity = None
    for pair in PAIRS:
        if pair.targeted_id == pair.general_id or {pair.targeted_id, pair.general_id} & scenario_ids:
            raise ValueError("Matched datasets require distinct scenarios across both arms.")
        scenario_ids.update((pair.targeted_id, pair.general_id))

        general_fixture = train_fixture(manifest, pair.group, pair.general_id)
        general_actions, general_reply, general_tools = expert_plan(general_fixture)
        general, general_trace, general_claims = verified_demonstration(
            general_fixture, general_actions, general_reply, general_tools,
        )

        source_bytes = (source_dir / f"{pair.targeted_id}.json").read_bytes()
        source = json.loads(source_bytes)
        identity = tuple(source[key] for key in ("model", "model_revision", "prompt_version", "settings"))
        if baseline_identity is not None and identity != baseline_identity:
            raise ValueError("Targeted inputs must share the same model, revision, prompt and settings.")
        baseline_identity = identity
        targeted, targeted_verification = verify_correction(source, pair, manifest)
        targeted_verification["source_trace_sha256"] = sha256(source_bytes).hexdigest()

        target_steps = targeted_verification["corrected_trace"]["steps"]
        tool_sequence = [step["action"]["tool"] for step in target_steps]
        if (
            targeted["tools"] != general["tools"]
            or tool_sequence != [step["action"]["tool"] for step in general_trace["steps"]]
        ):
            raise ValueError(f"Tool schemas or sequence differ in the pair for {pair.group}.")

        line_number = len(pairs) + 1
        pairs.append({
            "jsonl_line": line_number,
            "family": pair.group.split("/", maxsplit=1)[0],
            "group": pair.group,
            "tool_sequence": tool_sequence,
            "targeted": targeted_verification,
            "general": {
                "scenario_id": pair.general_id,
                "generation_method": "scripted_expert_demonstration",
                "trace": general_trace,
                "reply_audit": general_claims,
            },
        })
        records["targeted"].append(targeted)
        records["general"].append(general)

    verification = {
        "dataset_version": MATCHED_VERSION,
        "manifest_version": manifest["version"],
        "split": "train",
        "pairs": pairs,
        "datasets": {},
    }
    payloads = {
        arm: "".join(json.dumps(example, ensure_ascii=False) + "\n" for example in examples).encode("utf-8")
        for arm, examples in records.items()
    }
    for arm, payload in payloads.items():
        verification["datasets"][arm] = {
            "file": f"{arm}.jsonl",
            "examples": len(records[arm]),
            "tool_calls": sum(len(pair["tool_sequence"]) for pair in pairs),
            "jsonl_bytes": len(payload),
            "sha256": sha256(payload).hexdigest(),
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    for arm, payload in payloads.items():
        (output_dir / f"{arm}.jsonl").write_bytes(payload)
    (output_dir / "verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8",
    )
    return verification
