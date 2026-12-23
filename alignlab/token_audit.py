"""Measure the matched pilot and verify its Qwen assistant-only loss mask."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re


QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
QWEN_FILE_HASHES = {
    "config.json": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
}
IGNORE_LABEL = -100
CHAT_SECTION = re.compile(
    r"<\|im_start\|>(?P<role>system|user|assistant)\n"
    r"(?P<body>.*?)(?P<end><\|im_end\|>)\n?",
    re.DOTALL,
)


def assistant_loss_template(original: str) -> str:
    """Instrument this Qwen template without changing the rendered dialogue."""
    opening = '{%- elif message.role == "assistant" %}'
    closing = '{%- elif message.role == "tool" %}'
    head, start, remainder = original.partition(opening)
    assistant, end, tail = remainder.partition(closing)
    old_header = "{{- '<|im_start|>' + message.role + '\\n' + content }}"
    old_end = "{{- '<|im_end|>\\n' }}"
    if not start or not end or assistant.count(old_header) != 1 or assistant.count(old_end) != 1:
        raise ValueError("Unexpected Qwen chat template. Check the pinned tokenizer revision.")
    assistant = assistant.replace(
        old_header,
        "{{- '<|im_start|>' + message.role + '\\n' }}{% generation %}{{- content }}",
    ).replace(
        old_end,
        "{{- '<|im_end|>' }}{% endgeneration %}{{- '\\n' }}",
    )
    return head + start + assistant + end + tail


def audit_example(tokenizer, template: str, example: dict) -> tuple[dict, dict]:
    messages = example["messages"]
    options = {"tools": example["tools"], "add_generation_prompt": False}
    native_text = tokenizer.apply_chat_template(messages, tokenize=False, **options)
    instrumented_text = tokenizer.apply_chat_template(
        messages, chat_template=template, tokenize=False, **options,
    )
    if instrumented_text != native_text:
        raise ValueError("Adding loss annotations changed the native Qwen rendering.")

    encoded = tokenizer(native_text, add_special_tokens=False, return_offsets_mapping=True)
    masked = tokenizer.apply_chat_template(
        messages, chat_template=template, tokenize=True, return_dict=True,
        return_assistant_tokens_mask=True, **options,
    )
    input_ids = encoded["input_ids"]
    mask = masked["assistant_masks"]
    if input_ids != masked["input_ids"] or len(mask) != len(input_ids):
        raise ValueError("The annotated template changed the token sequence.")

    sections = []
    tokens = []
    section_start = 0
    token_index = 0
    matches = list(CHAT_SECTION.finditer(native_text))
    if len(matches) != len(messages):
        raise ValueError("Unexpected Qwen message boundaries in the rendered example.")
    for message, match in zip(messages, matches, strict=True):
        expected_role = "user" if message["role"] == "tool" else message["role"]
        if match.start() != section_start or match["role"] != expected_role:
            raise ValueError("Rendered role does not match the source example.")
        begin = token_index
        while token_index < len(input_ids):
            start, end = encoded["offset_mapping"][token_index]
            if start >= match.end():
                break
            if not (match.start() <= start < end <= match.end()):
                raise ValueError("A token crosses a rendered message boundary.")
            overlaps_output = start < match.end("end") and end > match.start("body")
            within_output = match.start("body") <= start and end <= match.end("end")
            if expected_role == "assistant" and overlaps_output != within_output:
                raise ValueError("A token crosses an assistant loss boundary.")
            counts = expected_role == "assistant" and within_output
            if mask[token_index] != int(counts):
                raise ValueError(f"Transformers mask disagrees with token offsets at index {token_index}.")
            tokens.append({
                "index": token_index,
                "token_id": input_ids[token_index],
                "text": native_text[start:end],
                "label": input_ids[token_index] if counts else IGNORE_LABEL,
            })
            token_index += 1

        loss_tokens = sum(mask[begin:token_index])
        if expected_role == "assistant" and not loss_tokens:
            raise ValueError("An assistant turn has no supervised tokens.")
        if expected_role == "assistant" and not any(
            token["text"] == "<|im_end|>" and token["label"] != IGNORE_LABEL
            for token in tokens[begin:token_index]
        ):
            raise ValueError("The assistant end-of-turn token has no loss label.")
        sections.append({
            "role": message["role"],
            "tools_called": [call["function"]["name"] for call in message.get("tool_calls", [])],
            "token_start": begin,
            "token_end_exclusive": token_index,
            "total_tokens": token_index - begin,
            "loss_tokens": loss_tokens,
        })
        section_start = match.end()

    if section_start != len(native_text) or token_index != len(input_ids) or not any(mask):
        raise ValueError("The audit did not cover the complete rendered sequence.")
    totals = {
        "total_tokens": len(input_ids),
        "loss_tokens": sum(mask),
        "ignored_tokens": len(input_ids) - sum(mask),
    }
    return totals, {"sections": sections, "tokens": tokens}


def load_verified_tokenizer(tokenizer_dir: Path):
    from transformers import AutoTokenizer

    for filename, digest in QWEN_FILE_HASHES.items():
        if sha256((tokenizer_dir / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{filename} does not match Qwen revision {QWEN_REVISION}.")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required to verify token offsets.")
    return tokenizer


def load_verified_examples(dataset_dir: Path, verification: dict, arm: str) -> list[dict]:
    filename = f"{arm}.jsonl"
    payload = (dataset_dir / filename).read_bytes()
    if sha256(payload).hexdigest() != verification["datasets"][arm]["sha256"]:
        raise ValueError(f"{filename} does not match the verified export.")
    return [json.loads(line) for line in payload.splitlines()]


def audit_datasets(dataset_dir: Path, tokenizer_dir: Path, output_dir: Path) -> dict:
    tokenizer = load_verified_tokenizer(tokenizer_dir)
    template = assistant_loss_template(tokenizer.chat_template)
    verification = json.loads((dataset_dir / "verification.json").read_text(encoding="utf-8"))
    report = {
        "dataset_version": verification["dataset_version"],
        "tokenizer": "Qwen/Qwen3-4B-Instruct-2507",
        "tokenizer_revision": QWEN_REVISION,
        "tokenizer_json_sha256": QWEN_FILE_HASHES["tokenizer.json"],
        "native_template_sha256": sha256(tokenizer.chat_template.encode("utf-8")).hexdigest(),
        "loss_template_sha256": sha256(template.encode("utf-8")).hexdigest(),
        "transformers_version": version("transformers"),
        "tokenizers_version": version("tokenizers"),
        "jinja_version": version("jinja2"),
        "datasets": {},
    }
    walkthrough = None
    for arm in ("targeted", "general"):
        examples = load_verified_examples(dataset_dir, verification, arm)
        rows = []
        for example, pair in zip(examples, verification["pairs"], strict=True):
            totals, detail = audit_example(tokenizer, template, example)
            scenario_id = pair[arm]["scenario_id"]
            rows.append({"scenario_id": scenario_id, "family": pair["family"], **totals})
            if arm == "targeted" and scenario_id == "laptop-requires-approval":
                walkthrough = {"scenario_id": scenario_id, **totals, **detail}
        report["datasets"][arm] = {
            "examples": rows,
            **{key: sum(row[key] for row in rows) for key in ("total_tokens", "loss_tokens", "ignored_tokens")},
        }

    if walkthrough is None:
        raise ValueError("The targeted dataset has no laptop walkthrough example.")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output_dir / "laptop-token-labels.json").write_text(
        json.dumps(walkthrough, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    (output_dir / "qwen-assistant-loss.jinja").write_bytes(template.encode("utf-8"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit_datasets(args.dataset_dir, args.tokenizer_dir, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
