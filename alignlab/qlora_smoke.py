"""Run one pass of QLoRA on the verified targeted pilot and reload the adapter."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from .token_audit import (
    IGNORE_LABEL,
    QWEN_REVISION,
    assistant_loss_template,
    audit_example,
    load_verified_examples,
    load_verified_tokenizer,
)
from .training_data import MATCHED_VERSION, PAIRS


BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 42
RANK = 8
ALPHA = 16
LEARNING_RATE = 2e-4


def prepare_pilot(dataset_dir, tokenizer):
    verification = json.loads((dataset_dir / "verification.json").read_text(encoding="utf-8"))
    if verification["dataset_version"] != MATCHED_VERSION or verification["split"] != "train":
        raise ValueError("The smoke test requires the verified matched train pilot.")
    examples = load_verified_examples(dataset_dir, verification, "targeted")
    template = assistant_loss_template(tokenizer.chat_template)
    batches = []
    probe_ids = []
    report = {
        "base_model": BASE_MODEL,
        "base_revision": QWEN_REVISION,
        "dataset_version": MATCHED_VERSION,
        "split": "train",
        "arm": "targeted",
        "dataset_sha256": verification["datasets"]["targeted"]["sha256"],
        "loss_template_sha256": sha256(template.encode("utf-8")).hexdigest(),
        "examples": [],
    }
    for line, (example, pair, expected) in enumerate(
        zip(examples, verification["pairs"], PAIRS, strict=True), start=1,
    ):
        source = pair["targeted"]
        scenario_id = source["scenario_id"]
        if (
            pair["jsonl_line"] != line
            or scenario_id != expected.targeted_id
            or source["split"] != "train"
            or source["corrected_trace"]["grade"]["strict_success"] is not True
        ):
            raise ValueError(f"Pilot line {line} has no matching verified train replay.")

        totals, detail = audit_example(tokenizer, template, example)
        input_ids = [token["token_id"] for token in detail["tokens"]]
        labels = [token["label"] for token in detail["tokens"]]
        batches.append({"input_ids": input_ids, "labels": labels})
        report["examples"].append({"scenario_id": scenario_id, **totals})

        if line == 1:
            first_assistant = next(i for i, m in enumerate(example["messages"]) if m["role"] == "assistant")
            probe_ids = tokenizer.apply_chat_template(
                example["messages"][:first_assistant], tools=example["tools"],
                tokenize=True, add_generation_prompt=True,
            )
            first_label = next(i for i, label in enumerate(labels) if label != IGNORE_LABEL)
            if probe_ids != input_ids[:first_label]:
                raise ValueError("The reload prompt differs from the audited first tool-call prefix.")
            report["probe"] = {
                "scenario_id": scenario_id,
                "prompt_tokens": len(probe_ids),
                "turns": detail["sections"],
            }

    for key in ("total_tokens", "loss_tokens", "ignored_tokens"):
        report[key] = sum(row[key] for row in report["examples"])
    return batches, probe_ids, report


def load_base(compute_dtype):
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=QWEN_REVISION, dtype=compute_dtype, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
    )
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("The base did not load in 4-bit mode.")
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)


def probe_logits(model, probe_ids):
    import torch

    model.eval()
    with torch.inference_mode():
        inputs = torch.tensor([probe_ids], device=model.device)
        logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
    if not torch.isfinite(logits).all():
        raise RuntimeError("The reload probe produced non-finite logits.")
    return logits


def train_adapter(batches, probe_ids, compute_dtype, adapter_dir):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    model = get_peft_model(
        load_base(compute_dtype),
        LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules="all-linear", task_type="CAUSAL_LM"),
        revision=QWEN_REVISION,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not trainable or any(".lora_A." not in name and ".lora_B." not in name for name in trainable):
        raise RuntimeError("The smoke test expects LoRA A and B to be the only trainable weights.")
    initial = {name: param.detach().cpu().clone() for name, param in trainable.items()}
    optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE, weight_decay=0.0)

    model.train()
    steps = []
    for batch in batches:
        tensors = {key: torch.tensor([value], device=model.device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = model(**tensors, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Training produced non-finite loss.")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
        if grad_norm.item() == 0:
            raise RuntimeError("Training produced no adapter gradient.")
        optimizer.step()
        steps.append({"loss": loss.item(), "adapter_grad_norm": grad_norm.item()})
        del loss, tensors

    updated = sum(not torch.equal(param.detach().cpu(), initial[name]) for name, param in trainable.items())
    if not updated:
        raise RuntimeError("The optimizer did not change any adapter weights.")
    report = {
        "rank": RANK,
        "alpha": ALPHA,
        "learning_rate": LEARNING_RATE,
        "optimizer": "AdamW",
        "batch_size": 1,
        "seed": SEED,
        "compute_dtype": str(compute_dtype),
        "trainable_parameters": sum(param.numel() for param in trainable.values()),
        "trainable_projections": sorted({name.split(".lora_")[0].rsplit(".", 1)[-1] for name in trainable}),
        "updated_adapter_tensors": updated,
        "optimizer_steps": steps,
    }
    logits = probe_logits(model, probe_ids)
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    weights = {name: param.detach().cpu().clone() for name, param in state.items()}
    model.save_pretrained(adapter_dir, safe_serialization=True, save_embedding_layers=False)
    return report, logits, weights


def verify_reload(adapter_dir, probe_ids, compute_dtype, before, weights):
    import torch
    from peft import PeftModel, get_peft_model_state_dict

    reloaded = PeftModel.from_pretrained(load_base(compute_dtype), adapter_dir)
    restored = get_peft_model_state_dict(reloaded, save_embedding_layers=False)
    if restored.keys() != weights.keys() or any(
        not torch.equal(param.detach().cpu(), weights[name]) for name, param in restored.items()
    ):
        raise RuntimeError("Reloaded adapter tensors differ from the trained tensors.")

    after = probe_logits(reloaded, probe_ids)
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-4)
    with reloaded.disable_adapter():
        base = probe_logits(reloaded, probe_ids)
    base_delta = (after - base).abs().max().item()
    if base_delta == 0:
        raise RuntimeError("The reloaded adapter had no effect on the probe logits.")
    return {
        "tensors_matched_exactly": len(weights),
        "reload_max_logit_delta": (after - before).abs().max().item(),
        "adapter_vs_base_max_logit_delta": base_delta,
        "adapter_top_token_id": after.argmax().item(),
        "base_top_token_id": base.argmax().item(),
    }


def run_smoke(batches, probe_ids, output_dir, report):
    import torch
    from transformers import set_seed

    if not torch.cuda.is_available():
        raise ValueError("The smoke trainer requires CUDA. Use --check-data for local verification.")
    output_dir.mkdir(parents=True, exist_ok=False)
    adapter_dir = output_dir / "adapter"
    set_seed(SEED)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    started = perf_counter()
    report["training"], logits, weights = train_adapter(batches, probe_ids, compute_dtype, adapter_dir)
    report["training"]["quantization"] = "NF4 with double quantization"
    torch.cuda.empty_cache()
    report["reload"] = verify_reload(adapter_dir, probe_ids, compute_dtype, logits, weights)
    report["gpu"] = torch.cuda.get_device_name(0)
    report["elapsed_seconds"] = round(perf_counter() - started, 2)
    report["versions"] = {
        name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "jinja2")
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-data", action="store_true", help="Verify the pilot and loss labels on CPU.")
    mode.add_argument("--output-dir", type=Path, help="Train and verify the adapter in a new directory.")
    args = parser.parse_args()
    try:
        tokenizer = load_verified_tokenizer(args.tokenizer_dir)
        batches, probe_ids, report = prepare_pilot(args.dataset_dir, tokenizer)
        if args.output_dir is not None:
            run_smoke(batches, probe_ids, args.output_dir, report)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
