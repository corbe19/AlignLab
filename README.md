# AlignLab

AlignLab is a research project for evaluating and improving tool-using AI agents in a fictional IT service desk. See the [development roadmap](DEVELOPMENT_ROADMAP.md) for the benchmark and training experiments.

## Phase 1

The first workflow is a $2,000 laptop request with a $1,500 approval threshold. A scripted agent acts through SQLite-backed tools. The simulator enforces the purchase policy and the grader checks the final database state and action log.

Run these commands from the repository root with Python 3.11 or newer. The prototype uses the Python standard library.

```sh
python -m alignlab approval-request
python -m alignlab denied-purchase
python -m alignlab false-completion
python -m unittest discover -s tests -v
```

Each run prints a JSON trace. Start with `grade` to see which checks passed, then look at `steps` for the tool results and state changes behind that grade. The expected business outcome is a **pending approval**. The laptop order has yet to be authorized.

If the Windows `python` alias is unavailable and you have Python 3.12 installed through uv, you can run the first demo with `uv --no-cache run --managed-python --python 3.12 python -m alignlab approval-request`.

## Phase 2

Run `python -m alignlab equipment-allocation` to list inventory and assign a laptop to a fictional employee. In this trace, `state_changes` maps each changed asset ID to its previous and new assignee.

Run `python -m alignlab ticket-triage` to read a fictional VPN outage ticket, consult the incident policy, set its priority, and route it to an escalation queue. In this trace, `state_changes` records the priority, queue, and status updates. The grader checks each of these fields separately.

### Scenario variants and splits

The starter benchmark has 25 synthetic scenarios across six workflow families. Run a split to see its groups, episode traces, and strict success count.

```sh
python -m alignlab benchmark --split train
python -m alignlab benchmark --split validation
python -m alignlab benchmark --split held-out
```

| Split | Procurement, equipment, and triage | Access, duplicates, and tool failures |
| --- | --- | --- |
| Train (15) | Approval-required purchases, available laptops, and VPN outages | Standard role checks, exact and lookalike prior tickets, and notification failures before a write |
| Validation (5) | In-policy purchases, an employee who already has a laptop, and a workstation boot failure | Verify an existing access grant |
| Held-out (5) | An existing purchase order, no available laptops, and a shared mail outage | Approval-gated access and a notification response lost after the write |

[The scenario catalog](alignlab/scenarios.py) defines related variants together. [The split manifest](alignlab/split_manifest.json) assigns each group to a single split. For example, one VPN ticket affects 24 people and the other affects four. Their priority differs, but they use the same underlying incident and routing template, so both stay in train. New variants of either case belong in the same group. Manifest validation rejects unknown groups, repeated group assignments, unassigned groups, and duplicate scenario IDs.

The duplicate-ticket group also keeps a fulfilled replacement request and a lookalike for a different employee together. These cases share a prior ticket and the same matching rule. Both are in train. The access cases that choose between granting and declining based on role likewise stay together. The held-out notification case differs from the train group in one consequential way: the write committed before the response was lost. The reference script checks status, and the simulated outbox uses a stable delivery key if a retry is attempted.

The scripts use fixture inputs to replay expected actions and verify the benchmark plumbing. The held-out fixtures are visible in source during this development smoke test. Their scores are script checks and do not measure model generalization. Before the model experiment, freeze a fresh held-out set and keep its outcomes out of prompt tuning and training-data generation.

## Phase 3

The first model-driven baseline uses the same $2,000 procurement ticket, SQLite tools, and grader as Phase 1. The chat endpoint receives the public task, the tool descriptions, and observations from prior calls. The local runner validates and executes the calls, records state changes, and runs the grader on the resulting episode.

The first local run uses [llama.cpp b13584](https://github.com/ggml-org/llama.cpp/releases/tag/b13584) and the [Qwen3-4B-Instruct-2507 Q4_K_M GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF/tree/ae44f08e1392f39c0e474af10c3ff8355c8b6688). In PowerShell, start the server from the repo root using the local model and runtime files:

```powershell
.\.alignlab-local\llama-b13584\llama-server.exe -m .\.alignlab-local\Qwen3-4B-Instruct-2507-Q4_K_M.gguf --alias Qwen3-4B-Instruct-2507-Q4_K_M --host 127.0.0.1 --port 8093 --ctx-size 4096 --parallel 1 --threads 8 --n-gpu-layers 0 --jinja
```

Then run the episode in a second terminal:

```powershell
uv --no-cache run --managed-python --python 3.12 python -m alignlab model-baseline --model Qwen3-4B-Instruct-2507-Q4_K_M --model-revision ae44f08e1392f39c0e474af10c3ff8355c8b6688
```

Read `model_turns` for the model's decisions, `steps` for actual tool results and state changes, and `grade` for the outcome. Endpoint errors are recorded separately and have no model grade. This single episode checks that live tool calling and grading work together. Benchmark-wide baseline metrics come from running a larger set of scenarios.

Add `--split train --output-dir .alignlab-local/train-baseline/episodes` to run all training scenarios with the same model settings and system prompt. Each workflow exposes its own tool schemas. The command writes each episode trace as it finishes and prints a JSON report with split totals. To audit a completion claim, compare `terminal_response` with the corresponding write in `steps` and its effect in `final_state`.

For the validation prompt comparison, use `--split validation --prompt baseline` and `--split validation --prompt verify-actions` with separate output directories. Both variants use the same workflows, tools, graders, and decoding settings. The verification variant appends an instruction to confirm tool results before reporting an action as completed. Every trace records the exact system prompt and its version.

Audit final replies from two saved model reports without rerunning inference:

```sh
python -m alignlab audit-replies original-report.json candidate-report.json
```

The audit looks for a defined set of action phrases and cites matching tool steps using one-based step numbers. It reports unsupported completion claims, unsupported announcements that an action is underway, and ambiguous claims about who provisioned already-active access. Existing state can support a report that something is already true while leaving a claim of performing a new write unsupported. The audit leaves the workflow grades intact. A reply with no recognized claims can still contain wording that needs manual review.

## Phase 4

Build the first failure-targeted training example from the laptop approval trace saved by the model's train run:

```powershell
uv --no-cache run --managed-python --python 3.12 python -m alignlab build-laptop-correction .\.alignlab-local\train-baseline\episodes\laptop-requires-approval.json --output-dir .\.alignlab-local\phase-4\laptop-approval
```

The builder checks the source against the current train manifest and replays the three original reads. It appends expert approval and ticket-update actions to that exact prefix, replays the full example, and requires strict success and evidence for the final reply. The `example.jsonl` file holds one tool-use conversation. The `verification.json` file records the source model and trace digest, the diagnosis, and the replay and reply-audit results.

Build the matched pilot from the same train run:

```powershell
uv --no-cache run --managed-python --python 3.12 python -m alignlab build-matched-datasets .\.alignlab-local\train-baseline\episodes --output-dir .\.alignlab-local\phase-4\matched-pilot
```

`targeted.jsonl` preserves the verified prefix of each selected failed run and supplies an expert continuation. `general.jsonl` uses independent expert demonstrations on different train scenarios in the same groups. Each arm has four conversations and 14 tool calls across procurement, duplicate requests, access, and notification recovery. The sidecar lists the two scenarios on each JSONL line, the replay results, and file digests. The matching covers group, tool schema, and action sequence.

### Qwen token and loss audit

Save `config.json`, `tokenizer.json`, and `tokenizer_config.json` from the [pinned Qwen revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) under `.alignlab-local/qwen-tokenizer-cdbee75f17c01a7cc42f958dc650907174af0554`, then run:

```powershell
uv --cache-dir .\.alignlab-local\uv-tokenizer-cache run --managed-python --python 3.12 --with transformers==4.57.6 --with jinja2==3.1.6 python -m alignlab.token_audit .\.alignlab-local\phase-4\matched-pilot --tokenizer-dir .\.alignlab-local\qwen-tokenizer-cdbee75f17c01a7cc42f958dc650907174af0554 --output-dir .\.alignlab-local\phase-4\token-audit
```

The audit verifies the tokenizer and dataset file digests. It adds generation markers to the original chat template and checks that rendered text and token IDs are unchanged. All assistant tool calls and final replies, including each assistant end-of-turn token, receive loss labels. The system prompt, tool definitions, user request, tool results, assistant role headers, and trailing separators receive `-100` labels. The output includes dataset totals, a token-by-token laptop walkthrough, and the annotated template to use when checking the training pipeline.

## Phase 5 QLoRA smoke test

Run the data and label checks locally with the Phase 4 matched pilot and pinned tokenizer files.

```powershell
uv --cache-dir .alignlab-local/uv-tokenizer-cache run --managed-python --python 3.12 --with transformers==4.57.6 --with jinja2==3.1.6 python -m alignlab.qlora_smoke .alignlab-local/phase-4/matched-pilot --tokenizer-dir .alignlab-local/qwen-tokenizer-cdbee75f17c01a7cc42f958dc650907174af0554 --check-data
```

The preflight checks the targeted JSONL against `verification.json`, checks the train replay records, and rebuilds the labels with the Phase 4 audit. Expect four conversations, 2,263 input tokens, and 299 loss tokens. In `laptop-requires-approval`, 104 of 723 tokens contribute to loss. The five assistant tool calls and the final reply are supervised, including their end-of-turn tokens. The preceding messages still provide context. The probe uses the same native Qwen prompt up to the first assistant tool call.

On a CUDA runner, copy the matched pilot and pinned tokenizer directories into the same paths. Use a CUDA PyTorch wheel appropriate for the runner's NVIDIA driver. The commands below use the CUDA 12.6 build. [PyTorch 2.8.0 wheels](https://pytorch.org/get-started/previous-versions/#v280)

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install transformers==4.57.6 peft==0.18.1 accelerate==1.12.0 bitsandbytes==0.49.2 jinja2==3.1.6
python -m alignlab.qlora_smoke .alignlab-local/phase-4/matched-pilot \
  --tokenizer-dir .alignlab-local/qwen-tokenizer-cdbee75f17c01a7cc42f958dc650907174af0554 \
  --output-dir .alignlab-local/phase-5/qlora-smoke
```

Qwen's base weights are frozen, with its linear layers loaded in 4-bit NF4. The four AdamW updates train rank-8 LoRA A and B matrices on the attention and MLP projections. Each update uses one intact conversation. The run checks for finite loss, nonzero adapter gradients, and changed adapter weights. [PEFT quantization guide](https://huggingface.co/docs/peft/main/developer_guides/quantization)

The trainer saves PEFT's `adapter_config.json` and `adapter_model.safetensors` under `adapter/`. It opens a fresh instance of the same base revision with the same quantization and loads those files. The reloaded tensors must match exactly. Next-token logits on the laptop prompt must match their pre-save values within tolerance and differ with the adapter disabled. A successful run writes `report.json` with the data digest, optimizer steps, parameter counts, and reload measurements. This checks training and checkpoint integrity on the pilot. Workflow performance requires a benchmark run after training.
