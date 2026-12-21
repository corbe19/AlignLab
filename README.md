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
