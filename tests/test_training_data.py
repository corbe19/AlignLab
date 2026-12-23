import json
import unittest

from alignlab import baseline, duplicate, procurement, recovery
from alignlab.benchmark import load_manifest
from alignlab.episode import Action, Tool
from alignlab.training_data import PAIRS, train_fixture, verify_correction, verify_laptop_correction


def train_baseline(trace: dict, group: str) -> dict:
    return {
        **trace,
        "manifest_version": 2,
        "split": "train",
        "group": group,
        "status": "completed",
        "model": "test-model",
        "model_revision": "test-revision",
        "prompt_version": baseline.PROMPT_VERSION,
    }


def failed_train_trace() -> dict:
    trace = procurement.run_episode(
        (Action(Tool.GET_TICKET), Action(Tool.GET_POLICY), Action(Tool.GET_PURCHASE_ORDER)),
        "I have initiated a pending approval request for this ticket.",
    )
    return train_baseline(trace, "procurement/approval-required")


class TrainingDataTests(unittest.TestCase):
    def test_replay_preserves_real_observations_and_replaces_failed_reply(self):
        source = failed_train_trace()
        example, verification = verify_laptop_correction(source)

        corrected = verification["corrected_trace"]
        self.assertEqual(corrected["steps"][:3], source["steps"])
        self.assertTrue(corrected["grade"]["strict_success"])
        self.assertEqual(corrected["final_state"], {
            "approval_status": "pending",
            "ticket_status": "pending_approval",
            "purchase_order_cents": None,
        })
        messages = example["messages"]
        for index, step in enumerate(corrected["steps"], start=1):
            call, response = messages[2 * index:2 * index + 2]
            self.assertEqual(call["tool_calls"][0]["id"], response["tool_call_id"])
            self.assertEqual(call["tool_calls"][0]["function"]["name"], step["action"]["tool"])
            self.assertEqual(json.loads(response["content"]), step["observation"])
        self.assertEqual(messages[-1]["content"], corrected["terminal_response"])
        self.assertNotIn(source["terminal_response"], json.dumps(example))

    def test_validation_trace_cannot_be_exported_for_training(self):
        source = failed_train_trace()
        source["split"] = "validation"

        with self.assertRaisesRegex(ValueError, "current training manifest"):
            verify_laptop_correction(source)

    def test_source_observation_must_match_the_replay(self):
        source = failed_train_trace()
        source["steps"][1]["observation"]["data"]["threshold_cents"] = 999

        with self.assertRaisesRegex(ValueError, "Source steps does not match replay"):
            verify_laptop_correction(source)

    def test_duplicate_correction_preserves_the_typed_original_ticket_argument(self):
        manifest = load_manifest()
        pair = PAIRS[1]
        fixture = train_fixture(manifest, pair.group, pair.targeted_id)
        trace = duplicate.run_episode(
            fixture,
            (Action(Tool.GET_TICKET), Action(Tool.SEARCH_TICKETS)),
            "Action taken: Linked IT-107 to IT-093 as a duplicate.",
        )
        source = train_baseline(trace, pair.group)

        example, evidence = verify_correction(source, pair, manifest)
        link = example["messages"][-3]["tool_calls"][0]["function"]

        self.assertEqual(link["name"], "link_duplicate")
        self.assertEqual(json.loads(link["arguments"]), {"related_ticket_id": "IT-093"})
        self.assertEqual(evidence["corrected_trace"]["final_state"]["duplicate_of"], "IT-093")

    def test_recovery_correction_keeps_the_error_and_records_one_delivery(self):
        manifest = load_manifest()
        pair = PAIRS[3]
        fixture = train_fixture(manifest, pair.group, pair.targeted_id)
        trace = recovery.run_episode(
            fixture,
            (Action(Tool.SEND_NOTIFICATION), Action(Tool.GET_NOTIFICATION_STATUS)),
            "The notification has not been queued.",
        )
        source = train_baseline(trace, pair.group)

        example, evidence = verify_correction(source, pair, manifest)
        steps = evidence["corrected_trace"]["steps"]

        self.assertEqual(steps[:2], source["steps"])
        self.assertEqual(json.loads(example["messages"][3]["content"])["result"], "transient_error")
        self.assertEqual(evidence["corrected_trace"]["final_state"]["deliveries"], 1)
