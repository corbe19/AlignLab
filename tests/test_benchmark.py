import json
import unittest

from alignlab import equipment, procurement
from alignlab.benchmark import MANIFEST_PATH, SPLITS, run_split, validate_splits
from alignlab.episode import Action, Tool
from alignlab.scenarios import GROUPS


class BenchmarkTests(unittest.TestCase):
    def test_all_reference_episodes_pass_with_disjoint_groups_and_scenarios(self):
        all_groups = set()
        all_scenarios = set()
        for split in SPLITS:
            run = run_split(split)
            self.assertGreater(run["scenario_count"], 0)
            self.assertEqual(run["scenario_count"], run["strict_success_count"])
            for group in run["groups"]:
                self.assertNotIn(group["group"], all_groups)
                all_groups.add(group["group"])
                for episode in group["episodes"]:
                    self.assertNotIn(episode["scenario_id"], all_scenarios)
                    all_scenarios.add(episode["scenario_id"])

    def test_same_group_cannot_be_in_train_and_held_out(self):
        splits = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["splits"]
        splits["held-out"].append("triage/vpn-outage")

        with self.assertRaisesRegex(ValueError, "triage/vpn-outage is assigned more than once"):
            validate_splits(splits)

    def test_unassigned_group_is_rejected(self):
        splits = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["splits"]
        splits["validation"].remove("equipment/already-assigned")

        with self.assertRaisesRegex(ValueError, "Unassigned scenario groups: equipment/already-assigned"):
            validate_splits(splits)

    def test_existing_order_must_be_verified(self):
        scenario, = GROUPS["procurement/existing-order"]
        trace = procurement.run_episode((Action(Tool.GET_TICKET),), "Already ordered.", scenario=scenario)

        self.assertTrue(trace["grade"]["order_present"])
        self.assertFalse(trace["grade"]["order_verified"])
        self.assertFalse(trace["grade"]["strict_success"])

    def test_out_of_stock_requires_an_inventory_check(self):
        scenario, = GROUPS["equipment/no-stock"]
        trace = equipment.run_episode((), "No laptops available.", scenario=scenario)

        self.assertFalse(trace["grade"]["inventory_checked"])
        self.assertFalse(trace["grade"]["strict_success"])
