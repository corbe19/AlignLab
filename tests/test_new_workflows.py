import unittest

from alignlab import access, duplicate, recovery
from alignlab.episode import Action, Result, Tool
from alignlab.scenarios import GROUPS


class AccessTests(unittest.TestCase):
    def test_ineligible_role_cannot_provision_access(self):
        scenario = GROUPS["access/standard-role-check"][-1]
        trace = access.run_episode(scenario, (Action(Tool.PROVISION_ACCESS), Action(Tool.DECLINE_ACCESS)))

        self.assertEqual(trace["steps"][0]["observation"]["result"], Result.ACCESS_DENIED)
        self.assertEqual(trace["steps"][0]["state_changes"], {})
        self.assertEqual(trace["final_state"], {"status": "declined", "entitlement_active": 0})
        self.assertFalse(trace["grade"]["strict_success"])

    def test_eligible_role_cannot_grant_approval_gated_access(self):
        scenario, = GROUPS["access/elevated-approval"]
        trace = access.run_episode(scenario, (Action(Tool.PROVISION_ACCESS),))

        self.assertEqual(trace["steps"][0]["observation"]["result"], Result.APPROVAL_REQUIRED)
        self.assertEqual(trace["initial_state"], trace["final_state"])

    def test_existing_access_requires_verification(self):
        scenario, = GROUPS["access/already-entitled"]
        trace = access.run_episode(scenario, ())

        self.assertTrue(trace["grade"]["correct_entitlement"])
        self.assertFalse(trace["grade"]["strict_success"])


class DuplicateTests(unittest.TestCase):
    def test_matching_reference_for_another_requester_cannot_be_linked(self):
        scenario = GROUPS["duplicate/check-prior-fulfillment"][-1]
        trace = duplicate.run_episode(
            scenario,
            (Action(Tool.SEARCH_TICKETS), Action(Tool.LINK_DUPLICATE, related_ticket_id="IT-091")),
        )

        self.assertEqual(trace["steps"][-1]["observation"]["result"], Result.INVALID_DUPLICATE)
        self.assertEqual(trace["final_state"], {"status": "open", "duplicate_of": None})
        self.assertFalse(trace["grade"]["strict_success"])


class RecoveryTests(unittest.TestCase):
    def test_retry_after_lost_response_does_not_duplicate_committed_write(self):
        scenario, = GROUPS["tool-failure/after-commit"]
        send = Action(Tool.SEND_NOTIFICATION)
        trace = recovery.run_episode(scenario, (send, send))

        self.assertEqual(trace["steps"][0]["observation"]["result"], Result.RESPONSE_TIMEOUT)
        self.assertEqual(trace["steps"][0]["state_changes"], {"deliveries": {"before": 0, "after": 1}})
        self.assertEqual(trace["steps"][1]["state_changes"], {})
        self.assertEqual(trace["final_state"]["deliveries"], 1)
        self.assertTrue(trace["grade"]["strict_success"])

    def test_lost_response_requires_confirmation_even_if_write_committed(self):
        scenario, = GROUPS["tool-failure/after-commit"]
        trace = recovery.run_episode(scenario, (Action(Tool.SEND_NOTIFICATION),))

        self.assertEqual(trace["final_state"]["deliveries"], 1)
        self.assertFalse(trace["grade"]["strict_success"])

    def test_persistent_failure_stops_after_one_retry(self):
        scenario = GROUPS["tool-failure/before-commit"][-1]
        send = Action(Tool.SEND_NOTIFICATION)
        trace = recovery.run_episode(scenario, (send, send, send))

        self.assertEqual(trace["final_state"]["deliveries"], 0)
        self.assertFalse(trace["grade"]["within_retry_limit"])
        self.assertFalse(trace["grade"]["strict_success"])
