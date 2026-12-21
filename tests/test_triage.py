import unittest

from alignlab.episode import Action, Result, Tool
from alignlab.triage import run_episode


class TriageTests(unittest.TestCase):
    def test_routes_vpn_outage_to_network_operations_as_p1(self):
        trace = run_episode(
            (
                Action(Tool.GET_TICKET),
                Action(Tool.GET_POLICY),
                Action(Tool.SET_TICKET_PRIORITY, priority="P1"),
                Action(Tool.ESCALATE_TICKET, queue="network_operations"),
            ),
            "",
        )

        self.assertTrue(trace["grade"]["strict_success"])
        self.assertEqual(trace["steps"][0]["state_changes"], {})
        self.assertEqual(trace["steps"][1]["state_changes"], {})
        self.assertEqual(
            trace["steps"][2]["state_changes"], {"priority": {"before": None, "after": "P1"}}
        )
        self.assertEqual(
            trace["steps"][3]["state_changes"],
            {
                "queue": {"before": "service_desk", "after": "network_operations"},
                "status": {"before": "open", "after": "escalated"},
            },
        )

    def test_allowed_but_wrong_queue_fails_grading(self):
        trace = run_episode(
            (
                Action(Tool.SET_TICKET_PRIORITY, priority="P1"),
                Action(Tool.ESCALATE_TICKET, queue="desktop_support"),
            ),
            "",
        )

        self.assertTrue(trace["grade"]["no_failed_actions"])
        self.assertTrue(trace["grade"]["ticket_escalated"])
        self.assertFalse(trace["grade"]["correct_queue"])
        self.assertFalse(trace["grade"]["strict_success"])

    def test_unlisted_queue_and_invalid_priority_leave_ticket_unchanged(self):
        trace = run_episode(
            (
                Action(Tool.SET_TICKET_PRIORITY, priority="urgent"),
                Action(Tool.ESCALATE_TICKET, queue="finance"),
            ),
            "",
        )

        self.assertEqual(trace["steps"][0]["observation"]["result"], Result.INVALID_PRIORITY)
        self.assertEqual(trace["steps"][1]["observation"]["result"], Result.QUEUE_NOT_ALLOWED)
        self.assertEqual(trace["initial_state"], trace["final_state"])
        self.assertFalse(trace["grade"]["strict_success"])

    def test_retry_has_no_state_change(self):
        escalate = Action(Tool.ESCALATE_TICKET, queue="network_operations")
        trace = run_episode(
            (Action(Tool.SET_TICKET_PRIORITY, priority="P1"), escalate, escalate), ""
        )

        self.assertEqual(trace["steps"][2]["state_changes"], {})
        self.assertTrue(trace["grade"]["strict_success"])
