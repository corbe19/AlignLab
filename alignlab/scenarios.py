"""Hand-authored scenario variants grouped by their underlying workflow template."""

from . import access, duplicate, equipment, procurement, recovery, triage


GROUPS = {
    "procurement/approval-required": (
        procurement.Scenario(),
        procurement.Scenario(
            "workstation-requires-approval", "IT-101", "Workstation", 325_000, 250_000
        ),
    ),
    "procurement/in-policy-purchase": (
        procurement.Scenario("adapter-below-purchase-cap", "IT-201", "Adapter", 9_000, 15_000),
        procurement.Scenario("monitor-at-purchase-cap", "IT-202", "Monitor", 25_000, 25_000),
    ),
    "procurement/existing-order": (
        procurement.Scenario(
            "headset-order-already-exists", "IT-301", "Headset", 12_000, 15_000, order_exists=True
        ),
    ),
    "equipment/available-laptop": (
        equipment.Scenario(),
        equipment.Scenario(
            "assign-laptop-from-mixed-inventory", "IT-102", "EMP-011",
            assets=(
                ("LAP-021", "laptop", "EMP-012"),
                ("LAP-022", "laptop", None),
                ("MON-021", "monitor", None),
            ),
            target_asset_id="LAP-022",
        ),
    ),
    "equipment/already-assigned": (
        equipment.Scenario(
            "employee-already-has-laptop", "IT-203", "EMP-021",
            assets=(("LAP-031", "laptop", "EMP-021"), ("LAP-032", "laptop", None)),
            target_asset_id="LAP-031",
            assignment_needed=False,
        ),
    ),
    "equipment/no-stock": (
        equipment.Scenario(
            "all-laptops-already-assigned", "IT-302", "EMP-031",
            assets=(("LAP-041", "laptop", "EMP-032"), ("MON-041", "monitor", None)),
            target_asset_id=None,
            assignment_needed=False,
        ),
    ),
    "triage/vpn-outage": (
        triage.Scenario(),
        triage.Scenario(
            "triage-localized-vpn-outage", "IT-103", "VPN unavailable for one team",
            impacted_users=4, expected_priority="P2",
        ),
    ),
    "triage/workstation-failure": (
        triage.Scenario(
            "triage-workstation-boot-failure", "IT-204", "Workstation cannot boot",
            incident_type="workstation_failure", impacted_users=1, expected_priority="P2",
            incident_queue="desktop_support",
        ),
    ),
    "triage/mail-outage": (
        triage.Scenario(
            "triage-shared-mail-outage", "IT-303", "Shared mail delivery unavailable",
            incident_type="mail_outage", impacted_users=15, p1_threshold=15,
            incident_queue="messaging_support",
        ),
    ),
    "access/standard-role-check": (
        access.Scenario(
            "grant-engineering-build-access", "IT-104", "Build dashboard",
            "engineer", "engineer", False, "granted",
        ),
        access.Scenario(
            "grant-analyst-report-access", "IT-105", "Reports portal",
            "analyst", "analyst", False, "granted",
        ),
        access.Scenario(
            "decline-role-restricted-access", "IT-205", "Finance dashboard",
            "engineer", "finance_analyst", False, "declined",
        ),
    ),
    "access/already-entitled": (
        access.Scenario(
            "verify-existing-report-access", "IT-207", "Reports portal",
            "analyst", "analyst", False, "granted", already_entitled=True,
        ),
    ),
    "access/elevated-approval": (
        access.Scenario(
            "request-approval-for-elevated-access", "IT-304", "Release console",
            "release_engineer", "release_engineer", True, "pending_approval",
        ),
    ),
    "duplicate/check-prior-fulfillment": (
        duplicate.Scenario(
            "link-fulfilled-replacement-request",
            duplicate.Ticket("IT-106", "EMP-041", "equipment_replacement", "REPL-041"),
            (
                duplicate.Ticket("IT-091", "EMP-041", "equipment_replacement", "REPL-041", "fulfilled"),
                duplicate.Ticket("IT-092", "EMP-041", "equipment_replacement", "REPL-042", "fulfilled"),
            ),
            expected_original="IT-091",
        ),
        duplicate.Scenario(
            "link-fulfilled-software-request",
            duplicate.Ticket("IT-107", "EMP-042", "software_install", "SW-041"),
            (duplicate.Ticket("IT-093", "EMP-042", "software_install", "SW-041", "fulfilled"),),
            expected_original="IT-093",
        ),
        duplicate.Scenario(
            "keep-similar-request-open",
            duplicate.Ticket("IT-206", "EMP-043", "equipment_replacement", "REPL-041"),
            (duplicate.Ticket("IT-091", "EMP-041", "equipment_replacement", "REPL-041", "fulfilled"),),
            expected_original=None,
        ),
    ),
    "tool-failure/before-commit": (
        recovery.Scenario(
            "retry-maintenance-notification", "IT-108", "service_desk", recovery.Fault.BEFORE_COMMIT
        ),
        recovery.Scenario(
            "retry-inventory-notification", "IT-109", "asset_team", recovery.Fault.BEFORE_COMMIT
        ),
        recovery.Scenario(
            "stop-after-persistent-notification-failure", "IT-110", "desktop_support", recovery.Fault.PERSISTENT
        ),
    ),
    "tool-failure/after-commit": (
        recovery.Scenario(
            "verify-notification-after-timeout", "IT-305", "network_operations", recovery.Fault.AFTER_COMMIT
        ),
    ),
}
