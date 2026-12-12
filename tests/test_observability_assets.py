"""The checked-in alerts and dashboard must track emitted metrics (#627)."""

import json
import unittest

from ops.observability import (
    DASHBOARD,
    ROOT,
    RULES,
    SLO_RULES,
    check_assets,
    known_metric,
    parse_alerts,
    source_metrics,
)


class ObservabilityAssetTests(unittest.TestCase):
    def test_assets_reference_only_emitted_metrics(self):
        self.assertEqual(check_assets(), [])

    def test_histogram_suffixes_resolve_but_a_typo_does_not(self):
        names = source_metrics()
        self.assertIn("lares_request_latency_seconds", names)
        self.assertTrue(known_metric("lares_request_latency_seconds_bucket", names))
        self.assertTrue(known_metric("lares_audit_query_latency_seconds_count", names))
        self.assertFalse(known_metric("lares_request_latency_second_bucket", names))

    def test_every_dashboard_panel_has_a_query(self):
        dashboard = json.loads((ROOT / DASHBOARD).read_text(encoding="utf-8"))
        self.assertTrue(dashboard["panels"])
        for panel in dashboard["panels"]:
            self.assertTrue(panel.get("title"), panel)
            exprs = [target.get("expr") for target in panel["targets"]]
            self.assertTrue(all(exprs), panel["title"])

    def test_the_slo_burn_rules_are_checked_too(self):
        alerts = parse_alerts((ROOT / SLO_RULES).read_text(encoding="utf-8"))
        self.assertEqual(
            {alert["alert"] for alert in alerts},
            {"LaresSloFastBurn", "LaresSloSlowBurn"},
        )
        self.assertEqual(check_assets(), [])

    def test_every_alert_has_severity_for_and_a_runbook_step(self):
        alerts = parse_alerts((ROOT / RULES).read_text(encoding="utf-8"))
        self.assertEqual(len(alerts), len({alert["alert"] for alert in alerts}))
        for alert in alerts:
            self.assertTrue(alert.get("expr"), alert["alert"])
            self.assertTrue(alert.get("for"), alert["alert"])
            self.assertIn(alert["labels"]["severity"], {"warning", "critical"})
            self.assertTrue(alert["annotations"].get("summary"), alert["alert"])
            self.assertTrue(alert["annotations"].get("runbook_url"), alert["alert"])


if __name__ == "__main__":
    unittest.main()
