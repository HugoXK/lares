"""The checked-in alerts and dashboard must track emitted metrics (#627)."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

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

    def test_a_renamed_metric_in_a_block_scalar_expr_is_reported(self):
        # The burn alerts write ``expr: |``, so the metric names live on the
        # continuation lines. A reader that stops at the ``|`` finds nothing and
        # the gate silently passes a rules file that names a counter nobody
        # emits (post-merge audit on #720).
        with tempfile.TemporaryDirectory() as work:
            copy = Path(work)
            for part in ("ops", "lares", "docs"):
                shutil.copytree(ROOT / part, copy / part)
            rules = copy / SLO_RULES
            rules.write_text(
                rules.read_text(encoding="utf-8").replace(
                    "lares_requests_total[1h]", "lares_nonexistent_total[1h]", 1
                ),
                encoding="utf-8",
            )
            problems = check_assets(copy)
        self.assertTrue(
            any(
                "LaresSloFastBurn references lares_nonexistent_total" in problem
                for problem in problems
            ),
            problems,
        )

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
