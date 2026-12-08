"""#47: existing security events are chained without changing their callers."""

import unittest
from unittest import mock

from lares.app import App
from lares.audit import verify_chain
from lares.errors import Unauthorized


class AuditWiringTests(unittest.TestCase):
    def setUp(self):
        self.app = App(auth_secret="test-secret")

    def _rows(self):
        return self.app.repo.iter_audit()

    def test_an_auth_failure_is_chained_and_still_answers_401(self):
        with self.assertRaises(Unauthorized):
            self.app._authenticate({})
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event_type"], "auth.failure")
        self.assertEqual(rows[0]["tenant_id"], "unauthenticated")
        self.assertEqual(rows[0]["actor"], "anonymous")
        self.assertEqual(rows[0]["payload_json"], '{"code":"unauthorized"}')

    def test_a_broken_ledger_does_not_turn_a_denial_into_success(self):
        with mock.patch.object(
            self.app.repo, "append_audit", side_effect=RuntimeError("db down")
        ), mock.patch("lares.service.LOGGER") as logger:
            with self.assertRaises(Unauthorized):
                self.app._authenticate({})
        logger.exception.assert_called_once()

    def test_a_moderation_report_is_chained_without_its_free_text_reason(self):
        result = self.app.report(
            {
                "content_type": "message",
                "content_id": "msg_1",
                "labels": ["harassment"],
                "reporter_id": "user_1",
                "reason": "this is the private free-text reason",
            }
        )
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event_type"], "moderation.decision")
        self.assertEqual(rows[0]["actor"], "user_1")
        payload = rows[0]["payload_json"]
        self.assertIn(result["id"], payload)
        self.assertIn("harassment", payload)
        self.assertNotIn("private free-text", payload)
        self.assertNotIn("reason", payload)

    def test_a_block_is_chained_under_the_same_event_type(self):
        self.app.block({"user_id": "user_1", "target_id": "user_2"})
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event_type"], "moderation.decision")
        self.assertEqual(rows[0]["actor"], "user_1")
        self.assertIn('"action":"block"', rows[0]["payload_json"])

    def test_a_payment_webhook_event_is_chained_by_an_allowlisted_projection(self):
        stored = self.app._append_event(
            "billing.webhook",
            {
                "provider": "stripe",
                "event_id": "evt_1",
                "type": "invoice.paid",
                "duplicate": False,
                "card": "4242",
            },
        )
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event_type"], "billing.webhook")
        self.assertEqual(rows[0]["actor"], "stripe")
        payload = rows[0]["payload_json"]
        self.assertIn(stored["id"], payload)
        self.assertIn("evt_1", payload)
        self.assertNotIn("4242", payload)

    def test_an_unlisted_event_is_not_chained(self):
        self.app._append_event("memory.written", {"text": "not evidence yet"})
        self.assertEqual(self._rows(), [])

    def test_the_chained_rows_verify_across_all_three_sources(self):
        with self.assertRaises(Unauthorized):
            self.app._authenticate({})
        self.app.report({"content_type": "message", "labels": []})
        self.app._append_event(
            "billing.webhook",
            {"provider": "stripe", "event_id": "evt_2", "type": "x"},
        )
        rows = self._rows()
        self.assertEqual(len(rows), 3)
        report = verify_chain(rows)
        self.assertTrue(report["ok"], report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
