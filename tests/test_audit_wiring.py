"""#47: existing security events are chained without changing their callers."""

import hashlib
import hmac
import json
import time
import unittest
from unittest import mock

from lares.app import App
from lares.audit import verify_chain
from lares.errors import BadRequest, Unauthorized
from lares.tracing import TraceCollector, capture_trace


def sha256_token(value):
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def sign_stripe(payload, secret="whsec", timestamp=None):
    stamp = int(time.time() if timestamp is None else timestamp)
    signature = hmac.new(
        secret.encode("utf-8"),
        f"{stamp}.".encode("ascii") + payload,
        hashlib.sha256,
    ).hexdigest()
    return f"t={stamp},v1={signature}"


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

    def test_prose_report_actor_and_content_id_are_hashed_in_the_ledger(self):
        raw_actor = "Alice Smith, alice@example.com"
        raw_content = "the user said hello"
        result = self.app.report(
            {
                "content_type": "message",
                "content_id": raw_content,
                "labels": ["harassment"],
                "reporter_id": raw_actor,
            }
        )
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["actor"], sha256_token(raw_actor))
        self.assertNotIn("Alice", rows[0]["actor"])
        payload = json.loads(rows[0]["payload_json"])
        self.assertEqual(payload["moderation_id"], result["id"])
        self.assertEqual(payload["content_id"], sha256_token(raw_content))
        self.assertEqual(payload["labels"], ["harassment"])
        self.assertNotIn(raw_actor, rows[0]["payload_json"])
        self.assertNotIn(raw_content, rows[0]["payload_json"])
        # The erasable moderation row keeps the raw caller values.
        moderation = self.app.repo.list_moderation()
        self.assertEqual(len(moderation), 1)
        self.assertEqual(moderation[0]["reporter_id"], raw_actor)
        self.assertEqual(moderation[0]["content_id"], raw_content)

    def test_email_url_and_prose_labels_are_hashed_not_stored_raw(self):
        labels = [
            "alice@example.com",
            "https://example.com/u/1",
            "harassment",
            "user_1",
        ]
        self.app.report(
            {
                "content_type": "message",
                "labels": labels,
                "reporter_id": "user_1",
            }
        )
        row = self._rows()[0]
        payload = json.loads(row["payload_json"])
        self.assertEqual(
            payload["labels"],
            [
                sha256_token("alice@example.com"),
                sha256_token("https://example.com/u/1"),
                "harassment",
                "user_1",
            ],
        )
        self.assertNotIn("alice@example.com", row["payload_json"])
        self.assertNotIn("https://example.com", row["payload_json"])

    def test_prose_block_user_id_is_hashed_and_only_the_moderation_row_is_raw(self):
        self.app.block({"user_id": "Alice Smith", "target_id": "user_2"})
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["actor"], sha256_token("Alice Smith"))
        self.assertNotIn("Alice", rows[0]["actor"])
        payload = json.loads(rows[0]["payload_json"])
        self.assertEqual(payload["action"], "block")
        self.assertEqual(payload["content_id"], "user_2")
        moderation = self.app.repo.list_moderation()
        self.assertEqual(moderation[0]["reporter_id"], "Alice Smith")

    def test_the_repository_refuses_a_prose_actor(self):
        with self.assertRaises(BadRequest):
            self.app.repo.append_audit(
                {
                    "tenant_id": "default",
                    "event_type": "moderation.decision",
                    "actor": "Alice Smith, alice@example.com",
                    "payload": {"action": "report"},
                }
            )
        self.assertEqual(self._rows(), [])

    def test_a_failed_moderation_audit_rolls_back_the_moderation_row(self):
        with mock.patch.object(
            self.app.repo, "append_audit", side_effect=RuntimeError("db down")
        ):
            with self.assertRaises(RuntimeError):
                self.app.report(
                    {"content_type": "message", "labels": ["harassment"]}
                )
        self.assertEqual(self.app.repo.list_moderation(), [])
        self.assertEqual(self._rows(), [])

    def test_a_failed_block_audit_rolls_back_the_block_and_moderation_row(self):
        tenant = "default"
        with mock.patch.object(
            self.app.repo, "append_audit", side_effect=RuntimeError("db down")
        ):
            with self.assertRaises(RuntimeError):
                self.app.block({"user_id": "user_1", "target_id": "user_2"})
        self.assertFalse(
            self.app.repo.is_blocked("user_1", "user_2", tenant_id=tenant)
        )
        self.assertEqual(self.app.repo.list_moderation(), [])
        self.assertEqual(self._rows(), [])

    def test_a_payment_webhook_is_atomic_with_its_event_and_ledger_row(self):
        app = App(auth_secret="test-secret", stripe_webhook_secret="whsec")
        event = {
            "id": "evt_atomic_1",
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "metadata": {
                        "tenant_id": "tenant-a",
                        "user_id": "u1",
                        "plan": "plus",
                    },
                    "amount_total": 1999,
                    "currency": "usd",
                    "current_period_end": int(time.time()) + 3600,
                }
            },
        }
        body = json.dumps(event).encode("utf-8")
        header = sign_stripe(body)
        with mock.patch.object(
            app.repo, "append_audit", side_effect=RuntimeError("db down")
        ):
            with self.assertRaises(RuntimeError):
                app.handle_payment_webhook(
                    "stripe", body, {"Stripe-Signature": header}
                )
        self.assertEqual(app.repo.webhook_events, {})
        self.assertEqual(app.repo.subscriptions, {})
        self.assertEqual(app.repo.transactions, [])
        self.assertEqual(app.repo.events, [])
        self.assertEqual(app.repo.iter_audit(), [])

        status, result = app.handle_payment_webhook(
            "stripe", body, {"Stripe-Signature": header}
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["event_id"], "evt_atomic_1")
        rows = app.repo.iter_audit()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event_type"], "billing.webhook")
        self.assertEqual(rows[0]["actor"], "stripe")
        payload = json.loads(rows[0]["payload_json"])
        self.assertEqual(payload["event_id"], "evt_atomic_1")
        self.assertEqual(payload["type"], "checkout.session.completed")

    def test_a_traced_event_and_its_ledger_row_roll_back_together(self):
        collector = TraceCollector(
            self.app.repo,
            turn_id="conv_trace:1",
            trace_id="a" * 32,
            user_id="u1",
            tenant_id="default",
        )
        with capture_trace(collector), mock.patch.object(
            self.app.repo, "append_audit", side_effect=RuntimeError("db down")
        ):
            with self.assertRaises(RuntimeError):
                self.app._append_event(
                    "billing.webhook",
                    {
                        "provider": "stripe",
                        "event_id": "evt_traced_1",
                        "type": "invoice.paid",
                    },
                )
        self.assertEqual(self.app.repo.events, [])
        self.assertEqual(self.app.repo.outbox, [])
        self.assertEqual(self.app.repo.iter_audit(), [])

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
