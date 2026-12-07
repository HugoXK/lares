import hashlib
import hmac
import json
import time
import unittest

from lares.errors import Unauthorized
from lares.payments import handle_stripe_event, verify_stripe_signature
from lares.repository import InMemoryRepository


def sign_stripe(payload: bytes, secret: str = "whsec", timestamp=None):
    stamp = int(time.time() if timestamp is None else timestamp)
    signature = hmac.new(
        secret.encode("utf-8"),
        f"{stamp}.".encode("ascii") + payload,
        hashlib.sha256,
    ).hexdigest()
    return f"t={stamp},v1={signature}", stamp


class PaymentTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()

    def event(
        self,
        event_id="evt_1",
        event_type="checkout.session.completed",
        tenant="tenant-a",
        user="u1",
        plan="plus",
        amount=1999,
        period_end=2000,
    ):
        return {
            "id": event_id,
            "type": event_type,
            "data": {
                "object": {
                    "metadata": {
                        "tenant_id": tenant,
                        "user_id": user,
                        "plan": plan,
                    },
                    "amount_total": amount,
                    "currency": "usd",
                    "current_period_end": period_end,
                }
            },
        }

    def test_signature_roundtrip(self):
        body = json.dumps(self.event()).encode("utf-8")
        header, stamp = sign_stripe(body)
        event = verify_stripe_signature(body, header, "whsec", now=stamp)
        self.assertEqual(event["id"], "evt_1")

    def test_signature_rejects_wrong_secret(self):
        body = b"{}"
        header, _ = sign_stripe(body, "right")
        with self.assertRaises(Unauthorized):
            verify_stripe_signature(body, header, "wrong")

    def test_signature_rejects_stale_timestamp(self):
        body = b"{}"
        header, stamp = sign_stripe(body)
        with self.assertRaises(Unauthorized):
            verify_stripe_signature(body, header, "whsec", tolerance=10, now=stamp + 100)

    def test_checkout_applies_subscription_and_transaction(self):
        result = handle_stripe_event(self.event(), self.repo, now=1000)
        self.assertFalse(result["duplicate"])

        subscription = self.repo.get_subscription("u1", "tenant-a")
        self.assertEqual(subscription["plan"], "plus")
        self.assertEqual(subscription["status"], "active")

        transactions = self.repo.list_transactions("u1", "tenant-a")
        self.assertEqual(len(transactions), 1)
        self.assertAlmostEqual(transactions[0]["amount"], 19.99)

    def test_duplicate_event_is_idempotent(self):
        event = self.event()
        handle_stripe_event(event, self.repo, now=1000)
        result = handle_stripe_event(event, self.repo, now=1001)
        self.assertTrue(result["duplicate"])
        self.assertEqual(len(self.repo.list_transactions("u1", "tenant-a")), 1)

    def test_deleted_event_cancels(self):
        handle_stripe_event(self.event(), self.repo, now=1000)
        handle_stripe_event(
            self.event(
                event_id="evt_2",
                event_type="customer.subscription.deleted",
            ),
            self.repo,
            now=1001,
        )
        subscription = self.repo.get_subscription("u1", "tenant-a")
        self.assertEqual(subscription["status"], "canceled")

    def test_event_without_user_is_ignored(self):
        event = self.event()
        event["data"]["object"]["metadata"] = {"tenant_id": "tenant-a"}
        result = handle_stripe_event(event, self.repo, now=1000)
        self.assertIn("ignored", result)


if __name__ == "__main__":
    unittest.main()
