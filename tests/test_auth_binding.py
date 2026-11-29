import time
import unittest

from lares.app import App

STATIC = {"Authorization": "Bearer dev"}


class AuthBindingTests(unittest.TestCase):
    """Session issuance is bound to the calling principal (issue #19)."""

    def setUp(self):
        self.app = App(token="dev", auth_secret="secret")

    def _mint(self, body, headers=None):
        return self.app.dispatch("POST", "/v1/auth/session", body, headers or {})

    def _static_session(self, user_id, tenant_id="default", roles=("member",)):
        status, payload = self._mint(
            {"user_id": user_id, "tenant_id": tenant_id, "roles": list(roles)},
            STATIC,
        )
        self.assertEqual(status, 201, payload)
        return {"Authorization": f"Bearer {payload['token']}"}

    def _issued(self, headers=STATIC):
        status, events = self.app.dispatch("GET", "/v1/events", headers=headers)
        self.assertEqual(status, 200)
        return [e for e in events["items"] if e["type"] == "auth.session.issued"]

    def test_anonymous_is_limited_to_default_and_anonymous(self):
        for body in (
            {"user_id": "victim", "tenant_id": "tenant-b"},
            {"user_id": "victim"},
            {"tenant_id": "tenant-b"},
            {"user_id": "anonymous", "roles": ["admin"]},
        ):
            status, payload = self._mint(body)
            self.assertEqual(status, 403, (body, payload))
            self.assertNotIn("token", payload)

        for body in ({}, {"user_id": "anonymous"}):
            status, payload = self._mint(body)
            self.assertEqual(status, 201, (body, payload))
            headers = {"Authorization": f"Bearer {payload['token']}"}
            status, principal = self.app.dispatch(
                "GET", "/v1/auth/me", headers=headers
            )
            self.assertEqual(status, 200)
            self.assertEqual(
                (principal["sub"], principal["tenant_id"]),
                ("anonymous", "default"),
            )
        status, _ = self.app.dispatch(
            "GET", "/v1/dsar/victim/export", headers=headers
        )
        self.assertEqual(status, 403)

    def test_member_is_bound_to_tenant_and_subject(self):
        member = self._static_session("alice", "tenant-a")
        for body in (
            {"user_id": "alice", "tenant_id": "tenant-b"},
            {"user_id": "bob", "tenant_id": "tenant-a"},
            {"user_id": "bob"},
            {"user_id": "alice"},
            {"user_id": "alice", "tenant_id": "tenant-a", "roles": ["admin"]},
        ):
            status, payload = self._mint(body, member)
            self.assertEqual(status, 403, (body, payload))

        status, payload = self._mint(
            {"user_id": "alice", "tenant_id": "tenant-a", "roles": "member"},
            member,
        )
        self.assertEqual(status, 201, payload)
        self.assertEqual(payload["roles"], ["member"])

    def test_operator_issuance_is_audited_and_operator_only(self):
        admin_a = self._static_session("root-a", "tenant-a", ("admin",))
        for headers in (STATIC, admin_a):
            status, _ = self._mint(
                {"user_id": "bob", "tenant_id": "tenant-b"}, headers
            )
            self.assertEqual(status, 201)

        audits = self._issued()
        self.assertEqual(len(audits), 3)  # admin seed + two bob issuances
        self.assertEqual(
            {event["payload"]["actor_sub"] for event in audits},
            {"service", "root-a"},
        )
        bob = [
            event
            for event in audits
            if event["payload"]["subject_user_id"] == "bob"
        ]
        self.assertEqual(len(bob), 2)
        self.assertEqual(bob[0]["payload"]["target_tenant"], "tenant-b")
        self.assertNotIn("user_id", bob[0]["payload"])
        self.assertEqual(self._issued(admin_a), [])

    def test_issuance_audit_survives_dsar_erase(self):
        status, _ = self._mint({"user_id": "bob", "tenant_id": "tenant-b"}, STATIC)
        self.assertEqual(status, 201)
        status, _ = self.app.dispatch("POST", "/v1/dsar/bob/erase", {}, STATIC)
        self.assertEqual(status, 200)
        audits = self._issued()
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0]["payload"]["subject_user_id"], "bob")

    def test_issuance_audit_is_pruned_by_event_retention(self):
        status, _ = self._mint({"user_id": "bob", "tenant_id": "tenant-b"}, STATIC)
        self.assertEqual(status, 201)
        status, _ = self.app.dispatch("POST", "/v1/dsar/bob/erase", {}, STATIC)
        self.assertEqual(status, 200)

        pruned = self.app.repo.prune_events(
            time.time() + 91 * 86400, keep_types=("dsar.erased",)
        )
        self.assertGreaterEqual(pruned, 1)
        self.assertEqual(self._issued(), [])
        types = [event["type"] for event in self.app.repo.list_events(limit=1000)]
        self.assertIn("dsar.erased", types)


if __name__ == "__main__":
    unittest.main()
