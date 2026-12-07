"""Authorization tests for session issuance.

Session tokens are bearer capabilities. Issuing one is therefore an
authorization decision: a caller may never mint authority it does not already
hold. These tests pin the tenant, subject, and role boundaries, plus the audit
record required for an administrative cross-tenant mint.
"""

import unittest

from lares.app import App


class SessionIssuanceTests(unittest.TestCase):
    def setUp(self):
        self.app = App(token="operator-secret", auth_secret="secret")
        self.operator = {"Authorization": "Bearer operator-secret"}

    def _issue(self, body, headers=None, expected=201):
        status, payload = self.app.dispatch(
            "POST", "/v1/auth/session", body, headers or {}
        )
        self.assertEqual(status, expected, payload)
        return payload

    def _member(self, user_id="member", tenant_id="tenant-a"):
        payload = self._issue(
            {
                "user_id": user_id,
                "tenant_id": tenant_id,
                "roles": ["member"],
            },
            self.operator,
        )
        return {"Authorization": f"Bearer {payload['token']}"}

    def test_anonymous_cannot_issue_any_session(self):
        for body in (
            {"user_id": "u1"},
            {"user_id": "victim", "tenant_id": "secret-tenant"},
            {"user_id": "m", "roles": ["admin"]},
        ):
            payload = self._issue(body, expected=401)
            self.assertEqual(payload["error"]["code"], "authentication_required")

    def test_member_can_refresh_own_session(self):
        member = self._member("m", "tenant-a")
        session = self._issue(
            {"user_id": "m", "tenant_id": "tenant-a", "roles": ["member"]},
            member,
        )
        self.assertEqual(session["tenant_id"], "tenant-a")
        self.assertEqual(session["user_id"], "m")
        self.assertEqual(session["roles"], ["member"])

    def test_member_default_tenant_is_the_actor_tenant(self):
        member = self._member("m", "tenant-a")
        session = self._issue({"user_id": "m"}, member)
        self.assertEqual(session["tenant_id"], "tenant-a")

    def test_member_cannot_cross_tenants(self):
        member = self._member("m", "tenant-a")
        payload = self._issue(
            {"user_id": "m", "tenant_id": "tenant-b"}, member, expected=403
        )
        self.assertEqual(payload["error"]["code"], "forbidden")

    def test_member_cannot_issue_another_subject(self):
        member = self._member("m", "tenant-a")
        payload = self._issue(
            {"user_id": "victim", "tenant_id": "tenant-a"}, member, expected=403
        )
        self.assertEqual(payload["error"]["code"], "forbidden")

    def test_member_cannot_escalate_to_admin(self):
        member = self._member("m", "tenant-a")
        payload = self._issue(
            {"user_id": "m", "tenant_id": "tenant-a", "roles": ["admin"]},
            member,
            expected=403,
        )
        self.assertEqual(payload["error"]["code"], "forbidden")

    def test_static_operator_can_cross_tenant_with_audit(self):
        session = self._issue(
            {
                "user_id": "victim",
                "tenant_id": "tenant-b",
                "roles": ["member"],
            },
            self.operator,
        )
        self.assertEqual(session["tenant_id"], "tenant-b")
        self.assertEqual(session["user_id"], "victim")

        headers = {"Authorization": f"Bearer {session['token']}"}
        status, me = self.app.dispatch("GET", "/v1/auth/me", headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(me["tenant_id"], "tenant-b")
        self.assertEqual(me["sub"], "victim")

        events = [
            event
            for event in self.app.repo.list_events(limit=1000)
            if event["type"] == "auth.session.issued"
        ]
        # The rebased audit shape from #89: a privileged issuance names the
        # subject as ``subject_user_id`` and the target tenant, and the row
        # deliberately carries no ``user_id`` so a DSAR erase cannot match it.
        issued = [
            event
            for event in events
            if event["payload"].get("subject_user_id") == "victim"
        ]
        self.assertTrue(issued)
        audit = issued[-1]["payload"]
        self.assertEqual(audit["target_tenant"], "tenant-b")
        self.assertEqual(audit["actor_sub"], "service")
        self.assertEqual(audit["actor_mode"], "static")
        self.assertNotIn("user_id", audit)
        self.assertNotIn("token", audit)
        self.assertNotIn("secret", str(audit).lower())

    def test_admin_session_can_cross_tenant(self):
        admin = self._issue(
            {"user_id": "admin-a", "tenant_id": "tenant-a", "roles": ["admin"]},
            self.operator,
        )
        headers = {"Authorization": f"Bearer {admin['token']}"}
        session = self._issue(
            {"user_id": "victim", "tenant_id": "tenant-b"}, headers
        )
        self.assertEqual(session["tenant_id"], "tenant-b")
        self.assertEqual(session["roles"], ["member"])

    def test_roles_must_be_subset_of_actor_roles(self):
        member = self._member("m", "tenant-a")
        payload = self._issue(
            {"user_id": "m", "tenant_id": "tenant-a", "roles": ["admin"]},
            member,
            expected=403,
        )
        self.assertEqual(payload["error"]["code"], "forbidden")

        member_as_admin = self._issue(
            {"user_id": "m", "tenant_id": "tenant-a", "roles": ["member"]},
            member,
        )
        self.assertEqual(member_as_admin["roles"], ["member"])

    def test_auth_disabled_session_endpoint_is_explicit(self):
        app = App()
        status, payload = app.dispatch(
            "POST", "/v1/auth/session", {"user_id": "u1"}
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "auth_not_configured")


if __name__ == "__main__":
    unittest.main()
