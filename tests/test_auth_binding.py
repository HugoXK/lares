import unittest

from lares.app import App

STATIC = {"Authorization": "Bearer dev"}


class AuthBindingTests(unittest.TestCase):
    """Session issuance is bound to the calling principal (issue #19)."""

    def setUp(self):
        self.app = App(token="dev", auth_secret="secret")

    def _mint(self, body, headers=None):
        return self.app.dispatch(
            "POST", "/v1/auth/session", body, headers or {}
        )

    def _static_session(self, user_id, tenant_id="default", roles=("member",)):
        status, payload = self._mint(
            {"user_id": user_id, "tenant_id": tenant_id, "roles": list(roles)},
            STATIC,
        )
        self.assertEqual(status, 201, payload)
        return {"Authorization": f"Bearer {payload['token']}"}

    def test_anonymous_cannot_choose_tenant_or_user(self):
        for body in (
            {"user_id": "victim", "tenant_id": "tenant-b"},
            {"user_id": "victim"},
            {"tenant_id": "tenant-b"},
        ):
            status, payload = self._mint(body)
            self.assertEqual(status, 403, (body, payload))

        status, payload = self._mint(
            {"user_id": "victim", "tenant_id": "tenant-b"}
        )
        self.assertEqual(status, 403)
        self.assertNotIn("token", payload)

    def test_anonymous_default_session_is_anonymous_subject(self):
        for body in ({}, {"user_id": "anonymous"}):
            status, payload = self._mint(body)
            self.assertEqual(status, 201, (body, payload))
            headers = {"Authorization": f"Bearer {payload['token']}"}
            status, principal = self.app.dispatch(
                "GET", "/v1/auth/me", headers=headers
            )
            self.assertEqual(status, 200)
            self.assertEqual(principal["sub"], "anonymous")
            self.assertEqual(principal["tenant_id"], "default")

        status, _ = self.app.dispatch(
            "GET", "/v1/dsar/victim/export", headers=headers
        )
        self.assertEqual(status, 403)

    def test_member_cannot_cross_tenant_or_impersonate(self):
        member = self._static_session("alice", "tenant-a")
        for body in (
            {"user_id": "alice", "tenant_id": "tenant-b"},
            {"user_id": "bob", "tenant_id": "tenant-a"},
            {"user_id": "bob"},
        ):
            status, payload = self._mint(body, member)
            self.assertEqual(status, 403, (body, payload))

        status, payload = self._mint(
            {"user_id": "alice", "tenant_id": "tenant-a"}, member
        )
        self.assertEqual(status, 201, payload)

    def test_static_cross_tenant_issuance_is_audited(self):
        status, payload = self._mint(
            {"user_id": "bob", "tenant_id": "tenant-b"}, STATIC
        )
        self.assertEqual(status, 201, payload)

        status, events = self.app.dispatch("GET", "/v1/events", headers=STATIC)
        self.assertEqual(status, 200)
        issued = [
            event
            for event in events["items"]
            if event["type"] == "auth.session.issued"
        ]
        self.assertEqual(len(issued), 1)
        audit = issued[0]["payload"]
        self.assertEqual(audit["actor_mode"], "static")
        self.assertEqual(audit["actor_sub"], "service")
        self.assertEqual(audit["actor_roles"], ["admin"])
        self.assertEqual(audit["subject_user_id"], "bob")
        self.assertEqual(audit["target_tenant"], "tenant-b")
        self.assertEqual(audit["roles"], ["member"])
        self.assertNotIn("user_id", audit)

    def test_admin_session_cross_tenant_issuance_is_audited(self):
        admin = self._static_session("root", "tenant-a", ("admin",))
        status, payload = self._mint(
            {"user_id": "bob", "tenant_id": "tenant-b"}, admin
        )
        self.assertEqual(status, 201, payload)

        status, events = self.app.dispatch("GET", "/v1/events", headers=STATIC)
        self.assertEqual(status, 200)
        issued = [
            event
            for event in events["items"]
            if event["type"] == "auth.session.issued"
            and event["payload"]["actor_mode"] == "session"
        ]
        self.assertEqual(len(issued), 1)
        self.assertEqual(issued[0]["payload"]["actor_sub"], "root")
        self.assertEqual(issued[0]["payload"]["target_tenant"], "tenant-b")
        self.assertEqual(issued[0]["payload"]["subject_user_id"], "bob")


if __name__ == "__main__":
    unittest.main()
