import unittest

from lares.auth import authenticate, bearer_token, sign_session, verify_session
from lares.errors import Unauthorized


class AuthTests(unittest.TestCase):
    def test_session_roundtrip(self):
        token, expires_at = sign_session("u1", "secret", ttl=60, now=1000)
        payload = verify_session(token, "secret", now=1010)
        self.assertEqual(payload["sub"], "u1")
        self.assertEqual(payload["exp"], expires_at)

    def test_session_carries_tenant_and_roles(self):
        token, _ = sign_session(
            "u1", "secret", tenant_id="acme", roles=["admin"]
        )
        payload = verify_session(token, "secret")
        self.assertEqual(payload["tenant_id"], "acme")
        self.assertEqual(payload["roles"], ["admin"])

    def test_expired_token(self):
        token, _ = sign_session("u1", "secret", ttl=60, now=1000)
        with self.assertRaises(Unauthorized):
            verify_session(token, "secret", now=2000)

    def test_tampered_token(self):
        token, _ = sign_session("u1", "secret", ttl=60, now=1000)
        with self.assertRaises(Unauthorized):
            verify_session(token + "x", "secret", now=1010)
        with self.assertRaises(Unauthorized):
            verify_session(token, "other", now=1010)

    def test_bearer_parsing(self):
        self.assertEqual(bearer_token({"Authorization": "Bearer abc"}), "abc")
        self.assertIsNone(bearer_token({"Authorization": "Basic abc"}))
        self.assertIsNone(bearer_token({}))

    def test_static_token(self):
        principal = authenticate(
            {"Authorization": "Bearer dev"}, static_token="dev"
        )
        self.assertEqual(principal["mode"], "static")
        with self.assertRaises(Unauthorized):
            authenticate({"Authorization": "Bearer wrong"}, static_token="dev")

    def test_oidc_verifier_path(self):
        class FakeVerifier:
            def verify(self, token):
                return {
                    "sub": "u1",
                    "mode": "oidc",
                    "tenant_id": "acme",
                    "roles": ["admin"],
                }

        principal = authenticate(
            {"Authorization": "Bearer header.payload.signature"},
            oidc_verifier=FakeVerifier(),
        )
        self.assertEqual(principal["tenant_id"], "acme")
        self.assertEqual(principal["mode"], "oidc")

    def test_auth_disabled(self):
        self.assertIsNone(authenticate({}))

    def test_signed_token_authenticate(self):
        token, _ = sign_session("u1", "secret")
        principal = authenticate(
            {"Authorization": f"Bearer {token}"},
            auth_secret="secret",
        )
        self.assertEqual(principal["sub"], "u1")
        self.assertEqual(principal["mode"], "session")


if __name__ == "__main__":
    unittest.main()
