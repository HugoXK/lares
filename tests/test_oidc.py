import base64
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    HAS_OIDC = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_OIDC = False

from lares.auth import authenticate
from lares.errors import Unauthorized
from lares.oidc import OIDCConfig, OIDCVerifier


def _b64url(value: int) -> str:
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@unittest.skipUnless(HAS_OIDC, "PyJWT[crypto] is not installed")
class OIDCTests(unittest.TestCase):
    issuer = "https://issuer.example"
    audience = "lares"

    @classmethod
    def setUpClass(cls):
        cls.private_key = rsa.generate_private_key(
            public_exponent=65537, key_size=2048
        )
        numbers = cls.private_key.public_key().public_numbers()
        cls.jwks = {
            "keys": [
                {
                    "kty": "RSA",
                    "kid": "key-1",
                    "use": "sig",
                    "alg": "RS256",
                    "n": _b64url(numbers.n),
                    "e": _b64url(numbers.e),
                }
            ]
        }

    def setUp(self):
        jwks = self.jwks
        issuer = self.issuer

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                base = self.server.base_url
                status = getattr(self.server, "discovery_status", 200)
                if (
                    self.path == "/.well-known/openid-configuration"
                    and status != 200
                ):
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/jwks.json":
                    payload = jwks
                elif self.path == "/.well-known/openid-configuration":
                    payload = {"issuer": issuer, "jwks_uri": base + "/jwks.json"}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt, *args):
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _token(self, **overrides):
        payload = {
            "iss": self.issuer,
            "aud": self.audience,
            "sub": "u1",
            "exp": int(time.time()) + 60,
            "tenant_id": "acme",
            "roles": ["admin"],
        }
        payload.update(overrides)
        return jwt.encode(
            payload,
            self.private_key,
            algorithm="RS256",
            headers={"kid": "key-1"},
        )

    def _verifier(self, **kwargs):
        return OIDCVerifier(
            OIDCConfig(
                issuer=self.issuer,
                audience=self.audience,
                jwks_url=self.server.base_url + "/jwks.json",
                **kwargs,
            )
        )

    def test_verify_maps_principal(self):
        principal = self._verifier().verify(self._token())
        self.assertEqual(principal["sub"], "u1")
        self.assertEqual(principal["tenant_id"], "acme")
        self.assertEqual(principal["roles"], ["admin"])
        self.assertEqual(principal["mode"], "oidc")

    def test_verify_defaults(self):
        token = self._token()
        payload = jwt.decode(token, options={"verify_signature": False})
        payload.pop("tenant_id")
        payload.pop("roles")
        token = jwt.encode(
            payload,
            self.private_key,
            algorithm="RS256",
            headers={"kid": "key-1"},
        )
        principal = self._verifier().verify(token)
        self.assertEqual(principal["tenant_id"], "default")
        self.assertEqual(principal["roles"], ["member"])

    def test_wrong_audience_is_rejected(self):
        token = self._token(aud="someone-else")
        with self.assertRaises(Unauthorized):
            self._verifier().verify(token)

    def test_expired_token_is_rejected(self):
        token = self._token(exp=int(time.time()) - 10)
        with self.assertRaises(Unauthorized):
            self._verifier().verify(token)

    def test_discovery_resolves_jwks(self):
        verifier = OIDCVerifier(
            OIDCConfig(
                issuer=self.issuer,
                audience=self.audience,
                discovery_url=self.server.base_url
                + "/.well-known/openid-configuration",
            )
        )
        principal = verifier.verify(self._token())
        self.assertEqual(principal["sub"], "u1")

    def test_authenticate_uses_oidc(self):
        principal = authenticate(
            {"Authorization": f"Bearer {self._token()}"},
            oidc_verifier=self._verifier(),
        )
        self.assertEqual(principal["mode"], "oidc")
        self.assertEqual(principal["tenant_id"], "acme")


    def _discovery_verifier(self):
        return OIDCVerifier(
            OIDCConfig(
                issuer=self.issuer,
                audience=self.audience,
                discovery_url=self.server.base_url
                + "/.well-known/openid-configuration",
            )
        )

    def test_discovery_failure_returns_stable_code_without_detail(self):
        self.server.discovery_status = 500
        with self.assertRaises(Unauthorized) as caught:
            self._discovery_verifier()._resolve_jwks_url()
        error = caught.exception
        self.assertEqual(error.code, "oidc_discovery_failed")
        self.assertEqual(error.message, "OIDC discovery failed")
        body = json.dumps(error.to_payload())
        for fragment in (
            "Internal Server Error",
            "HTTP Error",
            "<urlopen error",
            self.server.base_url,
        ):
            self.assertNotIn(fragment, body)

    def test_discovery_failure_code_survives_verify(self):
        # Regression: verify() used to re-wrap every exception, so a discovery
        # failure surfaced as oidc_token_invalid and lost the stable code.
        self.server.discovery_status = 500
        with self.assertRaises(Unauthorized) as caught:
            self._discovery_verifier().verify("not-a-jwt")
        self.assertEqual(caught.exception.code, "oidc_discovery_failed")

    def test_authenticate_surfaces_discovery_code(self):
        self.server.discovery_status = 500
        with self.assertRaises(Unauthorized) as caught:
            authenticate(
                {"Authorization": "Bearer not-a-jwt"},
                oidc_verifier=self._discovery_verifier(),
            )
        error = caught.exception
        self.assertEqual(error.status, 401)
        self.assertEqual(error.code, "oidc_discovery_failed")
        self.assertNotIn(self.server.base_url, json.dumps(error.to_payload()))

    def test_invalid_token_uses_stable_code(self):
        with self.assertRaises(Unauthorized) as caught:
            self._verifier().verify("not-a-jwt")
        error = caught.exception
        self.assertEqual(error.code, "oidc_token_invalid")
        self.assertEqual(error.message, "invalid OIDC token")


if __name__ == "__main__":
    unittest.main()
