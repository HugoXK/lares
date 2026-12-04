import base64
import json
import os
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

try:
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    HAS_OIDC = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_OIDC = False

from lares.auth import authenticate
from lares.errors import Unauthorized
from lares.oidc import (
    DISCOVERY_FAILED,
    ENDPOINT_REJECTED,
    INSECURE_HTTP_ENV,
    TOKEN_INVALID,
    OIDCConfig,
    OIDCVerifier,
    _validate_endpoint,
)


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
        # The fixture IdP is a loopback plaintext server, i.e. exactly the case
        # the escape hatch exists for; individual tests override it to exercise
        # the default-deny path.
        patcher = mock.patch.dict(os.environ, {INSECURE_HTTP_ENV: "1"})
        patcher.start()
        self.addCleanup(patcher.stop)

        jwks = self.jwks
        issuer = self.issuer

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                base = self.server.base_url
                if self.path == "/.well-known/openid-configuration":
                    with self.server.counter_lock:
                        self.server.discovery_hits += 1
                    delay = self.server.discovery_delay
                    if delay:
                        time.sleep(delay)
                elif self.path == "/jwks.json":
                    with self.server.counter_lock:
                        self.server.jwks_hits += 1
                elif self.path == "/redirected-jwks.json":
                    with self.server.counter_lock:
                        self.server.redirect_sink_hits += 1
                if self.path == "/jwks.json" and self.server.jwks_redirect_to:
                    self.send_response(302)
                    self.send_header("Location", self.server.jwks_redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if (
                    self.path == "/.well-known/openid-configuration"
                    and self.server.discovery_redirect_to
                ):
                    self.send_response(302)
                    self.send_header("Location", self.server.discovery_redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = self.server.discovery_status
                if (
                    self.path == "/.well-known/openid-configuration"
                    and status != 200
                ):
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/jwks.json" or self.path == "/redirected-jwks.json":
                    payload = jwks
                elif self.path == "/.well-known/openid-configuration":
                    jwks_uri = self.server.jwks_uri_override
                    if jwks_uri is None:
                        jwks_uri = base + "/jwks.json"
                    payload = {"issuer": issuer, "jwks_uri": jwks_uri}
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
        self.server.counter_lock = threading.Lock()
        self.server.discovery_hits = 0
        self.server.jwks_hits = 0
        self.server.discovery_status = 200
        self.server.discovery_delay = 0.0
        self.server.jwks_uri_override = None
        self.server.discovery_redirect_to = None
        self.server.jwks_redirect_to = None
        self.server.redirect_sink_hits = 0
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

    def _discovery_verifier(self, **kwargs):
        return OIDCVerifier(
            OIDCConfig(
                issuer=self.issuer,
                audience=self.audience,
                discovery_url=self.server.base_url
                + "/.well-known/openid-configuration",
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
        verifier = self._discovery_verifier()
        principal = verifier.verify(self._token())
        self.assertEqual(principal["sub"], "u1")
        self.assertEqual(self.server.discovery_hits, 1)

    def test_authenticate_uses_oidc(self):
        principal = authenticate(
            {"Authorization": f"Bearer {self._token()}"},
            oidc_verifier=self._verifier(),
        )
        self.assertEqual(principal["mode"], "oidc")
        self.assertEqual(principal["tenant_id"], "acme")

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

    # -- jwks_uri allow-list -------------------------------------------------

    def _assert_rejected(self, url, *, allow, code=ENDPOINT_REJECTED):
        with self.assertRaises(Unauthorized) as caught:
            _validate_endpoint(url, allow_insecure_http=allow)
        self.assertEqual(caught.exception.code, code)

    def test_endpoint_rules(self):
        _validate_endpoint("https://8.8.8.8/jwks.json", allow_insecure_http=False)
        _validate_endpoint(
            "https://[2001:4860:4860::8888]/jwks.json", allow_insecure_http=False
        )
        for url in (
            # public over plaintext, even with the escape hatch
            "http://8.8.8.8/jwks.json",
            # loopback / private over https: still refused by default
            "https://127.0.0.1/jwks.json",
            "https://[::1]/jwks.json",
            "https://10.1.2.3/jwks.json",
            "https://172.16.5.5/jwks.json",
            "https://192.168.1.10/jwks.json",
            "https://localhost/jwks.json",
            # link-local, always
            "https://169.254.169.254/latest/meta-data",
            "http://169.254.169.254/latest",
            # carrier-grade NAT: not global, never allowed
            "https://100.64.0.1/jwks.json",
            # non-http schemes, credentialed authority, bad port, no host
            "file:///etc/passwd",
            "data:application/json,{}",
            "ftp://8.8.8.8/jwks.json",
            "https://user:pass@8.8.8.8/jwks.json",
            "https://8.8.8.8:notaport/jwks.json",
            "https:///jwks.json",
            "",
            None,
        ):
            self._assert_rejected(url, allow=False)

        # escape hatch: plaintext loopback / RFC1918 / ULA only
        _validate_endpoint("http://127.0.0.1:8080/jwks.json", allow_insecure_http=True)
        _validate_endpoint("http://10.0.0.5/jwks.json", allow_insecure_http=True)
        _validate_endpoint("http://[::1]:9000/jwks.json", allow_insecure_http=True)
        _validate_endpoint("http://[fd00::5]:9000/jwks.json", allow_insecure_http=True)
        self._assert_rejected("http://169.254.169.254/latest", allow=True)
        self._assert_rejected("https://169.254.169.254/latest", allow=True)
        self._assert_rejected("http://8.8.8.8/jwks.json", allow=True)
        self._assert_rejected("http://100.64.0.1/jwks.json", allow=True)
        self._assert_rejected("file:///etc/passwd", allow=True)

    def test_ipv4_mapped_addresses_follow_their_ipv4_rules(self):
        # R3 F1: ::ffff:169.254.169.254 reports is_link_local=False and
        # is_private=True, so the mapped spelling reached the opt-in http
        # branch and was fetched. Unmapping first puts it on the IPv4 rules.
        for url in (
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
            "https://[::ffff:169.254.169.254]/latest/meta-data/",
            "https://[::ffff:127.0.0.1]/jwks.json",
            "https://[::ffff:10.1.2.3]/jwks.json",
        ):
            self._assert_rejected(url, allow=True)
        # The mapped private forms keep the IPv4 flag semantics over plaintext.
        _validate_endpoint("http://[::ffff:127.0.0.1]:8080/jwks.json", allow_insecure_http=True)
        _validate_endpoint("http://[::ffff:10.0.0.5]/jwks.json", allow_insecure_http=True)
        # A mapped public address stays public (93.184.216.34 == 5db8:d822).
        _validate_endpoint("https://[::ffff:5db8:d822]/jwks.json", allow_insecure_http=False)

        # A DNS answer in the mapped form takes the same path.
        answers = [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::ffff:169.254.169.254", 80, 0, 0)),
        ]
        with mock.patch("lares.oidc.socket.getaddrinfo", return_value=answers):
            self._assert_rejected("http://mapped.example/jwks.json", allow=True)

    def test_mapped_metadata_jwks_uri_is_never_fetched(self):
        # End to end: flag on, hostile jwks_uri spelled ::ffff:169.254.169.254.
        self.server.jwks_uri_override = (
            "http://[::ffff:169.254.169.254]/latest/meta-data/iam/security-credentials/"
        )
        with self.assertRaises(Unauthorized) as caught:
            self._discovery_verifier().verify(self._token())
        self.assertEqual(caught.exception.code, ENDPOINT_REJECTED)
        self.assertEqual(self.server.jwks_hits, 0)
        self.assertNotIn("169.254", json.dumps(caught.exception.to_payload()))

    def test_default_rejects_loopback_http_jwks_uri(self):
        # Card acceptance 1: the hostile jwks_uri is never fetched.
        verifier = self._discovery_verifier(allow_insecure_http=False)
        with self.assertRaises(Unauthorized) as caught:
            verifier.verify(self._token())
        error = caught.exception
        self.assertEqual(error.status, 401)
        self.assertEqual(error.code, ENDPOINT_REJECTED)
        self.assertEqual(error.message, "OIDC endpoint rejected")
        self.assertEqual(self.server.jwks_hits, 0)
        self.assertEqual(self.server.discovery_hits, 1)
        body = json.dumps(error.to_payload())
        self.assertNotIn(self.server.base_url, body)
        self.assertNotIn("127.0.0.1", body)

    def test_insecure_flag_allows_loopback_http(self):
        # Card acceptance 2: the env var alone (set in setUp) is enough.
        principal = self._discovery_verifier().verify(self._token())
        self.assertEqual(principal["sub"], "u1")
        self.assertGreaterEqual(self.server.jwks_hits, 1)

    def test_insecure_flag_still_rejects_link_local(self):
        # Card acceptance 3: metadata endpoint, zero fetches.
        self.server.jwks_uri_override = (
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/"
        )
        with self.assertRaises(Unauthorized) as caught:
            self._discovery_verifier().verify(self._token())
        self.assertEqual(caught.exception.code, ENDPOINT_REJECTED)
        self.assertEqual(self.server.jwks_hits, 0)
        self.assertNotIn("169.254", json.dumps(caught.exception.to_payload()))

    def test_authenticate_rejects_private_jwks_by_default(self):
        with self.assertRaises(Unauthorized) as caught:
            authenticate(
                {"Authorization": f"Bearer {self._token()}"},
                oidc_verifier=self._discovery_verifier(allow_insecure_http=False),
            )
        error = caught.exception
        self.assertEqual(error.status, 401)
        self.assertEqual(error.code, ENDPOINT_REJECTED)
        self.assertNotIn(self.server.base_url, json.dumps(error.to_payload()))

    def test_non_string_jwks_uri_is_discovery_failure(self):
        self.server.jwks_uri_override = 123
        with self.assertRaises(Unauthorized) as caught:
            self._discovery_verifier().verify("not-a-jwt")
        self.assertEqual(caught.exception.code, DISCOVERY_FAILED)

    def test_file_discovery_url_is_rejected_before_any_fetch(self):
        verifier = OIDCVerifier(
            OIDCConfig(
                issuer=self.issuer,
                audience=self.audience,
                discovery_url="file:///etc/passwd",
            )
        )
        with self.assertRaises(Unauthorized) as caught:
            verifier._resolve_jwks_url()
        self.assertEqual(caught.exception.code, ENDPOINT_REJECTED)

    def test_insecure_allowance_logs_one_warning(self):
        verifier = self._discovery_verifier()
        with self.assertLogs("lares.oidc", level="WARNING") as logs:
            verifier._resolve_jwks_url()
            verifier._resolve_jwks_url()
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn(
            f"http://127.0.0.1:{self.server.server_address[1]}", message
        )
        self.assertNotIn("/jwks.json", message)
        self.assertNotIn("/.well-known", message)

    def test_configured_loopback_http_jwks_url_is_rejected(self):
        # R1: a *configured* jwks_url goes through the same endpoint rules as a
        # discovered one. Flag off, hostile URL, zero JWKS fetches.
        verifier = self._verifier(allow_insecure_http=False)
        with self.assertRaises(Unauthorized) as caught:
            verifier.verify(self._token())
        error = caught.exception
        self.assertEqual(error.status, 401)
        self.assertEqual(error.code, ENDPOINT_REJECTED)
        self.assertEqual(self.server.jwks_hits, 0)
        self.assertEqual(self.server.discovery_hits, 0)
        body = json.dumps(error.to_payload())
        self.assertNotIn("127.0.0.1", body)
        self.assertNotIn(self.server.base_url, body)

    def test_configured_insecure_http_warns_once(self):
        # The configured path used to skip the check and therefore the warning.
        verifier = self._verifier(allow_insecure_http=True)
        with self.assertLogs("lares.oidc", level="WARNING") as logs:
            verifier._resolve_jwks_url()
            verifier._resolve_jwks_url()
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn(
            f"http://127.0.0.1:{self.server.server_address[1]}", message
        )
        self.assertNotIn("/jwks.json", message)

    def test_flag_does_not_relax_https_to_private_addresses(self):
        # R2: the escape hatch relaxes plaintext http only. https to loopback,
        # RFC1918, ULA and multicast stays refused with the flag on.
        for url in (
            "https://127.0.0.1/jwks.json",
            "https://[::1]/jwks.json",
            "https://10.1.2.3/jwks.json",
            "https://[fd00::5]/jwks.json",
            "https://224.0.0.1/jwks.json",
            "https://[ff02::1]/jwks.json",
        ):
            self._assert_rejected(url, allow=True)

        # Every resolved address must be public: one loopback answer poisons it.
        answers = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
        ]
        with mock.patch("lares.oidc.socket.getaddrinfo", return_value=answers):
            self._assert_rejected("https://mixed.example/jwks.json", allow=True)
            self._assert_rejected("http://mixed.example/jwks.json", allow=True)

    def test_discovery_redirect_is_not_followed(self):
        # A 30x target is a second URL the endpoint rules never saw; the fetch
        # must fail instead of chasing it (a link-local hop is the real risk).
        self.server.discovery_redirect_to = (
            self.server.base_url + "/redirected-jwks.json"
        )
        verifier = self._discovery_verifier(allow_insecure_http=False)
        with self.assertRaises(Unauthorized) as caught:
            verifier.verify("not-a-jwt")
        error = caught.exception
        self.assertEqual(error.code, DISCOVERY_FAILED)
        self.assertEqual(error.message, "OIDC discovery failed")
        self.assertEqual(self.server.redirect_sink_hits, 0)
        self.assertEqual(self.server.jwks_hits, 0)
        self.assertNotIn(self.server.base_url, json.dumps(error.to_payload()))


    def test_jwks_redirect_is_not_followed(self):
        # The resolver validates exactly one JWKS URL. A 30x answer is a second,
        # unvalidated address, so fetching keys must fail instead of chasing it.
        # This pins the refusal PyJWT's own fetch already implements, because a
        # dependency bump that starts following redirects would reopen the hop.
        self.server.jwks_redirect_to = (
            self.server.base_url + "/redirected-jwks.json"
        )
        verifier = self._verifier()
        # A kid the endpoint does not offer, so the verifier has to fetch keys
        # before it can reject the token: the fetch is what must stay put.
        token = jwt.encode(
            {
                "iss": self.issuer,
                "aud": self.audience,
                "sub": "u1",
                "exp": int(time.time()) + 60,
            },
            self.private_key,
            algorithm="RS256",
            headers={"kid": "key-2"},
        )
        with self.assertRaises(Unauthorized) as caught:
            verifier.verify(token)
        self.assertEqual(caught.exception.code, TOKEN_INVALID)
        self.assertEqual(self.server.jwks_hits, 1)
        self.assertEqual(self.server.redirect_sink_hits, 0)

    # -- discovery negative cache and single-flight --------------------------

    def test_discovery_failure_is_cached(self):
        # Card acceptance 4a: N sequential bad tokens -> one discovery fetch.
        self.server.discovery_status = 500
        verifier = self._discovery_verifier()
        for _ in range(5):
            with self.assertRaises(Unauthorized) as caught:
                verifier.verify("not-a-jwt")
            self.assertEqual(caught.exception.code, DISCOVERY_FAILED)
        self.assertEqual(self.server.discovery_hits, 1)

    def test_discovery_failure_cache_expires(self):
        self.server.discovery_status = 500
        verifier = self._discovery_verifier(discovery_failure_ttl=0.05)
        with self.assertRaises(Unauthorized):
            verifier.verify("not-a-jwt")
        time.sleep(0.08)
        with self.assertRaises(Unauthorized):
            verifier.verify("not-a-jwt")
        self.assertEqual(self.server.discovery_hits, 2)

    def test_concurrent_failure_is_single_flight(self):
        # Card acceptance 4b: a concurrent burst also fetches once.
        self.server.discovery_status = 500
        self.server.discovery_delay = 0.25
        verifier = self._discovery_verifier()
        codes = []
        failures = []
        lock = threading.Lock()

        def attempt():
            try:
                verifier.verify("not-a-jwt")
            except Unauthorized as error:
                with lock:
                    codes.append(error.code)
            except BaseException as error:  # pragma: no cover - test guard
                with lock:
                    failures.append(repr(error))

        workers = [threading.Thread(target=attempt) for _ in range(8)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
        self.assertEqual(failures, [])
        self.assertEqual(codes, [DISCOVERY_FAILED] * 8)
        self.assertEqual(self.server.discovery_hits, 1)


if __name__ == "__main__":
    unittest.main()
