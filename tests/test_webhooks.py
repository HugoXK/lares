"""Contract tests for outbound webhook signing and the send-time SSRF guard."""

import contextlib
import hashlib
import hmac
import http.server
import io
import json
import os
import re
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from lares import cli
from lares.errors import BadRequest
from lares.repository import (
    MIGRATION_STEPS,
    SCHEMA_VERSION,
    InMemoryRepository,
    SqliteRepository,
    migration_checksum,
)
from lares.webhooks import (
    EVENT_CATALOG,
    MAX_SNIPPET,
    WebhookUrlError,
    _default_transport,
    deliver_webhook,
    delivery_key,
    enqueue_event_deliveries,
    process_delivery_job,
    redact_snippet,
    replay_delivery,
    replay_since,
    resolve_endpoint,
    retry_delay,
    retryable,
    signature_header,
    validate_endpoint,
    verify_signature,
    webhook_audit,
)

SECRET = "whsec_test"
BODY = b'{"hello":"world"}'
TS = 1700000000

# Published test vector (docs/API.md, docs/OPERATIONS.md): hmac_sha256 over
# b"1700000000." + BODY with the secret above.
VECTOR = "f592bbf3951cfc94e560eecfb5d9dd4da6b0fff2e626235f8ab4b54860925d0b"


class SignatureTests(unittest.TestCase):
    def test_non_ascii_v1_is_a_failed_verification_not_a_raise(self):
        # ``hmac.compare_digest`` raises TypeError on non-ASCII str; a crafted
        # consumer header must be a 401, never a 500.
        self.assertFalse(
            verify_signature(SECRET, BODY, f"t={TS},v1=é{VECTOR}", now=TS)
        )

    def test_header_matches_the_published_vector(self):
        self.assertEqual(
            signature_header(SECRET, BODY, timestamp=TS), f"t={TS},v1={VECTOR}"
        )

    def test_verification_accepts_the_exact_bytes(self):
        header = signature_header(SECRET, BODY, timestamp=TS)
        self.assertTrue(
            verify_signature(SECRET, BODY, header, now=TS + 10, tolerance=300)
        )

    def test_mutated_body_fails(self):
        header = signature_header(SECRET, BODY, timestamp=TS)
        self.assertFalse(
            verify_signature(SECRET, BODY + b" ", header, now=TS, tolerance=300)
        )
        self.assertFalse(
            verify_signature(SECRET, b'{"hello":"World"}', header, now=TS)
        )

    def test_wrong_secret_fails(self):
        header = signature_header(SECRET, BODY, timestamp=TS)
        self.assertFalse(verify_signature("other", BODY, header, now=TS))

    def test_stale_timestamp_fails(self):
        header = signature_header(SECRET, BODY, timestamp=TS)
        self.assertFalse(
            verify_signature(SECRET, BODY, header, now=TS + 301, tolerance=300)
        )
        self.assertTrue(
            verify_signature(SECRET, BODY, header, now=TS - 300, tolerance=300)
        )

    def test_rotation_style_multiple_versions_verify(self):
        digest = signature_header(SECRET, BODY, timestamp=TS).split("v1=")[1]
        header = f"t={TS},v1=deadbeef,v1={digest}"
        self.assertTrue(verify_signature(SECRET, BODY, header, now=TS))

    def test_malformed_headers_never_raise(self):
        for header in ("", "v1=abc", "t=abc,v1=abc", "t=1", "ts=1,v1=abc"):
            self.assertFalse(verify_signature(SECRET, BODY, header, now=TS))
        self.assertFalse(verify_signature("", BODY, f"t={TS},v1={VECTOR}", now=TS))

    def test_empty_secret_is_refused(self):
        with self.assertRaises(WebhookUrlError):
            signature_header("", BODY, timestamp=TS)


def resolver(mapping):
    def resolve(host, port, **kwargs):
        if host not in mapping:
            raise socket.gaierror("nope")
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
            for address in mapping[host]
        ]

    return resolve


def rebinding(calls):
    """Public on the first lookup, private if the transport resolves again."""

    def resolve(host, port, **kwargs):
        calls.append(host)
        address = "93.184.216.34" if len(calls) == 1 else "10.0.0.9"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    return resolve


class SsrfGuardTests(unittest.TestCase):
    def test_public_https_endpoint_is_allowed_and_pins_the_resolved_address(self):
        url = "https://hooks.example.com/events"
        resolved = resolve_endpoint(
            url, resolver=resolver({"hooks.example.com": ["93.184.216.34"]})
        )
        self.assertEqual(resolved.url, url)
        self.assertEqual(resolved.host, "hooks.example.com")
        self.assertEqual(resolved.address, "93.184.216.34")
        self.assertEqual(resolved.addresses, ("93.184.216.34",))
        self.assertEqual(validate_endpoint(url, resolver=resolver(
            {"hooks.example.com": ["93.184.216.34"]})), url)

    def test_http_is_refused(self):
        with self.assertRaises(WebhookUrlError):
            validate_endpoint("http://hooks.example.com/events")

    def test_credentials_in_url_are_refused(self):
        with self.assertRaises(WebhookUrlError):
            validate_endpoint("https://user:pass@hooks.example.com/events")

    def test_loopback_private_and_metadata_literals_are_refused(self):
        for host in (
            "127.0.0.1",
            "10.0.0.5",
            "172.16.3.4",
            "192.168.1.10",
            "169.254.169.254",
            "100.64.0.1",
            "[::1]",
            "0.0.0.0",
            # The same addresses with an IPv6 spelling: mapped, compatible,
            # NAT64 and 6to4 all reach the v4 address underneath.
            "[::ffff:127.0.0.1]",
            "[::ffff:169.254.169.254]",
            "[::ffff:10.0.0.1]",
            "[::127.0.0.1]",
            "[64:ff9b::7f00:1]",
            "[2002:7f00:1::]",
        ):
            with self.subTest(host=host), self.assertRaises(WebhookUrlError):
                validate_endpoint(f"https://{host}/hook")

    def test_unparseable_port_is_a_refused_target_not_a_crash(self):
        for url in (
            "https://hooks.example.com:99999/hook",
            "https://hooks.example.com:abc/hook",
        ):
            with self.subTest(url=url), self.assertRaises(WebhookUrlError):
                validate_endpoint(url)

    def test_only_the_two_documented_ports_are_allowed_on_every_branch(self):
        # The literal branch used to return before the port was ever read, so
        # ``:22`` and ``:0`` slipped past on a literal only.
        for url in (
            "https://93.184.216.34:22/hook",
            "https://93.184.216.34:0/hook",
            "https://93.184.216.34:99999/hook",
            "https://[2606:4700::1111]:22/hook",
            "https://[2606:4700::1111]:99999/hook",
        ):
            with self.subTest(url=url), self.assertRaises(WebhookUrlError):
                validate_endpoint(url)
        self.assertEqual(
            validate_endpoint("https://93.184.216.34:8443/hook"),
            "https://93.184.216.34:8443/hook",
        )

    def test_host_resolving_to_private_range_is_refused(self):
        with self.assertRaises(WebhookUrlError):
            validate_endpoint(
                "https://internal.example.com/hook",
                resolver=resolver({"internal.example.com": ["10.1.2.3"]}),
            )

    def test_unresolvable_host_is_refused(self):
        with self.assertRaises(WebhookUrlError):
            validate_endpoint("https://missing.example.com/hook", resolver=resolver({}))

    def test_missing_host_is_refused(self):
        with self.assertRaises(WebhookUrlError):
            validate_endpoint("https:///hook")


class BackoffTests(unittest.TestCase):
    def test_delay_is_capped_and_grows(self):
        full = [retry_delay(attempt, jitter=lambda: 1.0) for attempt in (1, 2, 3)]
        self.assertEqual(full, [2.0, 4.0, 8.0])
        self.assertEqual(retry_delay(99, jitter=lambda: 1.0), 3600.0)

    def test_jitter_stays_below_the_ceiling(self):
        low = retry_delay(3, jitter=lambda: 0.0)
        self.assertEqual(low, 4.0)
        for value in (0.0, 0.25, 0.5, 1.0):
            self.assertLessEqual(
                retry_delay(2, jitter=lambda value=value: value), 4.0
            )

    def test_invalid_attempt_is_refused(self):
        with self.assertRaises(ValueError):
            retry_delay(0)

    def test_retry_classification(self):
        self.assertTrue(retryable(None))
        self.assertTrue(retryable(500))
        self.assertTrue(retryable(503))
        self.assertTrue(retryable(429))
        self.assertFalse(retryable(400))
        self.assertFalse(retryable(404))
        self.assertFalse(retryable(200))


class SnippetTests(unittest.TestCase):
    def test_secrets_are_redacted(self):
        snippet = redact_snippet(
            'Authorization: Bearer abc123.def  contact a@b.co key sk-abcdefgh12345'
        )
        self.assertNotIn("abc123.def", snippet)
        self.assertNotIn("a@b.co", snippet)
        self.assertNotIn("sk-abcdefgh12345", snippet)

    def test_snippet_is_truncated_and_collapsed(self):
        snippet = redact_snippet("x" * 400)
        self.assertLessEqual(len(snippet), MAX_SNIPPET)
        self.assertEqual(redact_snippet("a\n\n b"), "a b")

    def test_empty_snippet_is_empty(self):
        self.assertEqual(redact_snippet(""), "")


class DeliveryKeyTests(unittest.TestCase):
    def test_key_is_stable_and_endpoint_scoped(self):
        self.assertEqual(delivery_key("ep1", "ev1"), delivery_key("ep1", "ev1"))
        self.assertNotEqual(delivery_key("ep1", "ev1"), delivery_key("ep2", "ev1"))
        self.assertNotEqual(delivery_key("ep1", "ev1"), delivery_key("ep1", "ev2"))


class WebhookStoreContract:
    """Shared endpoint/delivery contract for every repository adapter."""

    def make_repo(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make_repo()
        self.addCleanup(self.repo.close)

    def _endpoint(self, **overrides):
        endpoint = {
            "id": "whe_1",
            "tenant_id": "default",
            "url": "https://hooks.example.com/events",
            "secret": SECRET,
            "events": ["memory.written"],
            "active": True,
            "created_at": 1.0,
        }
        endpoint.update(overrides)
        return endpoint

    def test_endpoint_roundtrip_hashes_the_secret_and_hides_it_from_lists(self):
        saved = self.repo.save_webhook_endpoint(self._endpoint())
        self.assertEqual(saved["id"], "whe_1")
        self.assertNotIn("secret", saved)
        self.assertEqual(
            saved["secret_hash"], hashlib.sha256(SECRET.encode()).hexdigest()
        )

        loaded = self.repo.get_webhook_endpoint("whe_1")
        self.assertEqual(loaded["secret"], SECRET)
        self.assertEqual(loaded["events"], ["memory.written"])
        self.assertIs(loaded["active"], True)
        self.assertEqual(loaded["tenant_id"], "default")

        listed = self.repo.list_webhook_endpoints(tenant_id="default")
        self.assertEqual([row["id"] for row in listed], ["whe_1"])
        self.assertNotIn("secret", listed[0])
        self.assertEqual(self.repo.list_webhook_endpoints(tenant_id="other"), [])

    def test_two_endpoints_may_share_a_secret_because_the_hash_is_not_unique(self):
        # ADR 0006: ``secret_hash`` is a display digest, not a dedupe key. No
        # UNIQUE constraint backs it and nothing looks an endpoint up by it, so
        # a second endpoint holding the same secret must be accepted.
        first = self.repo.save_webhook_endpoint(self._endpoint(id="whe_1"))
        second = self.repo.save_webhook_endpoint(
            self._endpoint(id="whe_2", url="https://hooks.example.com/other")
        )
        self.assertEqual(first["secret_hash"], second["secret_hash"])
        self.assertEqual(self.repo.get_webhook_endpoint("whe_2")["secret"], SECRET)
        self.assertEqual(
            sorted(row["id"] for row in self.repo.list_webhook_endpoints()),
            ["whe_1", "whe_2"],
        )

    def test_endpoint_update_rotates_the_secret_in_place(self):
        self.repo.save_webhook_endpoint(self._endpoint())
        updated = self.repo.save_webhook_endpoint(
            {"id": "whe_1", "secret": "whsec_rotated"}
        )
        self.assertEqual(updated["id"], "whe_1")
        self.assertEqual(updated["events"], ["memory.written"])
        self.assertEqual(updated["url"], "https://hooks.example.com/events")
        self.assertEqual(
            self.repo.get_webhook_endpoint("whe_1")["secret"], "whsec_rotated"
        )
        old = signature_header(SECRET, BODY, timestamp=TS)
        new = signature_header("whsec_rotated", BODY, timestamp=TS)
        self.assertFalse(verify_signature("whsec_rotated", BODY, old, now=TS))
        self.assertTrue(verify_signature("whsec_rotated", BODY, new, now=TS))

    def test_endpoint_rejects_non_https_and_an_empty_secret(self):
        for url in (
            "http://hooks.example.com/events",
            "https://user:pass@hooks.example.com/events",
            "https:///events",
        ):
            with self.subTest(url=url), self.assertRaises(BadRequest):
                self.repo.save_webhook_endpoint(self._endpoint(url=url))
        with self.assertRaises(BadRequest):
            self.repo.save_webhook_endpoint(self._endpoint(secret=""))

    def test_delivery_creation_is_idempotent_and_key_is_stable(self):
        self.repo.save_webhook_endpoint(self._endpoint())
        first = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_1", "event_id": "evt_1", "created_at": 1.0}
        )
        second = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_1", "event_id": "evt_1", "created_at": 2.0}
        )
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(first["idempotency_key"], delivery_key("whe_1", "evt_1"))
        self.assertEqual(first["attempt"], 0)
        self.assertEqual(first["status"], "pending")
        self.assertEqual(first["next_attempt_at"], 1.0)
        self.assertEqual(
            [row["id"] for row in self.repo.list_webhook_deliveries()], [first["id"]]
        )

    def test_delivery_update_and_filters(self):
        self.repo.save_webhook_endpoint(self._endpoint())
        self.repo.save_webhook_endpoint(
            self._endpoint(id="whe_2", tenant_id="other", events=["*"])
        )
        first = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_1", "event_id": "evt_1", "created_at": 1.0}
        )
        second = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_2", "event_id": "evt_2", "created_at": 2.0}
        )
        updated = self.repo.update_webhook_delivery(
            first["id"],
            status="dead_letter",
            attempt=3,
            response_code=503,
            response_snippet="upstream unavailable",
            next_attempt_at=None,
        )
        self.assertEqual(updated["status"], "dead_letter")
        self.assertEqual(updated["attempt"], 3)
        self.assertIsNone(updated["next_attempt_at"])
        self.assertEqual(
            [row["id"] for row in self.repo.list_webhook_deliveries(status="pending")],
            [second["id"]],
        )
        self.assertEqual(
            [row["id"] for row in self.repo.list_webhook_deliveries(tenant_id="other")],
            [second["id"]],
        )
        self.assertEqual(
            [row["id"] for row in self.repo.list_webhook_deliveries(since=1.5)],
            [second["id"]],
        )
        with self.assertRaises(BadRequest):
            self.repo.update_webhook_delivery(first["id"], status="bogus")
        with self.assertRaises(BadRequest):
            self.repo.update_webhook_delivery(first["id"], no_such_column=1)

    def test_event_append_returns_an_id_that_can_be_read_back(self):
        stored = self.repo.append_event(
            {
                "type": "memory.written",
                "payload": {"hello": "world"},
                "session_id": "conv_1",
                "created_at": 1.0,
            }
        )
        self.assertTrue(stored["id"].startswith("evt_"))
        loaded = self.repo.get_event(stored["id"])
        self.assertEqual(loaded["type"], "memory.written")
        self.assertEqual(loaded["payload"], {"hello": "world"})
        self.assertIsNone(self.repo.get_event("evt_missing"))


class InMemoryWebhookStoreTests(WebhookStoreContract, unittest.TestCase):
    def make_repo(self):
        return InMemoryRepository()


class SqliteWebhookStoreTests(WebhookStoreContract, unittest.TestCase):
    def make_repo(self):
        return SqliteRepository(":memory:")


@unittest.skipUnless(
    os.environ.get("LARES_TEST_POSTGRES_DSN"),
    "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests",
)
class PostgresWebhookStoreTests(WebhookStoreContract, unittest.TestCase):
    def make_repo(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(os.environ["LARES_TEST_POSTGRES_DSN"])
        repository.reset()
        return repository


class WebhookMigrationTests(unittest.TestCase):
    """#53: v14 is a forward-only, checksummed step on a v13 database."""

    V13 = (
        "DROP TABLE IF EXISTS webhook_deliveries;"
        "DROP TABLE IF EXISTS webhook_endpoints;"
        "DELETE FROM schema_migrations WHERE version >= 14;"
    )

    def test_v13_database_upgrades_to_v14_and_reopen_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo = SqliteRepository(path)
            repo._connection.executescript(self.V13)
            self.assertEqual(repo.schema_version(), 13)
            self.assertNotIn("webhook_endpoints", self._tables(repo))

            repo.migrate()
            self.assertEqual(
                (SCHEMA_VERSION, repo.schema_version(), repo.pending_migrations()),
                (SCHEMA_VERSION, SCHEMA_VERSION, []),
            )
            self.assertIn("webhook_endpoints", self._tables(repo))
            self.assertIn("webhook_deliveries", self._tables(repo))
            repo.close()

            reopened = SqliteRepository(path)
            self.addCleanup(reopened.close)
            self.assertEqual(
                (reopened.schema_version(), reopened.pending_migrations()),
                (SCHEMA_VERSION, []),
            )

    def test_v14_step_is_checksummed_from_the_registry(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        row = repo._fetchone(
            "SELECT checksum FROM schema_migrations WHERE version = 14"
        )
        self.assertEqual(row["checksum"], migration_checksum(MIGRATION_STEPS[14]))

    def _tables(self, repo):
        rows = repo._fetchall("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {row["name"] for row in rows}


def _emitted_event_types():
    """Every event type a literal in the source says the service emits."""

    root = Path(__file__).resolve().parents[1] / "lares"
    types = set()
    for path in sorted(root.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(
            r"(?:_append_event|append_event)\((.*?)\)", text, re.DOTALL
        ):
            block = match.group(1)[:4000]
            types.update(
                re.findall(r'"([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+)"', block)
            )
        types.update(re.findall(r'[A-Z_]*EVENT_TYPE\s*=\s*"([^"]+)"', text))
    return types


class EventCatalogTests(unittest.TestCase):
    def test_catalog_covers_every_emitter_and_nothing_else(self):
        self.assertEqual(set(EVENT_CATALOG), _emitted_event_types())

    def test_api_doc_catalog_matches_the_code(self):
        text = (
            Path(__file__).resolve().parents[1] / "docs" / "API.md"
        ).read_text(encoding="utf-8")
        start = text.index("### Event catalog")
        section = text[start:].split("\n## ", 1)[0]
        documented = set(
            re.findall(r"^\| `([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*)` \|", section, re.M)
        )
        self.assertEqual(documented, set(EVENT_CATALOG))

    def test_every_catalog_event_can_register_a_delivery(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        repo.save_webhook_endpoint(
            {
                "id": "whe_all",
                "tenant_id": "default",
                "url": "https://hooks.example.com/all",
                "secret": SECRET,
                "events": ["*"],
                "active": True,
                "created_at": 1.0,
            }
        )
        for event_type in EVENT_CATALOG:
            enqueue_event_deliveries(
                repo,
                {
                    "id": "evt_" + event_type.replace(".", "_"),
                    "type": event_type,
                    "payload": {},
                    "created_at": 1.0,
                },
                now=1.0,
            )
        deliveries = repo.list_webhook_deliveries()
        self.assertEqual(len(deliveries), len(EVENT_CATALOG))
        self.assertEqual(
            {job["type"] for job in repo.list_jobs(limit=100)}, {"webhook_delivery"}
        )
        with self.assertRaises(ValueError):
            enqueue_event_deliveries(
                repo,
                {"id": "evt_unknown", "type": "unknown.event", "payload": {}},
            )

    def test_tenant_and_pattern_subscription_filter(self):
        repo = InMemoryRepository()
        self.addCleanup(repo.close)
        for endpoint_id, tenant, events in (
            ("whe_default", "default", ["memory.*"]),
            ("whe_other", "other", ["*"]),
            ("whe_exact", "default", ["memory.written"]),
            ("whe_off", "default", ["*"]),
        ):
            repo.save_webhook_endpoint(
                {
                    "id": endpoint_id,
                    "tenant_id": tenant,
                    "url": "https://hooks.example.com/" + endpoint_id,
                    "secret": SECRET,
                    "events": events,
                    "active": endpoint_id != "whe_off",
                    "created_at": 1.0,
                }
            )
        created = enqueue_event_deliveries(
            repo,
            {
                "id": "evt_1",
                "type": "memory.written",
                "payload": {},
                "created_at": 1.0,
            },
            tenant_id="default",
        )
        self.assertEqual(
            sorted(row["endpoint_id"] for row in created),
            ["whe_default", "whe_exact"],
        )


def _verify_documented(secret, body, header):
    """The docs algorithm, implemented without ``verify_signature``."""

    parts = {}
    for chunk in (header or "").split(","):
        key, _, value = chunk.strip().partition("=")
        if key:
            parts.setdefault(key, value)
    timestamp, signature = parts.get("t"), parts.get("v1")
    if not timestamp or not signature:
        return False
    expected = hmac.new(
        secret.encode("utf-8"),
        f"{int(timestamp)}.".encode("utf-8") + body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, signature)


class _Redirecting(http.server.BaseHTTPRequestHandler):
    """Answers 302 on ``/start`` and records whether ``/target`` was hit."""

    def do_POST(self):
        self.server.hits.append(self.path)
        self.send_response(302)
        self.send_header("Location", getattr(self.server, "location", "/target"))
        self.end_headers()

    def do_GET(self):
        self.server.hits.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"INTERNAL-SECRET-TOKEN")

    def log_message(self, *args):
        pass


class TransportTests(unittest.TestCase):
    def test_a_redirect_to_a_private_address_is_answered_not_followed(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Redirecting)
        server.hits, server.location = [], "https://127.0.0.1/private"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:{}/start".format(server.server_address[1])
        status, snippet = _default_transport(url, BODY, {}, 5.0)
        self.assertEqual(status, 302)
        self.assertEqual(server.hits, ["/start"])
        self.assertNotIn("INTERNAL-SECRET-TOKEN", snippet)

    def test_a_redirect_is_answered_not_followed(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Redirecting)
        server.hits = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = "http://127.0.0.1:{}/start".format(server.server_address[1])
        status, snippet = _default_transport(url, BODY, {}, 5.0)
        self.assertEqual(status, 302)
        self.assertEqual(server.hits, ["/start"])
        self.assertNotIn("INTERNAL-SECRET-TOKEN", snippet)


class _Receiver(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        header = self.headers.get("X-Lares-Signature", "")
        verified = _verify_documented(SECRET, body, header)
        self.server.received.append(
            {"body": body, "header": header, "verified": verified}
        )
        self.send_response(200 if verified else 400)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"ok" if verified else b"bad signature")

    def log_message(self, *args):
        pass


class _SequenceTransport:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.calls = []

    def __call__(self, url, body, headers, timeout, pinned=None):
        self.calls.append(
            {"url": url, "body": body, "headers": dict(headers), "pinned": pinned}
        )
        status = self.statuses.pop(0) if self.statuses else 200
        return status, "response body"


class DeliveryEngineTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)
        self.repo.save_webhook_endpoint(
            {
                "id": "whe_1",
                "tenant_id": "default",
                "url": "https://hooks.example.com/hook",
                "secret": SECRET,
                "events": ["*"],
                "active": True,
                "created_at": 1.0,
            }
        )
        self.event = self.repo.append_event(
            {
                "type": "memory.written",
                "payload": {"hello": "world"},
                "created_at": 1.0,
            }
        )
        self.delivery = self.repo.create_webhook_delivery(
            {
                "endpoint_id": "whe_1",
                "event_id": self.event["id"],
                "created_at": 1.0,
            }
        )
        self.resolver = resolver({"hooks.example.com": ["93.184.216.34"]})

    def test_local_receiver_verifies_the_documented_signature(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
        server.received = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def transport(url, body, headers, timeout, pinned=None):
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}/hook",
                data=body,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return response.status, response.read(1024).decode("utf-8")
            except urllib.error.HTTPError as error:
                return error.code, error.read(1024).decode("utf-8")

        result = deliver_webhook(
            self.repo,
            self.delivery["id"],
            transport=transport,
            resolver=self.resolver,
            now=1700000000.0,
        )
        self.assertEqual(result["outcome"], "delivered")
        self.assertEqual(len(server.received), 1)
        received = server.received[0]
        self.assertTrue(received["verified"])
        payload = json.loads(received["body"])
        self.assertEqual(payload["type"], "memory.written")
        self.assertEqual(payload["payload"], {"hello": "world"})
        stored = self.repo.get_webhook_delivery(self.delivery["id"])
        self.assertEqual(stored["status"], "delivered")
        self.assertEqual(stored["response_code"], 200)
        self.assertEqual(stored["attempt"], 1)
        self.assertIsNotNone(stored["delivered_at"])

    def test_mutated_body_fails_at_the_receiver_for_real(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
        server.received = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        header = signature_header(SECRET, b'{"hello":"world"}', timestamp=TS)
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/hook",
            data=b'{"hello":"World"}',
            headers={"X-Lares-Signature": header},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(raised.exception.code, 400)
        self.assertFalse(server.received[0]["verified"])

    def test_5xx_retries_with_jittered_backoff_then_dead_letters(self):
        transport = _SequenceTransport([500, 503, 500])
        outcomes = []
        now = 1000.0
        for _ in range(3):
            result = deliver_webhook(
                self.repo,
                self.delivery["id"],
                transport=transport,
                resolver=self.resolver,
                now=now,
                max_attempts=3,
                jitter=lambda: 1.0,
            )
            outcomes.append(result)
            if result["outcome"] != "retry":
                break
            now = result["delivery"]["next_attempt_at"]
        self.assertEqual(
            [result["outcome"] for result in outcomes],
            ["retry", "retry", "dead_letter"],
        )
        self.assertEqual([result["delay"] for result in outcomes[:2]], [2.0, 4.0])
        stored = self.repo.get_webhook_delivery(self.delivery["id"])
        self.assertEqual(stored["status"], "dead_letter")
        self.assertEqual(stored["attempt"], 3)
        self.assertIsNone(stored["next_attempt_at"])
        self.assertEqual(stored["response_code"], 500)
        self.assertEqual(len(transport.calls), 3)

    def test_4xx_except_429_dead_letters_after_the_first_attempt(self):
        transport = _SequenceTransport([404])
        result = deliver_webhook(
            self.repo,
            self.delivery["id"],
            transport=transport,
            resolver=self.resolver,
            now=1000.0,
            max_attempts=3,
        )
        self.assertEqual(result["outcome"], "dead_letter")
        stored = self.repo.get_webhook_delivery(self.delivery["id"])
        self.assertEqual((stored["status"], stored["attempt"]), ("dead_letter", 1))
        self.assertEqual(len(transport.calls), 1)

        self.repo.append_event(
            {
                "id": "evt_429",
                "type": "memory.written",
                "payload": {"retry": True},
                "created_at": 1.0,
            }
        )
        second = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_1", "event_id": "evt_429", "created_at": 1.0}
        )
        transport = _SequenceTransport([429])
        result = deliver_webhook(
            self.repo,
            second["id"],
            transport=transport,
            resolver=self.resolver,
            now=1000.0,
            max_attempts=3,
            jitter=lambda: 1.0,
        )
        self.assertEqual(result["outcome"], "retry")
        self.assertEqual(result["delay"], 2.0)

    def test_ssrf_guard_runs_at_send_time_even_for_old_endpoints(self):
        self.repo.save_webhook_endpoint(
            {
                "id": "whe_loopback",
                "tenant_id": "default",
                "url": "https://127.0.0.1/hook",
                "secret": SECRET,
                "events": ["*"],
                "active": True,
                "created_at": 1.0,
            }
        )
        delivery = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_loopback", "event_id": self.event["id"]}
        )
        transport = _SequenceTransport([200])
        result = deliver_webhook(
            self.repo,
            delivery["id"],
            transport=transport,
            now=1000.0,
        )
        self.assertEqual(result["outcome"], "dead_letter")
        self.assertIn("not public", result["error"])
        self.assertEqual(transport.calls, [])
        self.assertEqual(
            self.repo.get_webhook_delivery(delivery["id"])["status"], "dead_letter"
        )

    def test_private_answer_at_send_time_is_refused(self):
        self.repo.save_webhook_endpoint(
            {
                "id": "whe_internal",
                "tenant_id": "default",
                "url": "https://internal.example.com/hook",
                "secret": SECRET,
                "events": ["*"],
                "active": True,
                "created_at": 1.0,
            }
        )
        delivery = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_internal", "event_id": self.event["id"]}
        )
        result = deliver_webhook(
            self.repo,
            delivery["id"],
            transport=_SequenceTransport([200]),
            resolver=resolver({"internal.example.com": ["10.1.2.3"]}),
            now=1000.0,
        )
        self.assertEqual(result["outcome"], "dead_letter")
        self.assertIn("10.1.2.3", result["error"])

    def test_a_rebinding_resolver_is_asked_once_and_the_public_pin_is_used(self):
        calls = []
        transport = _SequenceTransport([200])
        result = deliver_webhook(
            self.repo, self.delivery["id"], transport=transport,
            resolver=rebinding(calls), now=1000.0,
        )
        self.assertEqual(result["outcome"], "delivered")
        self.assertEqual(calls, ["hooks.example.com"])
        self.assertEqual(transport.calls[0]["pinned"], "93.184.216.34")

    def test_a_retry_reuses_the_pinned_address_without_resolving_again(self):
        calls = []
        transport = _SequenceTransport([500, 200])
        job = {
            "payload": {
                "delivery_id": self.delivery["id"],
                "max_attempts": 3,
            },
            "tenant_id": "default",
        }
        first = process_delivery_job(
            self.repo, job, transport=transport, resolver=rebinding(calls),
            now=1000.0, jitter=lambda: 1.0,
        )
        self.assertEqual(first["outcome"], "retry")
        self.assertEqual(first["pinned_address"], "93.184.216.34")
        pending = [
            row for row in self.repo.list_jobs(status="pending")
            if (row.get("payload") or {}).get("delivery_id") == self.delivery["id"]
        ][0]
        second = process_delivery_job(
            self.repo, pending, transport=transport, resolver=rebinding(calls),
            now=first["delivery"]["next_attempt_at"],
        )
        self.assertEqual(second["outcome"], "delivered")
        self.assertEqual(calls, ["hooks.example.com"])
        self.assertEqual(
            [call["pinned"] for call in transport.calls],
            ["93.184.216.34", "93.184.216.34"],
        )

    def test_replay_keeps_the_delivery_id_and_idempotency_key(self):
        transport = _SequenceTransport([500])
        deliver_webhook(
            self.repo,
            self.delivery["id"],
            transport=transport,
            resolver=self.resolver,
            now=1000.0,
            max_attempts=1,
        )
        self.assertEqual(
            self.repo.get_webhook_delivery(self.delivery["id"])["status"],
            "dead_letter",
        )
        replayed = replay_delivery(self.repo, self.delivery["id"], now=2000.0)
        self.assertEqual(replayed["delivery"]["id"], self.delivery["id"])
        self.assertEqual(
            replayed["delivery"]["idempotency_key"],
            self.delivery["idempotency_key"],
        )
        self.assertEqual(replayed["delivery"]["status"], "pending")
        self.assertEqual(replayed["delivery"]["attempt"], 0)
        self.assertEqual(replayed["delivery"]["replay_count"], 1)

        job = self.repo.claim_job(2000.0)
        self.assertEqual(job["type"], "webhook_delivery")
        self.assertEqual(job["payload"]["delivery_id"], self.delivery["id"])
        result = process_delivery_job(
            self.repo,
            job,
            transport=_SequenceTransport([200]),
            resolver=self.resolver,
            now=2000.0,
        )
        self.assertEqual(result["outcome"], "delivered")
        self.assertEqual(
            self.repo.get_webhook_delivery(self.delivery["id"])["status"],
            "delivered",
        )

    def test_replay_since_only_requeues_dead_letters_after_the_cutoff(self):
        old = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_1", "event_id": "evt_old", "created_at": 1.0}
        )
        new = self.repo.create_webhook_delivery(
            {"endpoint_id": "whe_1", "event_id": "evt_new", "created_at": 5.0}
        )
        for delivery in (old, new):
            self.repo.update_webhook_delivery(
                delivery["id"], status="dead_letter", attempt=3
            )
        replayed = replay_since(self.repo, 3.0, now=10.0)
        self.assertEqual([row["delivery"]["id"] for row in replayed], [new["id"]])
        self.assertEqual(
            self.repo.get_webhook_delivery(old["id"])["status"], "dead_letter"
        )
        self.assertEqual(
            self.repo.get_webhook_delivery(new["id"])["status"], "pending"
        )

    def test_audit_reports_endpoints_failures_dlq_and_replays(self):
        self.repo.update_webhook_delivery(
            self.delivery["id"],
            status="dead_letter",
            response_code=500,
            response_snippet="boom",
            attempt=3,
        )
        replay_delivery(self.repo, self.delivery["id"], now=2000.0)
        audit = webhook_audit(self.repo, tenant_id="default")
        self.assertEqual(len(audit["endpoints"]), 1)
        self.assertEqual(audit["active_endpoints"], 1)
        # Operator output is public: neither the signing secret nor its hash.
        self.assertNotIn("secret", audit["endpoints"][0])
        self.assertNotIn("secret_hash", audit["endpoints"][0])
        self.assertEqual(
            audit["endpoints"][0]["url"], "https://hooks.example.com/hook"
        )
        self.assertEqual(audit["replay_count"], 1)
        self.assertEqual(audit["deliveries"], 1)
        self.assertEqual(audit["dlq_depth"], 0)
        self.assertEqual(audit["failures"], 0)


class WebhookCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        repo = SqliteRepository(self.path)
        repo.save_webhook_endpoint(
            {
                "id": "whe_cli",
                "tenant_id": "default",
                "url": "https://hooks.example.com/cli",
                "secret": SECRET,
                "events": ["*"],
                "active": True,
                "created_at": 1.0,
            }
        )
        event = repo.append_event(
            {"type": "memory.written", "payload": {}, "created_at": 1.0}
        )
        delivery = repo.create_webhook_delivery(
            {"endpoint_id": "whe_cli", "event_id": event["id"], "created_at": 1.0}
        )
        repo.update_webhook_delivery(
            delivery["id"],
            status="dead_letter",
            attempt=3,
            response_code=500,
            response_snippet="boom",
        )
        self.delivery_id = delivery["id"]
        repo.close()
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}

    def _run(self, argv):
        buffer = io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(buffer):
            code = cli.main(argv)
        return code, buffer.getvalue()

    def test_webhooks_help_lists_replay(self):
        code, output = self._run(["webhooks"])
        self.assertEqual(code, 2)
        self.assertIn("replay", output)

    def test_replay_requeues_the_same_delivery(self):
        code, output = self._run(
            ["webhooks", "replay", "--delivery", self.delivery_id]
        )
        self.assertEqual(code, 0, output)
        self.assertIn(self.delivery_id, output)
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        stored = repo.get_webhook_delivery(self.delivery_id)
        self.assertEqual((stored["status"], stored["attempt"]), ("pending", 0))
        jobs = [
            job
            for job in repo.list_jobs(limit=10, status="pending")
            if job["type"] == "webhook_delivery"
        ]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["delivery_id"], self.delivery_id)

    def test_audit_webhooks_json_reports_dlq(self):
        code, output = self._run(["audit", "webhooks", "--json"])
        self.assertEqual(code, 0, output)
        audit = json.loads(output)
        self.assertEqual(audit["dlq_depth"], 1)
        self.assertEqual(audit["failures"], 1)
        self.assertEqual(audit["active_endpoints"], 1)
        self.assertEqual(audit["replay_count"], 0)


if __name__ == "__main__":
    unittest.main()
