"""#627 (P61a-1): /ready names repository, custody, queue and mode honestly."""

import base64
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from lares.app import App
from lares.keyring import KEY_BYTES, Keyring
from lares.repository import OUTBOX_DEAD_LETTER_ATTEMPTS, SqliteRepository


def make_key(directory, tenant, *, key_id="kid-1"):
    key = os.urandom(KEY_BYTES)
    path = os.path.join(directory, tenant + ".key")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "key_id": key_id,
                "key": base64.b64encode(key).decode("ascii"),
                "created_at": 1.0,
            },
            handle,
        )
    os.chmod(path, 0o600)


def ready(app):
    status, payload = app.dispatch("GET", "/ready", None, {})
    if status not in (200, 503):
        raise AssertionError(payload)
    return status, payload


class ReadinessCheckTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.app.create_character({"name": "Aurelia"})

    def test_default_schema_is_ready_and_names_every_check(self):
        status, payload = ready(self.app)
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["mode"], "single-writer")
        self.assertEqual(
            set(payload["checks"]),
            {
                "repository",
                "keyring",
                "cipher",
                "extraction",
                "outbox",
                "mode",
                "model",
            },
        )
        self.assertEqual(payload["checks"]["repository"], {"status": "ok"})
        self.assertFalse(payload["checks"]["keyring"]["configured"])
        self.assertEqual(payload["checks"]["cipher"]["selected"], "dev")
        self.assertEqual(payload["checks"]["model"]["status"], "ok")

    def test_a_required_provider_that_resolved_to_the_demo_is_not_ready(self):
        app = App(model_required=True)
        status, payload = ready(app)
        self.assertEqual(status, 503)
        self.assertEqual(payload["status"], "not_ready")
        self.assertEqual(payload["checks"]["model"]["status"], "not_ready")
        self.assertIn("no model provider", payload["checks"]["model"]["detail"])

    def test_a_required_provider_with_a_real_gateway_is_ready(self):
        from lares.llm import OpenAICompatibleGateway

        app = App(
            model_required=True,
            gateway=OpenAICompatibleGateway(
                "https://provider.test/v1", "key", "model"
            ),
        )
        status, payload = ready(app)
        self.assertEqual(status, 200)
        self.assertEqual(payload["checks"]["model"]["status"], "ok")

    def test_a_configured_but_missing_key_directory_is_degraded_with_data(self):
        missing = os.path.join(tempfile.mkdtemp(), "not-here")
        with mock.patch.dict(os.environ, {"LARES_KEY_DIR": missing}):
            _, payload = ready(self.app)
        self.assertEqual(payload["status"], "degraded")
        self.assertEqual(payload["checks"]["keyring"]["status"], "degraded")
        self.assertIn("missing", payload["checks"]["keyring"]["detail"])

    def test_a_staged_shred_is_visible(self):
        directory = tempfile.mkdtemp()
        os.chmod(directory, 0o700)
        make_key(directory, "t1")
        Keyring(directory).stage_shred("t1")
        with mock.patch.dict(os.environ, {"LARES_KEY_DIR": directory}):
            _, payload = ready(self.app)
        self.assertEqual(payload["checks"]["keyring"]["staged_shreds"], 1)
        self.assertEqual(payload["status"], "degraded")

    def test_an_unknown_or_unwired_cipher_is_degraded(self):
        with mock.patch.dict(os.environ, {"LARES_CIPHER": "rot13"}):
            _, payload = ready(self.app)
        self.assertEqual(payload["checks"]["cipher"]["status"], "degraded")
        with mock.patch.dict(
            os.environ, {"LARES_CIPHER": "aead", "LARES_KEY_DIR": ""}
        ):
            _, payload = ready(self.app)
        self.assertEqual(payload["checks"]["cipher"]["status"], "degraded")

    def test_aead_without_an_adapter_never_claims_encryption(self):
        # #627 review: the row reported ``encrypts: true`` for
        # ``LARES_CIPHER=aead`` while ``build_cipher`` still returned the
        # plaintext ``DevCipher``, so an operator read a false green. The row
        # must describe the adapter the build actually returns.
        with mock.patch.dict(
            os.environ, {"LARES_CIPHER": "aead", "LARES_INSECURE_KEYS": "1"}
        ):
            _, payload = ready(self.app)
        cipher = payload["checks"]["cipher"]
        self.assertFalse(cipher["encrypts"])
        self.assertEqual(cipher["status"], "degraded")
        self.assertIn("LARES_KEY_DIR", cipher["detail"])

    def test_aead_with_a_keyring_reports_the_real_adapter(self):
        # #631: ``build_cipher`` was called without ``keyring=``, so a correctly
        # configured AEAD deployment still read ``adapter: none`` and
        # ``encrypts: false``. The row must report the adapter the runtime
        # would build from the same ``LARES_KEY_DIR``.
        directory = tempfile.mkdtemp()
        os.chmod(directory, 0o700)
        make_key(directory, "t1")
        with mock.patch.dict(
            os.environ, {"LARES_CIPHER": "aead", "LARES_KEY_DIR": directory}
        ):
            status, payload = ready(self.app)
        cipher = payload["checks"]["cipher"]
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(cipher["selected"], "aead")
        self.assertTrue(cipher["encrypts"])
        self.assertEqual(cipher["adapter"], "AesGcmCipher")

    def test_a_failing_repository_does_not_echo_its_error(self):
        # #627 review: the 503 body repeated the backend's connection error on
        # an unauthenticated endpoint.
        secret = "postgresql://lares:hunter2@10.0.0.7:55445/lares"
        self.app.repo = mock.Mock()
        self.app.repo.stats.side_effect = RuntimeError(secret)
        with self.assertLogs("lares.service", level="ERROR") as logs:
            status, payload = ready(self.app)
        self.assertEqual(status, 503)
        self.assertEqual(payload["status"], "not_ready")
        # #627 review F1: the 503 body is the documented shape, not the generic
        # error envelope, so a client parses `checks` from both 200 and 503.
        self.assertEqual(
            payload["checks"]["repository"],
            {"status": "not_ready", "detail": "repository check failed"},
        )
        self.assertEqual(payload["checks"]["outbox"]["status"], "not_ready")
        self.assertNotIn("hunter2", json.dumps(payload))
        self.assertNotIn("10.0.0.7", json.dumps(payload))
        self.assertNotIn("hunter2", "\n".join(logs.output))

    def test_an_unreadable_key_directory_is_logged_without_echoing_its_path(self):
        # #627 review F3: /ready needs no credential, so the configured key
        # directory cannot appear in the body of a degraded answer.
        directory = tempfile.mkdtemp()
        os.chmod(directory, 0o000)
        self.addCleanup(os.chmod, directory, 0o700)
        with mock.patch.dict(os.environ, {"LARES_KEY_DIR": directory}):
            with self.assertLogs("lares.service", level="ERROR") as logs:
                status, payload = ready(self.app)
        self.assertEqual(status, 200)
        keyring = payload["checks"]["keyring"]
        self.assertEqual(keyring["status"], "degraded")
        self.assertEqual(keyring["detail"], "keyring check failed")
        self.assertNotIn(directory, json.dumps(payload))
        self.assertIn("PermissionError", "\n".join(logs.output))

    def test_a_mistyped_outbox_threshold_degrades_instead_of_a_500(self):
        # #627 review F4: a typo in one env var must not take /ready out.
        for variable in (
            "LARES_OUTBOX_LAG_WARN_SECONDS",
            "LARES_OUTBOX_MAX_ATTEMPTS",
        ):
            with self.subTest(variable=variable):
                with mock.patch.dict(os.environ, {variable: "abc"}):
                    status, payload = ready(self.app)
                self.assertEqual(status, 200)
                outbox = payload["checks"]["outbox"]
                self.assertEqual(outbox["status"], "degraded")
                self.assertIn(variable, outbox["detail"])

    def test_distributed_mode_is_degraded_on_a_process_local_repository(self):
        # #625 P07c-3: the process-local adapter cannot share frames or
        # leases, so distributed mode must say so rather than claim success.
        with mock.patch.dict(os.environ, {"LARES_MODE": "distributed"}):
            _, payload = ready(self.app)
        self.assertEqual(payload["mode"], "distributed")
        self.assertEqual(payload["checks"]["mode"]["status"], "degraded")
        self.assertIn("process-local", payload["checks"]["mode"]["detail"])
        self.assertEqual(payload["status"], "degraded")

    def test_distributed_mode_is_ready_on_a_durable_repository(self):
        directory = tempfile.mkdtemp()
        repository = SqliteRepository(os.path.join(directory, "lares.db"))
        self.addCleanup(repository.close)
        app = App(repository=repository)
        with mock.patch.dict(os.environ, {"LARES_MODE": "distributed"}):
            status, payload = ready(app)
        self.assertEqual(payload["mode"], "distributed")
        self.assertEqual(payload["checks"]["mode"]["status"], "ok")
        self.assertIn("shared", payload["checks"]["mode"]["detail"])
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ready")

    def test_an_unknown_mode_is_degraded(self):
        with mock.patch.dict(os.environ, {"LARES_MODE": "cluster"}):
            _, payload = ready(self.app)
        self.assertEqual(payload["checks"]["mode"]["status"], "degraded")
        self.assertIn("unknown", payload["checks"]["mode"]["detail"])

    def test_outbox_lag_and_dead_letters_are_degraded(self):
        event = self.app.repo.append_outbox_event(
            {
                "type": "memory.written",
                "payload": {"user_id": "u1"},
                "occurred_at": time.time() - 10_000,
            }
        )
        with mock.patch.dict(
            os.environ, {"LARES_OUTBOX_LAG_WARN_SECONDS": "60"}
        ):
            _, payload = ready(self.app)
        self.assertGreater(payload["checks"]["outbox"]["oldest_age"], 60)
        self.assertEqual(payload["status"], "degraded")
        for row in self.app.repo.outbox:
            if row["id"] == event["id"]:
                row["attempts"] = OUTBOX_DEAD_LETTER_ATTEMPTS
                row["last_error"] = "boom"
        _, payload = ready(self.app)
        self.assertEqual(payload["checks"]["outbox"]["dead_letter"], 1)

    def test_dead_letter_budget_follows_the_dispatchers_max_attempts(self):
        # #627 review F2: `lares outbox --max-attempts 3` will never claim a row
        # at 3 attempts, so /ready must count it as dead rather than pending.
        event = self.app.repo.append_outbox_event(
            {
                "type": "memory.written",
                "payload": {"user_id": "u1"},
                "occurred_at": time.time(),
            }
        )
        for row in self.app.repo.outbox:
            if row["id"] == event["id"]:
                row["attempts"] = 3
                row["last_error"] = "boom"
        with mock.patch.dict(
            os.environ, {"LARES_OUTBOX_MAX_ATTEMPTS": "5"}
        ):
            _, payload = ready(self.app)
        self.assertEqual(payload["checks"]["outbox"]["dead_letter"], 0)
        with mock.patch.dict(
            os.environ, {"LARES_OUTBOX_MAX_ATTEMPTS": "3"}
        ):
            status, payload = ready(self.app)
        outbox = payload["checks"]["outbox"]
        self.assertEqual(outbox["dead_letter"], 1)
        self.assertEqual(outbox["max_attempts"], 3)
        self.assertEqual(payload["status"], "degraded")
        self.assertEqual(status, 200)


class OutboxBacklogSqliteTests(unittest.TestCase):
    def test_sqlite_backlog_matches_lifecycle(self):
        repo = SqliteRepository(
            os.path.join(tempfile.mkdtemp(prefix="lares-ready-"), "lares.db")
        )
        self.addCleanup(repo.close)
        event = repo.append_outbox_event(
            {"type": "memory.written", "payload": {"user_id": "u1"}}
        )
        backlog = repo.outbox_backlog()
        self.assertEqual(backlog["pending"], 1)
        self.assertEqual(backlog["dead_letter"], 0)
        self.assertIsNotNone(backlog["oldest_age"])
        repo._execute(
            "UPDATE outbox SET attempts = ?, last_error = ? WHERE id = ?",
            (OUTBOX_DEAD_LETTER_ATTEMPTS, "boom", event["id"]),
        )
        self.assertEqual(repo.outbox_backlog()["dead_letter"], 1)
        # #627 review F2: the same row is dead at a lower dispatcher budget.
        repo._execute(
            "UPDATE outbox SET attempts = ? WHERE id = ?", (3, event["id"])
        )
        self.assertEqual(repo.outbox_backlog()["dead_letter"], 0)
        self.assertEqual(repo.outbox_backlog(max_attempts=3)["dead_letter"], 1)
        repo._execute(
            "UPDATE outbox SET published_at = ? WHERE id = ?",
            (time.time(), event["id"]),
        )
        self.assertEqual(
            repo.outbox_backlog(),
            {"pending": 0, "dead_letter": 0, "oldest_age": None},
        )


if __name__ == "__main__":
    unittest.main()
