"""P07a idempotency v2: reserve-or-replay, in-flight 409, byte-exact replay."""

import hashlib
import http.client
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock

from lares.app import App
from lares.config import Config
from lares.maintenance import run_maintenance
from lares.repository import (
    MIGRATION_STEPS,
    SCHEMA_V1,
    SCHEMA_VERSION,
    SqliteRepository,
    migration_checksum,
)
from lares.server import LaresServer


class IdempotencyReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")

    def _serve(self, **config_kwargs):
        config_kwargs.setdefault("idempotency_ttl", 3600)
        config_kwargs.setdefault("idempotency_lease", 5.0)
        self.config = Config(
            database_url="sqlite:///" + self.path, **config_kwargs
        )
        self.repo = SqliteRepository(self.path)
        self.app = App(repository=self.repo)
        self.server = LaresServer(self.app, config=self.config, port=0)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]

    def _request_raw(self, method, path, body, key=None):
        raw = body.encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Idempotency-Key"] = key
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request(method, path, body=raw, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        status = response.status
        response_headers = dict(response.getheaders())
        connection.close()
        return status, payload, response_headers

    def _counting_dispatch(self, delay=0.0, path_suffix=None):
        counter = {"n": 0}
        original = self.app.dispatch

        def dispatch(method, path, body=None, headers=None):
            # Setup calls go through the same hook; only the path under test
            # counts as a handler run.
            if path_suffix is None or path.endswith(path_suffix):
                counter["n"] += 1
            if delay:
                time.sleep(delay)
            return original(method, path, body, headers)

        self.app.dispatch = dispatch
        return counter

    def test_concurrent_duplicate_is_refused_not_doubled(self):
        self._serve()
        counter = self._counting_dispatch(delay=0.5, path_suffix="/messages")
        character = json.loads(
            self._request_raw(
                "POST",
                "/v1/characters",
                json.dumps(
                    {
                        "name": "Aurelia",
                        "description": "A quiet archivist.",
                        "personality": "Warm.",
                        "system_prompt": "You are Aurelia.",
                        "greeting": "You're back.",
                    }
                ),
            )[1]
        )
        conversation = json.loads(
            self._request_raw(
                "POST",
                "/v1/conversations",
                json.dumps({"character_id": character["id"]}),
            )[1]
        )
        path = f"/v1/conversations/{conversation['id']}/messages"
        body = json.dumps({"text": "One cup of tea, please."})
        results = []
        barrier = threading.Barrier(2)

        def call():
            barrier.wait()
            results.append(self._request_raw("POST", path, body, key="same-key"))

        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)

        statuses = sorted(result[0] for result in results)
        self.assertEqual(statuses, [200, 409])
        refused = [result for result in results if result[0] == 409][0]
        self.assertEqual(
            json.loads(refused[1]),
            {
                "error": {
                    "code": "idempotency_in_progress",
                    "message": "another request with this Idempotency-Key is still in progress",
                }
            },
        )
        self.assertGreaterEqual(int(refused[2]["Retry-After"]), 1)
        self.assertEqual(counter["n"], 1)

    def test_replay_is_byte_exact_and_does_not_run_the_handler(self):
        self._serve()
        counter = self._counting_dispatch()
        body = json.dumps({"user_id": "u1", "amount": 4.99, "sku": "coins.small"})

        first = self._request_raw("POST", "/v1/billing/coins", body, key="replay-key")
        second = self._request_raw("POST", "/v1/billing/coins", body, key="replay-key")

        self.assertEqual(first[0], 201)
        self.assertEqual(second[0], first[0])
        self.assertEqual(second[1], first[1])
        self.assertEqual(second[2]["Content-Type"], first[2]["Content-Type"])
        self.assertEqual(second[2]["Idempotent-Replayed"], "true")
        self.assertEqual(counter["n"], 1)

    def test_a_tool_write_replay_does_not_write_twice(self):
        self._serve()
        character = json.loads(
            self._request_raw(
                "POST", "/v1/characters", json.dumps({"name": "Aurelia"})
            )[1]
        )
        conversation_id = "conv_tool_idem"
        self.repo.save_conversation(
            {
                "id": conversation_id,
                "character_id": character["id"],
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "default",
            }
        )
        self.repo.append_message(
            {
                "id": "msg_tool_idem",
                "conversation_id": conversation_id,
                "role": "user",
                "text": "I like jasmine tea",
                "turn": 1,
                "sequence": 2,
                "engine": None,
                "created_at": 1.0,
                "meta": {},
            }
        )
        text = "My favourite tea is jasmine"
        body = json.dumps(
            {
                "character_id": character["id"],
                "kind": "preference",
                "text": text,
                "source_turn": 1,
                "evidence": {"turn": 1, "start": 0, "end": len(text), "text": text},
            }
        )
        first = self._request_raw("POST", "/v1/tools/memory/write", body, key="tool-key")
        second = self._request_raw("POST", "/v1/tools/memory/write", body, key="tool-key")
        self.assertEqual(first[0], 200)
        self.assertEqual(json.loads(first[1])["decision"], "written")
        self.assertEqual(second[1], first[1])
        self.assertEqual(second[2]["Idempotent-Replayed"], "true")
        self.assertEqual(len(self.app.repo.list_memories(character["id"])), 1)

    def test_an_expired_lease_is_taken_over_not_refused_forever(self):
        self._serve(idempotency_lease=0.1)
        with mock.patch.dict(
            os.environ, {"LARES_IDEMPOTENCY_LEASE": "0.1", "LARES_IDEMPOTENCY_TTL": "10"}
        ):
            env_config = Config.from_env()
        self.assertEqual(env_config.idempotency_lease, 0.1)
        counter = self._counting_dispatch()
        body = json.dumps({"user_id": "u1", "amount": 4.99})
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        reserved = self.repo.begin_idempotency(
            "lease-key",
            "POST",
            "/v1/billing/coins",
            digest,
            ttl=3600,
            lease=0.1,
            owner="previous-owner",
        )
        self.assertEqual(reserved["outcome"], "owner")
        time.sleep(0.2)

        status, _, _ = self._request_raw("POST", "/v1/billing/coins", body, key="lease-key")

        self.assertEqual(status, 201)
        row = self.repo.get_idempotency("lease-key")
        self.assertEqual(row["state"], "completed")
        self.assertNotEqual(row["owner"], "previous-owner")
        self.assertEqual(counter["n"], 1)

    def _make_v8_database(self):
        connection = sqlite3.connect(self.path)
        connection.executescript(SCHEMA_V1)
        connection.execute(
            "CREATE TABLE schema_migrations ("
            "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL, checksum TEXT)"
        )
        for version in range(1, 9):
            if version > 1:
                for statement in MIGRATION_STEPS[version]:
                    connection.executescript(statement)
            connection.execute(
                "INSERT INTO schema_migrations VALUES (?, ?, ?)",
                (version, time.time(), migration_checksum(MIGRATION_STEPS[version])),
            )
        return connection

    def test_a_v8_database_is_upgraded_and_legacy_rows_replay(self):
        key = "legacy-key"
        connection = self._make_v8_database()
        connection.execute(
            "INSERT INTO idempotency_keys "
            "(key, method, path, status, response, created_at, body_hash, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                "POST",
                "/v1/billing/coins",
                201,
                json.dumps({"legacy": True}),
                time.time(),
                "",
                time.time() + 3600,
            ),
        )
        connection.commit()
        connection.close()

        self._serve()

        self.assertEqual(self.repo.schema_version(), SCHEMA_VERSION)
        row = self.repo.get_idempotency(key)
        self.assertEqual(row["state"], "completed")
        self.assertEqual(row["status_code"], 201)
        status, payload, headers = self._request_raw(
            "POST",
            "/v1/billing/coins",
            json.dumps({"user_id": "u1", "amount": 4.99}),
            key=key,
        )
        self.assertEqual(status, 201)
        self.assertEqual(json.loads(payload), {"legacy": True})
        self.assertEqual(headers["Idempotent-Replayed"], "true")

    def test_a_5xx_response_is_retried_not_replayed(self):
        self._serve()
        calls = {"n": 0}
        original = self.app.dispatch

        def dispatch(method, path, body=None, headers=None):
            if path.endswith("/billing/coins"):
                calls["n"] += 1
                if calls["n"] == 1:
                    return 500, {
                        "error": {"code": "internal_error", "message": "transient"}
                    }
            return original(method, path, body, headers)

        self.app.dispatch = dispatch
        body = json.dumps({"user_id": "u1", "amount": 4.99, "sku": "coins.small"})

        first = self._request_raw("POST", "/v1/billing/coins", body, key="retry-500")
        second = self._request_raw("POST", "/v1/billing/coins", body, key="retry-500")

        self.assertEqual(first[0], 500)
        self.assertEqual(second[0], 201)
        self.assertNotIn("Idempotent-Replayed", second[2])
        self.assertEqual(calls["n"], 2)
        self.assertEqual(self.repo.get_idempotency("retry-500")["state"], "completed")

    def test_the_takeover_loser_is_told_in_flight_not_handed_status_zero(self):
        self._serve()
        digest = hashlib.sha256(b"{}").hexdigest()
        reserved = self.repo.begin_idempotency(
            "race-key",
            "POST",
            "/v1/billing/coins",
            digest,
            ttl=3600,
            lease=0.05,
            owner="A",
        )
        self.assertEqual(reserved["outcome"], "owner")
        time.sleep(0.1)

        winner = self.repo._take_over_idempotency("race-key", "B", time.time() + 60)
        self.assertEqual(winner["outcome"], "owner")
        loser = self.repo._take_over_idempotency("race-key", "C", time.time() + 60)

        self.assertEqual(loser["outcome"], "in_flight")
        self.assertGreater(loser["retry_after"], 0)
        self.assertEqual(self.repo.get_idempotency("race-key")["state"], "in_flight")

    def test_a_partial_v10_column_set_is_completed_on_open(self):
        connection = self._make_v8_database()
        for statement in MIGRATION_STEPS[9]:
            connection.executescript(statement)
        connection.execute(
            "INSERT INTO schema_migrations VALUES (?, ?, ?)",
            (9, time.time(), migration_checksum(MIGRATION_STEPS[9])),
        )
        # A fixture that already carries the first new column but not the rest.
        connection.execute(
            "ALTER TABLE idempotency_keys ADD COLUMN state TEXT NOT NULL "
            "DEFAULT 'completed'"
        )
        connection.commit()
        connection.close()

        self._serve()

        self.assertEqual(self.repo.schema_version(), SCHEMA_VERSION)
        columns = {
            row["name"]
            for row in self.repo._fetchall("PRAGMA table_info(idempotency_keys)")
        }
        self.assertLessEqual(
            {
                "state",
                "status_code",
                "response_headers",
                "owner",
                "lease_expires_at",
                "completed_at",
            },
            columns,
        )

    def test_the_prune_path_drops_rows_past_the_ttl(self):
        self._serve(idempotency_ttl=10)
        counter = self._counting_dispatch()
        body = json.dumps({"user_id": "u1", "amount": 4.99})
        self._request_raw("POST", "/v1/billing/coins", body, key="ttl-key")
        self.repo._execute(
            "UPDATE idempotency_keys SET completed_at = ? WHERE key = ?",
            (time.time() - 100, "ttl-key"),
        )

        with mock.patch.dict(os.environ, {"LARES_IDEMPOTENCY_TTL": "10"}):
            report = run_maintenance(self.app, now=time.time(), retention_days=0)

        self.assertEqual(report.idempotency_pruned, 1)
        self.assertIsNone(self.repo.get_idempotency("ttl-key"))
        status, _, _ = self._request_raw("POST", "/v1/billing/coins", body, key="ttl-key")
        self.assertEqual(status, 201)
        self.assertEqual(counter["n"], 2)

    def test_an_overlong_idempotency_key_is_refused(self):
        self._serve()
        counter = self._counting_dispatch()
        body = json.dumps({"user_id": "u1", "amount": 4.99})
        key = "k" * 256

        status, payload, _ = self._request_raw(
            "POST", "/v1/billing/coins", body, key=key
        )

        self.assertEqual(status, 400)
        self.assertEqual(json.loads(payload)["error"]["code"], "bad_request")
        self.assertEqual(counter["n"], 0)
        self.assertIsNone(self.repo.get_idempotency(key))

    def test_maintenance_uses_the_ttl_attached_to_the_app(self):
        self._serve()
        body = json.dumps({"user_id": "u1", "amount": 4.99})
        self._request_raw("POST", "/v1/billing/coins", body, key="cfg-ttl")
        self.repo._execute(
            "UPDATE idempotency_keys SET completed_at = ? WHERE key = ?",
            (time.time() - 100, "cfg-ttl"),
        )
        self.app.config = Config(idempotency_ttl=10)

        with mock.patch.dict(os.environ, {"LARES_IDEMPOTENCY_TTL": "86400"}):
            report = run_maintenance(self.app, now=time.time(), retention_days=0)

        self.assertEqual(report.idempotency_pruned, 1)
        self.assertIsNone(self.repo.get_idempotency("cfg-ttl"))


if __name__ == "__main__":
    unittest.main()
