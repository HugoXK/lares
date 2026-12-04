"""#20 controls: do-not-remember primitives and the #300 undo window."""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.auth import (
    ControlTokenExpired,
    ControlTokenInvalid,
    authenticate,
    sign_control,
    verify_control,
)
from lares.controls import (
    UNDO_EXPIRED,
    UNDO_NOTHING,
    UNDO_WINDOW_SECONDS,
    UndoError,
    normalize_pattern,
    pattern_matches,
    pattern_tokens,
    pattern_warning,
    undo_last_write,
    write_memory,
)
from lares.memory import Memory, new_memory, tombstone
from lares.repository import InMemoryRepository, SqliteRepository


class ControlTokenTests(unittest.TestCase):
    """#358: the ``c1.`` token a bulk preview hands back, and nothing more."""

    def test_a_signed_token_round_trips_its_payload(self):
        token, expires_at = sign_control(
            {"op": "patch", "ids": ["mem_a", "mem_b"]}, "secret", ttl=60, now=1000
        )
        self.assertTrue(token.startswith("c1."))
        self.assertEqual(expires_at, 1060)
        claims = verify_control(token, "secret", now=1001)
        self.assertEqual(claims["op"], "patch")
        self.assertEqual(claims["ids"], ["mem_a", "mem_b"])
        self.assertEqual((claims["iat"], claims["exp"]), (1000, 1060))

    def test_the_ttl_is_set_by_the_signer_not_the_payload(self):
        token, expires_at = sign_control(
            {"op": "delete", "exp": 9999999999}, "secret", ttl=30, now=1000
        )
        self.assertEqual(expires_at, 1030)
        self.assertEqual(verify_control(token, "secret", now=1000)["exp"], 1030)

    def test_a_tampered_body_fails_the_signature(self):
        token, _ = sign_control({"op": "patch", "ids": ["mem_a"]}, "secret", now=1000)
        prefix, body, signature = token.split(".")
        forged = prefix + "." + body[:-2] + ("AA" if body[-2:] != "AA" else "BB") + "."
        forged += signature
        with self.assertRaises(ControlTokenInvalid) as caught:
            verify_control(forged, "secret", now=1001)
        self.assertEqual(
            (caught.exception.status, caught.exception.code), (400, "invalid_token")
        )

    def test_a_token_signed_with_another_secret_is_invalid(self):
        token, _ = sign_control({"op": "patch"}, "secret", now=1000)
        with self.assertRaises(ControlTokenInvalid):
            verify_control(token, "another-secret", now=1000)

    def test_an_expired_token_raises_its_own_error(self):
        token, _ = sign_control({"op": "patch"}, "secret", ttl=30, now=1000)
        with self.assertRaises(ControlTokenExpired) as caught:
            verify_control(token, "secret", now=1031)
        self.assertEqual(
            (caught.exception.status, caught.exception.code), (410, "preview_expired")
        )
        self.assertNotIsInstance(caught.exception, ControlTokenInvalid)

    def test_a_malformed_token_is_invalid(self):
        for bad in ("", "nope", "c1.only-two", "c1.a.b.c", "v1.a.b"):
            with self.subTest(token=bad):
                with self.assertRaises(ControlTokenInvalid):
                    verify_control(bad, "secret", now=1000)

    def test_a_control_token_never_authenticates(self):
        token, _ = sign_control({"sub": "admin", "roles": ["admin"]}, "secret", now=1000)
        with self.assertRaises(Exception) as caught:
            authenticate(
                {"Authorization": "Bearer " + token}, auth_secret="secret"
            )
        self.assertEqual(getattr(caught.exception, "status", None), 401)


class PatternNormalizeTests(unittest.TestCase):
    def test_normalise_folds_case_and_whitespace_idempotently(self):
        once = normalize_pattern("  My\t  Address  ")
        self.assertEqual(once, "my address")
        self.assertEqual(normalize_pattern(once), once)

    def test_empty_input_normalises_to_empty(self):
        for value in ("", "   ", None):
            self.assertEqual(normalize_pattern(value), "")


class PatternTokenTests(unittest.TestCase):
    def test_tokens_are_content_words_through_the_retrieval_stemmer(self):
        self.assertEqual(pattern_tokens("My Emails"), {"email"})
        self.assertEqual(pattern_tokens("medications"), {"medication"})
        self.assertEqual(pattern_tokens("the"), set())

    def test_matching_is_token_boundary_not_substring(self):
        self.assertTrue(pattern_matches("tea", "I prefer tea over coffee."))
        self.assertFalse(pattern_matches("tea", "I have a teapot."))
        self.assertTrue(pattern_matches("my address", "My address is 12 Example Street."))
        self.assertFalse(pattern_matches("my address", "I moved to Kyoto last spring."))

    def test_stopword_only_pattern_matches_nothing_instead_of_everything(self):
        self.assertFalse(pattern_matches("the", "the answer is tea"))


class PatternWarningTests(unittest.TestCase):
    def test_broad_or_empty_patterns_warn_instead_of_raising(self):
        for pattern in ("my", "the", "  ", "tea"):
            warning = pattern_warning(pattern)
            self.assertIsInstance(warning, str, pattern)
            self.assertTrue(warning.strip(), pattern)

    def test_a_specific_pattern_has_no_warning(self):
        self.assertIsNone(pattern_warning("my address"))
        self.assertIsNone(pattern_warning("medication schedule"))


class UndoWindowTests(unittest.TestCase):
    """A write is reversible for 24h, decided from an injected clock."""

    def setUp(self):
        self.repo = InMemoryRepository()
        self.seed = new_memory(
            "fact",
            "I adopted a cat named Miso.",
            importance=0.7,
            confidence=0.9,
            meta={"character_id": "char_miso", "source": "seed"},
        )
        self.repo.save_memory(self.seed)
        self.seed_state = self.repo.get_memory(self.seed.id).to_dict()

    def _overwrite(self, at):
        replaced = Memory.from_dict(copy.deepcopy(self.seed_state))
        replaced.text = "I gave Miso away."
        replaced.status = "superseded"
        replaced.meta = {"character_id": "char_miso", "source": "overwrite"}
        write_memory(self.repo, replaced, now=at)
        return replaced

    def test_window_is_a_named_24_hour_constant(self):
        self.assertEqual(UNDO_WINDOW_SECONDS, 24 * 3600)

    def test_restore_direction_puts_value_status_and_meta_back(self):
        self._overwrite(1_000.0)

        result = undo_last_write(self.repo, now=1_000.0 + 3_599)

        self.assertEqual(result["action"], "restore")
        restored = self.repo.get_memory(self.seed.id).to_dict()
        self.assertEqual(restored, self.seed_state)
        self.assertEqual(len(self.repo.list_memories(include_all=True)), 1)

    def test_delete_direction_removes_a_created_record(self):
        repo = InMemoryRepository()
        memory = new_memory("fact", "A brand new fact.")

        write_memory(repo, memory, now=2_000.0)
        self.assertEqual(len(repo.list_memories(include_all=True)), 1)

        result = undo_last_write(repo, now=2_001.0)

        self.assertEqual(result["action"], "delete")
        self.assertIsNone(repo.get_memory(memory.id))
        self.assertEqual(repo.list_memories(include_all=True), [])

    def test_undo_leaves_one_audit_trace_entry(self):
        self._overwrite(1_000.0)

        result = undo_last_write(self.repo, now=1_001.0)

        event = self.repo.list_events(limit=10)[0]
        self.assertEqual(event["id"], result["trace"]["id"])
        self.assertEqual(event["type"], "memory.undone")
        self.assertEqual(event["payload"]["memory_id"], self.seed.id)
        self.assertEqual(event["payload"]["action"], "restore")

    def test_23_59_59_after_the_write_is_inside_the_window(self):
        self._overwrite(1_000.0)
        undo_last_write(self.repo, now=1_000.0 + 86_399)
        self.assertEqual(
            self.repo.get_memory(self.seed.id).text, self.seed_state["text"]
        )

    def test_24_00_01_after_the_write_is_outside_and_changes_nothing(self):
        replaced = self._overwrite(1_000.0)

        with self.assertRaises(UndoError) as caught:
            undo_last_write(self.repo, now=1_000.0 + 86_401)

        self.assertEqual(caught.exception.code, UNDO_EXPIRED)
        kept = self.repo.get_memory(self.seed.id)
        self.assertEqual(kept.text, replaced.text)
        self.assertEqual(self.repo.list_events(limit=5), [])

    def test_nothing_to_undo_is_an_explicit_error_code(self):
        empty = InMemoryRepository()
        with self.assertRaises(UndoError) as caught:
            undo_last_write(empty, now=10.0)
        self.assertEqual(caught.exception.code, UNDO_NOTHING)
        self.assertFalse(caught.exception.to_dict()["ok"])

    def test_two_consecutive_undos_do_not_revert_the_same_write_twice(self):
        self._overwrite(1_000.0)
        undo_last_write(self.repo, now=1_001.0)
        after_first = self.repo.get_memory(self.seed.id).to_dict()

        with self.assertRaises(UndoError) as caught:
            undo_last_write(self.repo, now=1_002.0)

        self.assertEqual(caught.exception.code, UNDO_NOTHING)
        self.assertEqual(self.repo.get_memory(self.seed.id).to_dict(), after_first)
        undone = [
            row
            for row in self.repo.list_events(limit=10)
            if row["type"] == "memory.undone"
        ]
        self.assertEqual(len(undone), 1)

    def test_a_soft_delete_is_undone_by_restoring_its_previous_status(self):
        write_memory(self.repo, self.seed, now=1_000.0)
        tombstone(self.seed, now=3_000.0)
        self.repo.save_memory(self.seed)

        undo_last_write(self.repo, now=3_001.0)

        restored = self.repo.get_memory(self.seed.id)
        self.assertEqual(restored.status, "active")
        self.assertEqual(restored.to_dict(), self.seed_state)


class UndoPersistenceTests(unittest.TestCase):
    def test_sqlite_round_trip_removes_a_created_record(self):
        repository = SqliteRepository(":memory:")
        try:
            memory = new_memory("fact", "I adopted a cat named Miso.")
            write_memory(repository, memory, now=5_000.0)

            result = undo_last_write(repository, now=5_100.0)

            self.assertEqual(result["action"], "delete")
            self.assertIsNone(repository.get_memory(memory.id))
            self.assertEqual(repository.list_events(limit=5)[0]["type"], "memory.undone")
        finally:
            repository.close()


class MemoryUndoCliTests(unittest.TestCase):
    def test_cli_undo_with_nothing_to_undo_is_an_explicit_error(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(
            os.environ, {"LARES_DATABASE_URL": "memory"}, clear=False
        ), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(["memory", "undo"])

        self.assertEqual(code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("undo_nothing", stderr.getvalue())

    def test_cli_undo_removes_a_record_written_through_the_database(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "lares.db")
            repository = SqliteRepository(path)
            memory = new_memory("fact", "I adopted a cat named Miso.")
            write_memory(repository, memory)
            repository.close()

            stdout = io.StringIO()
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
                stdout
            ):
                code = cli.main(["memory", "undo", "--json"])

            self.assertEqual(code, 0, stdout.getvalue())
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["action"], "delete")
            self.assertEqual(payload["memory_id"], memory.id)
            repository = SqliteRepository(path)
            try:
                self.assertIsNone(repository.get_memory(memory.id))
            finally:
                repository.close()


if __name__ == "__main__":
    unittest.main()
