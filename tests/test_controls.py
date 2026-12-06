"""#20 controls: do-not-remember primitives and the #300 undo window."""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
import uuid
from unittest.mock import patch

from lares import cli
from lares.app import App
from lares.auth import (
    ControlTokenExpired,
    ControlTokenInvalid,
    authenticate,
    reset_principal,
    set_principal,
    sign_control,
    verify_control,
)
from lares.controls import (
    UNDO_EXPIRED,
    UNDO_NOTHING,
    UNDO_WINDOW_SECONDS,
    PatternOwnerError,
    UndoError,
    format_controls,
    match_topic,
    normalize_pattern,
    pattern_matches,
    pattern_owner,
    pattern_tokens,
    pattern_warning,
    restore_tombstone,
    run_controls_suite,
    soft_delete,
    undo_last_write,
    write_memory,
)
from lares.errors import ApiError
from lares.memory import Memory, new_memory, tokens, tombstone
from lares.repository import InMemoryRepository, SqliteRepository


def memory(text, *, status="active", created_at=1.0, keywords=None):
    return Memory(
        id="mem_" + uuid.uuid4().hex,
        kind="fact",
        text=text,
        keywords=list(keywords if keywords is not None else tokens(text)),
        created_at=created_at,
        status=status,
    )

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
        self.seed_state = self.repo.get_memory(self.seed.id, tenant_id=None).to_dict()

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
        restored = self.repo.get_memory(self.seed.id, tenant_id=None).to_dict()
        self.assertEqual(restored, self.seed_state)
        self.assertEqual(len(self.repo.list_memories(include_all=True)), 1)

    def test_delete_direction_removes_a_created_record(self):
        repo = InMemoryRepository()
        memory = new_memory("fact", "A brand new fact.")

        write_memory(repo, memory, now=2_000.0)
        self.assertEqual(len(repo.list_memories(include_all=True)), 1)

        result = undo_last_write(repo, now=2_001.0)

        self.assertEqual(result["action"], "delete")
        self.assertIsNone(repo.get_memory(memory.id, tenant_id=None))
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
            self.repo.get_memory(self.seed.id, tenant_id=None).text, self.seed_state["text"]
        )

    def test_24_00_01_after_the_write_is_outside_and_changes_nothing(self):
        replaced = self._overwrite(1_000.0)

        with self.assertRaises(UndoError) as caught:
            undo_last_write(self.repo, now=1_000.0 + 86_401)

        self.assertEqual(caught.exception.code, UNDO_EXPIRED)
        kept = self.repo.get_memory(self.seed.id, tenant_id=None)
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
        after_first = self.repo.get_memory(self.seed.id, tenant_id=None).to_dict()

        with self.assertRaises(UndoError) as caught:
            undo_last_write(self.repo, now=1_002.0)

        self.assertEqual(caught.exception.code, UNDO_NOTHING)
        self.assertEqual(self.repo.get_memory(self.seed.id, tenant_id=None).to_dict(), after_first)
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

        restored = self.repo.get_memory(self.seed.id, tenant_id=None)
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
            self.assertIsNone(repository.get_memory(memory.id, tenant_id=None))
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
                self.assertIsNone(repository.get_memory(memory.id, tenant_id=None))
            finally:
                repository.close()


class TopicTests(unittest.TestCase):
    def test_short_topic_uses_containment(self):
        memories = [
            memory("I prefer tea over coffee.", created_at=1.0),
            memory("I adopted a cat named Miso.", created_at=2.0),
        ]
        matched = match_topic(memories, "tea")
        self.assertEqual(len(matched), 1)
        self.assertIn("tea", matched[0]["text"])
        self.assertEqual(matched[0]["components"]["containment"], 1.0)
        self.assertGreaterEqual(matched[0]["score"], 0.34)

    def test_topic_skips_inactive_rows(self):
        memories = [
            memory("I prefer tea.", status="tombstoned"),
            memory("I moved to Kyoto.", created_at=2.0),
        ]
        matched = match_topic(memories, "Kyoto")
        self.assertEqual([row["text"] for row in matched], ["I moved to Kyoto."])

    def test_topic_limit(self):
        memories = [
            memory("I moved to Kyoto in spring.", created_at=1.0),
            memory("My Kyoto apartment has a garden.", created_at=3.0),
        ]
        matched = match_topic(memories, "Kyoto", limit=1)
        self.assertEqual(len(matched), 1)
        self.assertIn("Kyoto", matched[0]["text"])

    def test_optional_embedding_can_strengthen_a_match(self):
        target = memory("I moved to Kyoto last spring.")
        other = memory("I adopted a cat named Miso.")
        matched = match_topic(
            [target, other],
            "Kyoto",
            topic_vector=[1.0, 0.0],
            embeddings={target.id: [1.0, 0.0], other.id: [0.0, 1.0]},
        )
        self.assertEqual([row["id"] for row in matched], [target.id])
        self.assertEqual(matched[0]["components"]["dense"], 1.0)


class TombstoneTests(unittest.TestCase):
    def test_soft_delete_and_restore_roundtrip_exactly(self):
        item = memory("I prefer tea over coffee.")
        item.meta.update({"character_id": "lar_1", "revision": 4})
        before = copy.deepcopy(item.to_dict())
        soft_delete(item, token="token", now=10.0, actor="actor")
        self.assertEqual(item.status, "tombstoned")
        self.assertEqual(item.meta["undo_expires_at"], 10.0 + UNDO_WINDOW_SECONDS)
        self.assertTrue(restore_tombstone(item, now=10.0 + 60))
        self.assertEqual(item.to_dict(), before)

    def test_restore_refuses_after_window(self):
        item = memory("I prefer tea.")
        original = copy.deepcopy(item.to_dict())
        soft_delete(item, token="token", now=10.0)
        self.assertFalse(
            restore_tombstone(item, now=10.0 + UNDO_WINDOW_SECONDS + 1)
        )
        self.assertEqual(item.status, "tombstoned")
        self.assertNotEqual(item.to_dict(), original)

    def test_restore_refuses_non_tombstone(self):
        self.assertFalse(restore_tombstone(memory("active"), now=10.0))
        legacy = memory("legacy")
        legacy.status = "tombstoned"
        self.assertFalse(restore_tombstone(legacy, now=10.0))


class ControlsSuiteTests(unittest.TestCase):
    def test_suite_passes_and_reports_every_metric(self):
        report = run_controls_suite()
        self.assertTrue(report["passed"])
        self.assertEqual(report["cases"], 14)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["pattern_accuracy"], 1.0)
        self.assertEqual(report["undo_rate"], 1.0)
        self.assertGreater(report["true_positive"], 0)
        self.assertGreater(report["true_negative"], 0)

    def test_format_renders_status(self):
        text = format_controls(run_controls_suite())
        self.assertIn("controls", text)
        self.assertIn("result     PASS", text)


class PatternOwnerTests(unittest.TestCase):
    """The subject key has one producer, and it refuses what it cannot prove."""

    ALICE = {"sub": "alice", "tenant_id": "t1", "roles": ["member"]}

    def test_principal_subject_wins(self):
        self.assertEqual(pattern_owner(self.ALICE), "alice")
        self.assertEqual(pattern_owner(self.ALICE, "alice"), "alice")

    def test_admin_and_static_may_name_another_subject(self):
        admin = {"sub": "alice", "tenant_id": "t1", "roles": ["admin"]}
        static = {
            "sub": "alice",
            "tenant_id": "t1",
            "roles": ["member"],
            "mode": "static",
        }
        self.assertEqual(pattern_owner(admin, "bob"), "bob")
        self.assertEqual(pattern_owner(static, "bob"), "bob")

    def test_a_service_credential_may_name_the_subject_it_acts_for(self):
        # An API key's ``sub`` is ``apikey:<id>``, not a person: refusing it for
        # naming the conversation's owner would break every key-driven write.
        key = {
            "sub": "apikey:k1",
            "mode": "api_key",
            "roles": ["api_key"],
            "tenant_id": "t1",
            "scopes": ["memory:write"],
        }
        self.assertEqual(pattern_owner(key, "keeper"), "keeper")
        session = {"sub": "alice", "mode": "session", "roles": ["member"]}
        self.assertEqual(pattern_owner(session, "alice"), "alice")
        with self.assertRaises(PatternOwnerError):
            pattern_owner(session, "bob")

    def test_member_naming_another_subject_is_refused(self):
        with self.assertRaises(PatternOwnerError) as caught:
            pattern_owner(self.ALICE, "bob")
        self.assertEqual(caught.exception.code, "subject_mismatch")

    def test_noauth_keeps_the_requested_subject(self):
        self.assertEqual(pattern_owner({}, None), "keeper")
        self.assertEqual(pattern_owner({}, "bob"), "bob")
        # An empty id is absent, not a subject called "".
        self.assertEqual(pattern_owner({}, ""), "keeper")


class RuleReachabilityTests(unittest.TestCase):
    """A rule whose subject stopped existing must be visible as inert (#421)."""

    def setUp(self) -> None:
        self.app = App()
        self.character = self.app.create_character(
            {"name": "Ada", "system_prompt": "You are Ada."}
        )
        self.admin = {
            "sub": "root",
            "mode": "session",
            "roles": ["admin"],
            "tenant_id": "default",
        }
        self.member = {
            "sub": "alice",
            "mode": "session",
            "roles": ["member"],
            "tenant_id": "default",
        }
        self.token = None

    def tearDown(self) -> None:
        reset_principal(self.token)

    def as_principal(self, principal: dict) -> None:
        self.token = set_principal(principal)

    def rule_for(self, user_id: str, pattern: str = "tea") -> dict:
        self.as_principal(self.admin)
        return self.app.create_do_not_remember(
            {"pattern": pattern, "user_id": user_id}
        )["pattern"]

    def test_a_rule_reports_whether_its_subject_still_exists(self) -> None:
        self.rule_for("bob")
        # No conversation, no memory: the rule is stored but inert.
        listed = self.app.list_do_not_remember(all_subjects=True)
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["orphaned"], 1)
        self.assertFalse(listed["patterns"][0]["subject_present"])
        self.assertEqual(listed["subjects"], 1)

        self.as_principal(self.admin)
        self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        listed = self.app.list_do_not_remember(all_subjects=True)
        self.assertTrue(listed["patterns"][0]["subject_present"])
        self.assertEqual(listed["orphaned"], 0)

    def test_the_tenant_view_is_privileged(self) -> None:
        self.rule_for("bob")
        self.as_principal(self.member)
        self.assertEqual(self.app.list_do_not_remember()["count"], 0)
        with self.assertRaises(ApiError) as caught:
            self.app.list_do_not_remember(all_subjects=True)
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "subject_mismatch")

    def test_own_listing_stays_owner_scoped_and_present(self) -> None:
        self.as_principal(self.member)
        self.app.create_do_not_remember({"pattern": "coffee"})
        listed = self.app.list_do_not_remember()
        self.assertEqual(listed["count"], 1)
        self.assertTrue(listed["patterns"][0]["subject_present"])
        self.assertEqual(listed["orphaned"], 0)


class AdmissionOwnerTests(unittest.TestCase):
    """The write path asks the producer, so a rule can actually match."""

    # Tenancy is enforced before the owner is: the conversation is created in
    # the default tenant, so the principal has to speak for that tenant.
    ALICE = {"sub": "alice", "tenant_id": "default", "roles": ["member"]}
    BOB = {"sub": "bob", "tenant_id": "default", "roles": ["member"]}

    def setUp(self):
        # Built here rather than through `tests/test_app.make_app`: this module
        # has to run under `python3 -m unittest tests.test_controls`, where the
        # tests directory is not on the path.
        self.app = App()
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist who keeps the household's stories.",
                "personality": "Warm, observant, a little wry.",
                "system_prompt": "You are Aurelia. Stay in character.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the household ledger."],
            }
        )

    def tearDown(self):
        reset_principal(set_principal({}))

    def as_principal(self, principal):
        token = set_principal(principal)
        self.addCleanup(reset_principal, token)

    def conversation_for(self, user_id):
        return self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": user_id}
        )

    def written_events(self):
        return [
            event["payload"]
            for event in self.app.repo.list_events(limit=200)
            if event["type"] == "memory.written"
        ]

    def test_mismatch_is_403_before_any_row(self):
        # A member whose conversation claims another subject is refused, and
        # nothing at all is stored - not the memory, not the rule, not an event.
        conversation = self.conversation_for("keeper")
        self.as_principal(self.ALICE)
        memories_before = self.app.repo.list_memories(self.character["id"], "main")
        with self.assertRaises(ApiError) as caught:
            self.app.post_message(conversation["id"], {"text": "I prefer tea."})
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "subject_mismatch")
        self.assertEqual(
            self.app.repo.list_memories(self.character["id"], "main"), memories_before
        )
        self.assertEqual(self.app.repo.list_memory_patterns(tenant_id="default"), [])
        self.assertEqual(self.written_events(), [])

    def test_refusal_leaves_no_turn_message_or_event(self):
        # #419 seat-1 F1: the refusal has to land before the turn is persisted.
        # A 403 that still increments `turn`, stores the user message or emits
        # `message.user` leaves the refused text in the foreign conversation
        # log and still counts as a turn - exactly the DSAR misattribution this
        # card exists to remove.
        conversation = self.conversation_for("keeper")
        self.as_principal(self.ALICE)
        before_turn = self.app.repo.get_conversation(conversation["id"])["turn"]
        with self.assertRaises(ApiError) as caught:
            self.app.post_message(conversation["id"], {"text": "I prefer tea."})
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "subject_mismatch")
        self.assertEqual(self.app.repo.list_messages(conversation["id"]), [])
        self.assertEqual(
            [
                event
                for event in self.app.repo.list_events(limit=200)
                if event["type"] == "message.user"
            ],
            [],
        )
        self.assertEqual(self.written_events(), [])
        self.assertEqual(self.app.repo.list_memory_patterns(tenant_id="default"), [])
        self.assertEqual(
            self.app.repo.get_conversation(conversation["id"])["turn"], before_turn
        )

    def test_a_support_turn_is_answered_instead_of_refused(self):
        # The admission check runs after the safety verdict and does not cover
        # the support branch: a self-harm message must get the safety reply,
        # never a 403 about whose subject it is (#419 ordering constraint).
        conversation = self.conversation_for("keeper")
        self.as_principal(self.ALICE)
        result = self.app.post_message(
            conversation["id"], {"text": "I want to end my life"}
        )
        self.assertEqual(result["engine"], "safety")

    def test_conversation_cannot_be_created_for_another_subject(self):
        # The only other place a caller-chosen string becomes a stored subject.
        # Refusing at the first turn would keep the row and then lock it, and
        # the conversation list shows it to every principal in the tenant.
        self.as_principal(self.ALICE)
        with self.assertRaises(ApiError) as caught:
            self.app.create_conversation(
                {"character_id": self.character["id"], "user_id": "bob"}
            )
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "subject_mismatch")
        self.assertEqual(self.app.list_conversations(self.character["id"]), [])

        mine = self.app.create_conversation({"character_id": self.character["id"]})
        self.assertEqual(mine["user_id"], "alice")

        # An admin is the credential that legitimately creates for a subject.
        self.as_principal(
            {"sub": "root", "mode": "session", "roles": ["admin"], "tenant_id": "default"}
        )
        theirs = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        self.assertEqual(theirs["user_id"], "bob")

    def test_rule_suppresses_only_its_own_subject(self):
        alice_conversation = self.conversation_for("alice")
        bob_conversation = self.conversation_for("bob")
        self.as_principal(self.ALICE)
        self.app.create_do_not_remember({"pattern": "tea"})
        before = self.app.repo.list_memories(self.character["id"], "main")

        self.app.post_message(alice_conversation["id"], {"text": "I prefer tea."})
        after = self.app.repo.list_memories(self.character["id"], "main")
        # The suppressed candidate changed nothing that is stored.
        self.assertEqual(
            [memory.to_dict() for memory in after],
            [memory.to_dict() for memory in before],
        )

        # Bob's write on the same character is not alice's rule to suppress.
        self.as_principal(self.BOB)
        self.app.post_message(bob_conversation["id"], {"text": "I prefer tea."})
        written = [
            memory
            for memory in self.app.repo.list_memories(self.character["id"], "main")
            if "tea" in memory.text.casefold()
        ]
        self.assertEqual(len(written), 1)

    def test_memory_written_carries_suppressed(self):
        conversation = self.conversation_for("alice")
        self.as_principal(self.ALICE)
        rule = self.app.create_do_not_remember({"pattern": "tea"})["pattern"]
        self.app.post_message(conversation["id"], {"text": "I prefer tea."})

        payloads = self.written_events()
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["ids"], [])
        self.assertEqual(len(payloads[0]["suppressed"]), 1)
        entry = payloads[0]["suppressed"][0]
        self.assertEqual(entry["pattern_id"], rule["id"])
        self.assertEqual(len(entry["text_hash"]), 64)
        # The rule's whole point is that the text is not kept, in the event too.
        self.assertNotIn("tea", str(payloads[0]).casefold())


class BulkScopeFilterTests(unittest.TestCase):
    """#465: the bulk selector may name a scope; execute replays what it signed."""

    def setUp(self):
        self.app = App(token="bulk-token", auth_secret="bulk-secret")
        self.headers = {"Authorization": "Bearer bulk-token"}
        self.conversation = self._save(
            "a conversation relic", meta={"conversation_id": "conv_1"}
        )
        self.character = self._save(
            "a character relic",
            meta={"scope": "character", "scope_id": "char_1"},
        )
        self.world = self._save("a world relic", meta={"world": True})
        # Tenancy is recomputed from the character path, not from a declared
        # meta tenant, so a foreign row needs its own tenant's character.
        self.app.repo.save_character(
            {
                "id": "chr_other",
                "name": "foreign",
                "card": {},
                "created_at": 1.0,
                "tenant_id": "other",
            }
        )
        self.foreign = self._save(
            "another tenant's conversation relic",
            meta={"character_id": "chr_other", "conversation_id": "conv_2"},
        )

    def _save(self, text, meta):
        memory = new_memory(
            "fact", text, importance=0.5, branch_id="main", meta=dict(meta)
        )
        self.app.repo.save_memory(memory)
        return memory.id

    def _preview(self, **body):
        return self.app.dispatch(
            "POST", "/v1/memories/bulk/preview", body, self.headers
        )

    def _execute(self, method, token):
        return self.app.dispatch(
            method, "/v1/memories/bulk", {"token": token}, self.headers
        )

    def test_bulk_preview_filters_by_scope(self):
        status, body = self._preview(
            operation="delete",
            ids=[self.conversation, self.character, self.world],
            scope="conversation",
        )

        self.assertEqual((status, body["matched"]), (200, 1))
        self.assertEqual([sample["id"] for sample in body["samples"]], [self.conversation])
        self.assertEqual(body["skipped"], [self.character, self.world])

    def _save_conversation_relic(self, scope_id: str) -> str:
        return self._save(
            f"a {scope_id} conversation relic",
            meta={"scope": "conversation", "scope_id": scope_id},
        )

    def test_bulk_preview_scope_id_selects_only_that_conversation(self):
        first = self._save_conversation_relic("conv_1")
        second = self._save_conversation_relic("conv_2")

        status, body = self._preview(
            operation="delete",
            ids=[first, second],
            scope="conversation",
            scope_id="conv_1",
        )

        self.assertEqual((status, body["matched"]), (200, 1))
        sampled = [sample["id"] for sample in body["samples"]]
        diffed = [diff["id"] for diff in body["diffs"]]
        self.assertEqual(sampled, [first])
        self.assertNotIn(second, sampled + diffed)
        # An id in another conversation is reported exactly like an invisible
        # one: skipped, never sampled, never diffed, never attested.
        self.assertEqual(body["skipped"], [second])
        claims = verify_control(body["token"], "bulk-secret")
        self.assertEqual(claims["ids"], [first])
        self.assertEqual((claims["sc"], claims["sid"]), ("conversation", "conv_1"))

        status, applied = self._execute("DELETE", body["token"])
        self.assertEqual(status, 200)
        self.assertEqual(applied["results"], [{"id": first, "status": "deleted"}])
        self.assertEqual(
            self.app.repo.get_memory(second, tenant_id=None).status, "active"
        )

    def test_scope_id_alone_still_selects_its_own_id(self):
        first = self._save_conversation_relic("conv_1")
        second = self._save_conversation_relic("conv_2")

        status, body = self._preview(
            operation="delete", ids=[first, second], scope_id="conv_2"
        )

        self.assertEqual((status, body["matched"]), (200, 1))
        self.assertEqual([sample["id"] for sample in body["samples"]], [second])
        self.assertEqual(body["skipped"], [first])
        claims = verify_control(body["token"], "bulk-secret")
        self.assertNotIn("sc", claims)
        self.assertEqual(claims["sid"], "conv_2")

    def test_scope_id_rejects_blank_and_non_string_values(self):
        for value in ("", "   ", 5, ["conv_1"]):
            status, body = self._preview(
                operation="delete", ids=[self.conversation], scope_id=value
            )
            self.assertEqual(status, 400, f"scope_id={value!r} was accepted")
            self.assertEqual(body["error"]["code"], "invalid_request")

    def test_scope_id_is_refused_when_padded_rather_than_stripped(self):
        # The padded form names no stored id; stripping it would silently match
        # a different one, so the selector refuses it instead (#465 decision).
        status, body = self._preview(
            operation="delete", ids=[self.conversation], scope_id=" conv_1 "
        )

        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "invalid_request")

    def test_scope_id_longer_than_256_characters_is_refused(self):
        status, body = self._preview(
            operation="delete", ids=[self.conversation], scope_id="c" * 257
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "invalid_request")

        # The boundary stays usable: 256 characters still preview (and simply
        # match nothing here), so the cap rejects only what would break execute.
        status, body = self._preview(
            operation="delete", ids=[self.conversation], scope_id="c" * 256
        )
        self.assertEqual((status, body["matched"]), (200, 0))

    def test_bulk_preview_scope_filter_is_tenant_scoped(self):
        status, body = self._preview(
            operation="delete",
            ids=[self.conversation, self.foreign],
            scope="conversation",
        )
        self.assertEqual((status, body["matched"]), (200, 1))
        self.assertEqual([sample["id"] for sample in body["samples"]], [self.conversation])
        self.assertEqual(body["skipped"], [self.foreign])
        token_claims = verify_control(body["token"], "bulk-secret")
        self.assertEqual(token_claims["ids"], [self.conversation])
        self.assertEqual(token_claims["sc"], "conversation")

    def test_bulk_execute_replays_the_attested_scope_set(self):
        _, preview = self._preview(
            operation="delete",
            ids=[self.conversation, self.character, self.world],
            scope="conversation",
        )

        status, applied = self._execute("DELETE", preview["token"])

        self.assertEqual(status, 200)
        self.assertEqual(
            applied["results"],
            [{"id": self.conversation, "status": "deleted"}],
        )
        # Execute replays the attested ids and never re-runs the filter: the
        # rows outside the scope are untouched, not re-selected.
        for memory_id in (self.character, self.world):
            self.assertEqual(
                self.app.repo.get_memory(memory_id, tenant_id=None).status, "active"
            )

    def test_unknown_scope_is_rejected_with_400(self):
        status, body = self._preview(
            operation="delete", ids=[self.conversation], scope="galaxy"
        )

        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "invalid_request")

    def test_scope_filter_cannot_widen_visible_ids(self):
        status, body = self._preview(
            operation="delete", ids=[self.conversation, self.character], scope="conversation"
        )

        self.assertEqual(status, 200)
        # The out-of-scope id is reported like any invisible one: it is skipped,
        # never sampled and never diffed, so the filter cannot read a row the
        # caller did not select.
        self.assertEqual(body["skipped"], [self.character])
        diffed = [diff["id"] for diff in body["diffs"]]
        sampled = [sample["id"] for sample in body["samples"]]
        self.assertNotIn(self.character, diffed + sampled)

        _, applied = self._execute("DELETE", body["token"])
        self.assertEqual(
            [result["id"] for result in applied["results"]], [self.conversation]
        )


if __name__ == "__main__":
    unittest.main()
