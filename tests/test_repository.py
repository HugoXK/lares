import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from lares import cli, migrations, repository
from lares.audit import GENESIS, verify_chain
from lares.embeddings import DeterministicEmbedder
from lares.errors import BadRequest, EmbeddingDimensionMismatch
from lares.experiments import assign_arm, parse_experiment
from lares.lore import entries_from_card
from lares.memory import (
    admit_write,
    bm25_scores,
    new_memory,
    resolve_lexical_backend,
    shared_scope_ids,
    tokens,
    visible_in_scope,
)
from lares.postgres import POSTGRES_SCHEMA, PostgresRepository
from lares.repository import (
    SCHEMA_VERSION,
    STYLE_FEATURES,
    DeliveryConflict,
    InMemoryRepository,
    PersonaExperimentConflict,
    PersonaExperimentNotFound,
    PersonaExposureConflict,
    PersonaPatchConflict,
    PersonaPatchError,
    PersonaVersionNotFound,
    RelationshipAuditError,
    SqliteRepository,
    _style_centroid,
    aging_sql_params,
    compute_style_vector,
    score_style,
    style_similarity,
)
from lares.runtime import LarState


class AgingSqlParamsTests(unittest.TestCase):
    """The SQL boundary is where #371 lived, so pin its tuple directly."""

    def test_a_disabled_knob_carries_the_zero_in_the_cap(self):
        # MIN(0.0, ...) is exactly 0.0 for every row; a huge divisor would only
        # be *approximately* zero and could still order two jobs by a float
        # epsilon nobody asked for.
        now = 12.5
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            self.assertEqual(aging_sql_params(now), (now, 0.0, now, 1.0))

    def test_an_enabled_knob_binds_the_configured_seconds_and_cap(self):
        now = 12.5
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 300.0), \
                mock.patch.object(repository, "QUEUE_AGING_CAP", 10.0):
            self.assertEqual(aging_sql_params(now), (now, 10.0, now, 300.0))

class InboxSchemaTests(unittest.TestCase):
    """P37a (#40): v28 is forward-only and both bootstraps carry the inbox."""

    def test_v28_builds_the_inbox_and_leaves_no_pending_step(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        columns = {
            row[1]
            for row in repo._connection.execute("PRAGMA table_info(inbox_items)")
        }
        self.assertEqual(
            columns,
            {
                "id", "decision_id", "tenant_id", "user_id", "character_id",
                "created_at", "read_at", "dismissed_at", "snoozed_until",
                "state",
            },
        )
        indexes = {
            row[1]
            for row in repo._connection.execute("PRAGMA index_list(inbox_items)")
        }
        self.assertIn("idx_inbox_items_user", indexes)
        self.assertEqual(repo.pending_migrations(), [])
        self.assertTrue(any("inbox_items" in sql for sql in POSTGRES_SCHEMA))

class VoiceStyleTests(unittest.TestCase):
    """P24a (#27): the seven-feature vector is deterministic and text-free."""

    TEXT = "I never said that. You heard me. Fine."

    def test_the_vector_has_exactly_seven_features_and_is_stable(self):
        first = compute_style_vector(self.TEXT)
        self.assertEqual(len(STYLE_FEATURES), 7)
        self.assertEqual(set(first), set(STYLE_FEATURES))
        self.assertEqual(first, compute_style_vector(self.TEXT))

    def test_a_fresh_process_prints_the_same_json(self):
        code = (
            "import json; from lares.repository import compute_style_vector; "
            f"print(json.dumps(compute_style_vector({self.TEXT!r}), "
            "sort_keys=True))"
        )
        fresh = subprocess.run(
            [sys.executable, "-c", code],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertEqual(
            fresh, json.dumps(compute_style_vector(self.TEXT), sort_keys=True)
        )

    def test_features_describe_the_text_and_stay_bounded(self):
        vector = compute_style_vector("yes!! 😀😀 Don't go. okay?")
        self.assertEqual(
            vector["signature_ngrams"], ["don't go", "go okay", "yes don't"]
        )
        self.assertGreater(vector["emoji_rate"], 0.0)
        self.assertLess(vector["formality"], 1.0)
        for key in ("lexical_diversity", "fragment_rate", "formality"):
            self.assertGreaterEqual(vector[key], 0.0)
            self.assertLessEqual(vector[key], 1.0)

    def test_a_decimal_or_an_abbreviation_does_not_end_a_sentence(self):
        # A zero-width split after any "." made "3.14" and "Dr." end sentences:
        # two of the six axes similarity ranks (fragment_rate and
        # mean_sentence_length) then carried the defect, and the bank slice
        # stores whatever this returns, so the fix has to be definitional.
        plain = compute_style_vector("It costs 3 dollars. Fine.")
        decimal = compute_style_vector("It costs 3.14 dollars. Fine.")
        self.assertEqual(decimal["fragment_rate"], plain["fragment_rate"])
        self.assertGreater(decimal["mean_sentence_length"], 2.0)

    def test_a_cjk_ender_still_ends_a_sentence_without_a_space(self):
        # The ASCII enders now need whitespace after them; CJK punctuation ends
        # a sentence directly, so that branch has to keep splitting.
        self.assertEqual(
            compute_style_vector("\u4f60\u597d\u3002\u518d\u89c1\uff01")[
                "mean_sentence_length"
            ],
            1.0,
        )

    def test_a_typographic_apostrophe_scores_like_the_ascii_one(self):
        # F2 at f101a03c: "_WORD" keeps U+2019 inside the token, so "Don\u2019t"
        # was not the "don't" that _INFORMAL lists and the same sentence read
        # 1.0 formal instead of 0.5. That apostrophe is what every IME and word
        # processor produce, and formality is one of the six ranked axes.
        ascii_vector = compute_style_vector("Don't go.")
        typographic = compute_style_vector("Don\u2019t go.")
        self.assertEqual(typographic["formality"], ascii_vector["formality"])
        self.assertEqual(typographic, ascii_vector)
        self.assertLess(typographic["formality"], 1.0)

    def test_a_centroid_scores_one_against_its_own_members(self):
        # F4 at 7e0652f2: the centroid averaged the already-scaled numbers and
        # returned them raw, so style_similarity scaled a second time and the
        # centroid of a group read ~0.5128 against its own members.
        vector = compute_style_vector("Don't go. I told you twice about the car.")
        self.assertEqual(style_similarity(_style_centroid([vector, vector]), vector), 1.0)
        mixed = [vector, compute_style_vector("Fine. Thanks. Ok.")]
        centroid = _style_centroid(mixed)
        self.assertGreater(style_similarity(centroid, vector), 0.5)
        self.assertLessEqual(style_similarity(centroid, vector), 1.0)
        self.assertLess(style_similarity(centroid, vector), 1.0)

    def test_similarity_is_one_for_identical_and_symmetric_otherwise(self):
        left = compute_style_vector("I never said that. You heard me.")
        right = compute_style_vector("Sure. Fine. Whatever!")
        self.assertEqual(style_similarity(left, left), 1.0)
        self.assertEqual(
            style_similarity(left, right), style_similarity(right, left)
        )
        self.assertLess(style_similarity(left, right), 1.0)

    def test_score_style_lists_top_mismatches_and_accepts_a_vector(self):
        target = "Keep your voice down. Speak lower."
        vector = compute_style_vector(target)
        same = score_style(target, vector)
        self.assertEqual((same["similarity"], same["mismatches"]), (1.0, []))
        self.assertEqual(same["target_style"], vector)
        reply = "However, therefore, regarding the matter, I sincerely agree."
        report = score_style(reply, target)
        self.assertLess(report["similarity"], 1.0)
        distances = [item["distance"] for item in report["mismatches"]]
        self.assertEqual(distances, sorted(distances, reverse=True))
        self.assertTrue(report["mismatches"])
        self.assertTrue(all(item["feature"] in STYLE_FEATURES
                            for item in report["mismatches"]))
        self.assertEqual(report["reply_style"], compute_style_vector(reply))


_VOICE_BASE_STYLE = {
    "lexical_diversity": 0.5,
    "mean_sentence_length": 10.0,
    "fragment_rate": 0.5,
    "emoji_rate": 0.0,
    "punctuation_rate": 0.2,
    "formality": 0.5,
    "signature_ngrams": [],
}


class VoiceExemplarSchemaTests(unittest.TestCase):
    """P24a (#27): v26 is forward-only and both bootstraps carry the bank."""

    def test_v26_builds_the_bank_and_leaves_no_pending_step(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        columns = {row[1] for row in repo._connection.execute(
            "PRAGMA table_info(voice_exemplars)")}
        self.assertEqual(columns, {
            "id", "character_id", "scene_tags", "text", "source", "consent",
            "style_json", "created_at",
        })
        indexes = {row[1] for row in repo._connection.execute(
            "PRAGMA index_list(voice_exemplars)")}
        self.assertIn("idx_voice_exemplars_character", indexes)
        self.assertEqual(repo.pending_migrations(), [])
        self.assertTrue(any("voice_exemplars" in sql for sql in POSTGRES_SCHEMA))


class RepositoryContract:
    def make_repo(self):
        raise NotImplementedError

    def setUp(self):
        self.repo = self.make_repo()

    def tearDown(self):
        self.repo.close()

    def test_embedding_roundtrip(self):
        self.repo.save_embedding("mem_1", "test-model", [0.5, 0.25])
        self.assertEqual(
            self.repo.get_embeddings(["mem_1", "missing"]),
            {"mem_1": [0.5, 0.25]},
        )
        self.repo.delete_embeddings(["mem_1"])
        self.assertEqual(self.repo.get_embeddings(["mem_1"]), {})

    def test_save_memory_if_present_updates_but_never_inserts(self):
        """#606: a tombstone write must not resurrect a relic an erase removed."""

        memory = new_memory("fact", "a ledger line", branch_id="main")
        self.assertFalse(self.repo.save_memory_if_present(memory))
        self.assertIsNone(self.repo.get_memory(memory.id, tenant_id=None))

        self.repo.save_memory(memory)
        memory.status = "tombstoned"
        memory.meta["tombstone_reason"] = "branch rollback"
        self.assertTrue(self.repo.save_memory_if_present(memory))
        stored = self.repo.get_memory(memory.id, tenant_id=None)
        self.assertEqual(stored.status, "tombstoned")
        self.assertEqual(stored.meta["tombstone_reason"], "branch rollback")

        self.repo.delete_memory(memory.id)
        memory.status = "active"
        memory.meta.pop("tombstone_reason", None)
        self.assertFalse(self.repo.save_memory_if_present(memory))
        self.assertIsNone(self.repo.get_memory(memory.id, tenant_id=None))

    def test_embedding_write_rejects_dim_mismatch(self):
        self.repo.save_memory(new_memory("fact", "dim", id="mem_dim_a"))
        self.repo.save_memory(new_memory("fact", "dim", id="mem_dim_b"))
        self.repo.save_embedding("mem_dim_a", "model-a", [0.1, 0.2])
        with self.assertRaises(EmbeddingDimensionMismatch) as raised:
            self.repo.save_embedding("mem_dim_b", "model-a", [0.1, 0.2, 0.3])
        self.assertEqual(raised.exception.stored_dim, 2)
        self.assertEqual(raised.exception.offered_dim, 3)
        # A rejected write must not leave the row behind.
        self.assertEqual(
            self.repo.get_embeddings(["mem_dim_a"]), {"mem_dim_a": [0.1, 0.2]}
        )
        self.assertEqual(self.repo.get_embeddings(["mem_dim_b"]), {})

    def test_a_second_model_is_stored_alongside_and_isolated(self):
        """P14b-1: a model swap is a new space, not a rejected write."""
        self.repo.save_memory(new_memory("fact", "model", id="mem_model_a"))
        self.repo.save_memory(new_memory("fact", "model", id="mem_model_b"))
        self.repo.save_embedding("mem_model_a", "model-a", [0.1, 0.2])
        self.repo.save_embedding("mem_model_b", "model-b", [0.3, 0.4])
        self.assertEqual(
            self.repo.get_embeddings(["mem_model_a", "mem_model_b"], model="model-b"),
            {"mem_model_b": [0.3, 0.4]},
        )
        a_only = self.repo.exact_embedding_scan(
            "default", [0.1, 0.2], 10, model="model-a"
        )
        b_only = self.repo.exact_embedding_scan(
            "default", [0.3, 0.4], 10, model="model-b"
        )
        self.assertEqual([row["memory_id"] for row in a_only], ["mem_model_a"])
        self.assertEqual([row["memory_id"] for row in b_only], ["mem_model_b"])

    def test_embedding_write_accepts_matching_identity(self):
        self.repo.save_embedding("mem_ok_a", "model-a", [0.1, 0.2])
        self.repo.save_embedding("mem_ok_b", "model-a", [0.3, 0.4])
        self.repo.save_embedding("mem_ok_a", "model-a", [0.5, 0.6])
        self.assertEqual(
            self.repo.get_embeddings(["mem_ok_a", "mem_ok_b"]),
            {"mem_ok_a": [0.5, 0.6], "mem_ok_b": [0.3, 0.4]},
        )

    def test_mismatch_message_names_stored_and_offered(self):
        self.repo.save_memory(new_memory("fact", "msg", id="mem_msg_a"))
        self.repo.save_memory(new_memory("fact", "msg", id="mem_msg_b"))
        self.repo.save_embedding("mem_msg_a", "model-a", [0.1] * 8)
        with self.assertRaises(EmbeddingDimensionMismatch) as raised:
            self.repo.save_embedding("mem_msg_b", "model-a", [0.1] * 16)
        message = str(raised.exception)
        self.assertIn("model-a", message)
        self.assertIn("8", message)
        self.assertIn("16", message)

    def test_embedding_write_ignores_another_tenants_identity(self):
        # A row another tenant wrote must not block this tenant's write: the
        # identity is per tenant, and the path is meta.character_id (#459).
        for character_id, tenant_id in (("char_a", "tenant-a"), ("char_b", "tenant-b")):
            self.repo.save_character(
                {
                    "id": character_id,
                    "name": character_id,
                    "card": {},
                    "created_at": 1.0,
                    "tenant_id": tenant_id,
                }
            )
        memory_a = new_memory("fact", "a", meta={"character_id": "char_a"})
        memory_b = new_memory("fact", "b", meta={"character_id": "char_b"})
        self.repo.save_memory(memory_a)
        self.repo.save_memory(memory_b)
        self.repo.save_embedding(memory_a.id, "model-a", [0.1, 0.2])
        self.repo.save_embedding(memory_b.id, "model-b", [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(
            self.repo.get_embeddings([memory_a.id, memory_b.id]),
            {
                memory_a.id: [0.1, 0.2],
                memory_b.id: [0.1, 0.2, 0.3, 0.4],
            },
        )

    # -- #460: the exact scan over the stored vectors -------------------------
    def _seed_vectors(
        self, character_id: str, vectors: dict, tenant_id: str = "default"
    ):
        self.repo.save_character(
            {
                "id": character_id,
                "name": character_id,
                "card": {},
                "created_at": 1.0,
                "tenant_id": tenant_id,
            }
        )
        seeded = []
        for memory_id, vector in vectors.items():
            memory = new_memory(
                "fact", f"{memory_id} fact", meta={"character_id": character_id}
            )
            memory.id = memory_id
            self.repo.save_memory(memory)
            self.repo.save_embedding(memory_id, "model-a", vector)
            seeded.append(memory_id)
        return seeded

    def test_exact_scan_matches_bruteforce_cosine(self):
        # Six three-dim vectors, recomputed here by hand: a scan that only
        # agrees with itself cannot pass this.
        fixture = {
            "mem_a": [1.0, 0.0, 0.0],
            "mem_b": [0.0, 1.0, 0.0],
            "mem_c": [0.8, 0.6, 0.0],
            "mem_d": [-1.0, 0.0, 0.0],
            "mem_e": [0.2, -0.9, 0.1],
            "mem_f": [0.0, 0.0, 1.0],
        }
        self._seed_vectors("chr_scan", fixture)
        query = [0.9, 0.4, 0.1]
        expected = []
        for memory_id, vector in fixture.items():
            dot = sum(a * b for a, b in zip(query, vector))
            norm = (sum(a * a for a in query) ** 0.5) * (
                sum(b * b for b in vector) ** 0.5
            )
            expected.append((memory_id, dot / norm))
        expected.sort(key=lambda item: (-item[1], item[0]))

        scanned = self.repo.exact_embedding_scan("default", query, 6, model="model-a")
        self.assertEqual([row["memory_id"] for row in scanned], [m for m, _ in expected])
        for row, (_, score) in zip(scanned, expected):
            self.assertAlmostEqual(row["score"], score, places=9)

    def test_exact_scan_is_tenant_scoped(self):
        mine = self._seed_vectors(
            "chr_scan_a", {"mem_mine": [1.0, 0.0, 0.0]}, tenant_id="tenant-a"
        )
        self._seed_vectors(
            "chr_scan_b", {"mem_theirs": [1.0, 0.0, 0.0]}, tenant_id="tenant-b"
        )
        rows = self.repo.exact_embedding_scan(
            "tenant-a", [1.0, 0.0, 0.0], 10, model="model-a"
        )
        self.assertEqual([row["memory_id"] for row in rows], mine)

    def test_exact_scan_orders_descending_and_honours_k(self):
        self._seed_vectors(
            "chr_rank",
            {
                "mem_close": [1.0, 0.1, 0.0],
                "mem_far": [0.0, 0.0, 1.0],
                "mem_mid": [1.0, 1.0, 0.0],
            },
        )
        rows = self.repo.exact_embedding_scan(
            "default", [1.0, 0.0, 0.0], 2, model="model-a"
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["memory_id"], "mem_close")
        self.assertGreaterEqual(rows[0]["score"], rows[1]["score"])
        self.assertEqual(
            self.repo.exact_embedding_scan(
                "default", [1.0, 0.0, 0.0], 0, model="model-a"
            ),
            [],
        )

    def test_an_unowned_memory_is_checked_under_default(self):
        # A relic with no ``character_id`` has no characters row: the tenant
        # read is a LEFT JOIN, so it belongs to ``default`` like memory_tenant
        # says. An inner join dropped it from the comparison and from the scan,
        # which let the one path without a character mix identities and vanish
        # from its own tenant's scan (#475 review).
        orphan = new_memory("fact", "an orphan fact")
        self.repo.save_memory(orphan)
        self.repo.save_embedding(orphan.id, "model-a", [0.1, 0.2])
        scanned = [
            row["memory_id"]
            for row in self.repo.exact_embedding_scan(
                "default", [0.1, 0.2], 10, model="model-a"
            )
        ]
        self.assertIn(orphan.id, scanned)

        second = new_memory("fact", "another orphan fact")
        self.repo.save_memory(second)
        with self.assertRaises(EmbeddingDimensionMismatch):
            self.repo.save_embedding(second.id, "model-a", [0.1, 0.2, 0.3])

    def test_lore_entries_replace_all_and_keep_activation_order(self):
        # #31 slice 1: one contract for in-memory, SQLite and (by inheritance)
        # Postgres; the id is test-derived so an untruncated database still
        # starts from a known replace-all.
        character = "lar_lore_" + self.id().rsplit(".", 1)[-1]
        self.repo.save_lore_entries(character, [
            {"content": "low", "priority": 1},
            {"content": "high-b", "priority": 5, "ordinal": 2},
            {"content": "high-a", "priority": 5, "ordinal": 1, "keys": ["harbor"],
             "secondary_keys": ["night"], "position": 0, "recursive": 1},
        ])
        rows = self.repo.list_lore_entries(character)
        self.assertEqual([row["content"] for row in rows],
                         ["high-a", "high-b", "low"])
        self.assertEqual([row["ordinal"] for row in rows], [1, 2, 0])
        first = rows[0]
        self.assertEqual(
            (first["keys"], first["secondary_keys"], first["position"],
             first["recursive"], first["enabled"], first["embedding"]),
            (["harbor"], ["night"], "before", 1, 1, None),
        )
        self.assertEqual(first["character_id"], character)
        self.assertGreater(first["created_at"], 0)

        # Replace-all: a re-import leaves exactly the new rows, and another
        # character keeps its own, in its own order.
        self.repo.save_lore_entries(character, [{"content": "only"}])
        self.assertEqual(
            [row["id"] for row in self.repo.list_lore_entries(character)],
            [character + ":0"],
        )
        other = character + "_other"
        self.repo.save_lore_entries(other, [
            {"content": "other"}, {"content": "off", "enabled": 0, "priority": 9}])
        self.assertEqual(
            [row["content"] for row in self.repo.list_lore_entries(other)],
            ["off", "other"],
        )
        self.assertEqual(
            [row["content"] for row in self.repo.list_lore_entries(character)],
            ["only"],
        )
        self.assertEqual(self.repo.list_lore_entries(character + "_missing"), [])

    def test_lore_enabled_flag_persists_through_the_card_mapping(self):
        # #399 review B1: the mapping and the store must agree on ``enabled``
        # after a write/read, not only inside the mapping itself.
        character = "lar_lore_flags_" + self.id().rsplit(".", 1)[-1]
        card = {
            "spec": "chara_card_v2",
            "data": {
                "character_book": {
                    "entries": [
                        {"content": "on", "insertion_order": 2, "enabled": True},
                        {"content": "off", "insertion_order": 1, "enabled": False},
                    ]
                }
            },
        }
        self.repo.save_lore_entries(character, entries_from_card(card))
        rows = self.repo.list_lore_entries(character)
        self.assertEqual(
            [(row["content"], row["enabled"]) for row in rows],
            [("on", 1), ("off", 0)],
        )

    def test_memory_pattern_roundtrip_and_normalisation(self):
        first = self.repo.save_memory_pattern(
            {"user_id": "keeper", "pattern": "  My   Address  "}
        )
        self.assertEqual(
            (first["pattern"], first["tenant_id"], first["meta"]),
            ("my address", "default", {}),
        )
        again = self.repo.save_memory_pattern(
            {"user_id": "keeper", "pattern": "MY ADDRESS"}
        )
        self.assertEqual(again["id"], first["id"], "normalised create is idempotent")
        self.assertEqual(
            [row["id"] for row in self.repo.list_memory_patterns("default", "keeper")],
            [first["id"]],
        )
        self.assertEqual(self.repo.list_memory_patterns("default", "someone"), [])
        self.assertEqual(
            self.repo.list_memory_patterns(user_id="keeper")[0]["pattern"], "my address"
        )
        self.assertTrue(self.repo.delete_memory_pattern(first["id"]))
        self.assertFalse(self.repo.delete_memory_pattern(first["id"]))

        warned = self.repo.save_memory_pattern({"user_id": "keeper", "pattern": "my"})
        self.assertIn("common word", warned["warning"])
        self.assertEqual(self.repo.list_memory_patterns(user_id="keeper")[0]["warning"],
                         warned["warning"])

    def test_memory_pattern_rejects_malformed_rows(self):
        for record in (
            {"pattern": "address"}, {"user_id": "keeper", "pattern": ""},
            {"user_id": "keeper", "pattern": "   "},
            {"user_id": "keeper", "pattern": "x" * 201},
            {"user_id": "keeper", "pattern": "ok", "meta": []}, [],
        ):
            with self.assertRaises(BadRequest, msg=repr(record)):
                self.repo.save_memory_pattern(record)

    def test_character_roundtrip(self):
        character = {
            "id": "lar_1",
            "name": "Aurelia",
            "card": {"name": "Aurelia"},
            "created_at": 1.0,
        }
        self.repo.save_character(character)
        self.assertEqual(self.repo.get_character("lar_1")["name"], "Aurelia")
        self.assertEqual(len(self.repo.list_characters()), 1)
        self.assertIsNone(self.repo.get_character("missing"))

    def test_conversation_and_messages(self):
        self.repo.save_conversation(
            {
                "id": "conv_1",
                "character_id": "lar_1",
                "user_id": "keeper",
                "branch_id": "main",
                "parent_id": None,
                "turn": 0,
                "created_at": 1.0,
            }
        )
        message = {
            "id": "msg_1",
            "conversation_id": "conv_1",
            "role": "user",
            "text": "hello",
            "turn": 1,
            "engine": None,
            "created_at": 2.0,
            "meta": {},
        }
        self.repo.append_message(message)
        self.assertEqual(self.repo.list_messages("conv_1")[0]["text"], "hello")

        self.repo.replace_messages("conv_1", [])
        self.assertEqual(self.repo.list_messages("conv_1"), [])

    def test_data_tenants_are_the_union_of_owned_rows(self):
        for character_id, tenant_id in (("lar_t1", "t1"), ("lar_t2", "t2")):
            self.repo.save_character(
                {
                    "id": character_id,
                    "name": character_id,
                    "card": {},
                    "created_at": 1.0,
                    "tenant_id": tenant_id,
                }
            )
        self.repo.save_conversation(
            {
                "id": "conv_t2",
                "character_id": "lar_t2",
                "user_id": "keeper",
                "branch_id": "main",
                "parent_id": None,
                "turn": 0,
                "created_at": 1.0,
                "tenant_id": "t2",
            }
        )
        self.repo.save_memory(
            new_memory("fact", "t1 relic", meta={"character_id": "lar_t1"})
        )
        self.assertEqual(self.repo.list_data_tenants(), ["t1", "t2"])

    def test_memory_filters(self):
        main = new_memory(
            "fact",
            "tea",
            meta={"character_id": "lar_1", "user_id": "u"},
        )
        alt = new_memory(
            "fact",
            "coffee",
            branch_id="alt",
            meta={"character_id": "lar_1", "user_id": "u"},
        )
        other = new_memory(
            "fact",
            "rain",
            meta={"character_id": "lar_2", "user_id": "u"},
        )
        self.repo.save_memory(main)
        self.repo.save_memory(alt)
        self.repo.save_memory(other)

        self.assertEqual(len(self.repo.list_memories("lar_1")), 2)
        self.assertEqual(len(self.repo.list_memories("lar_1", "main")), 1)
        self.assertEqual(self.repo.list_memories("lar_1", "main")[0].text, "tea")
        self.assertEqual(len(self.repo.list_memories()), 3)
        self.assertIsNotNone(self.repo.get_memory(main.id, tenant_id=None))

    def test_a_quarantined_relic_is_hidden_until_released(self):
        # #21 21b: quarantine is a status, not a hidden flag, so every default
        # read filters it out without a second condition, and ``include_all`` is
        # the audit read that still finds it.
        now = 1_800_000_000.0
        character = "lar_q_" + self.id().rsplit(".", 1)[-1]
        memory = new_memory(
            "fact",
            "Imported card.",
            created_at=now,
            meta={"character_id": character, "source_trust": "imported"},
        )
        admit_write(memory)
        self.assertEqual(memory.status, "quarantined")
        self.repo.save_memory(memory)

        self.assertEqual(self.repo.list_memories(character), [])
        self.assertEqual(self.repo.list_memories(character, as_of=now + 1), [])
        audit = self.repo.list_memories(character, include_all=True)
        self.assertEqual([row.id for row in audit], [memory.id])
        self.assertEqual(audit[0].status, "quarantined")
        historical = self.repo.list_memories(
            character, include_all=True, as_of=now + 1
        )
        self.assertEqual([row.id for row in historical], [memory.id])

        # The documented rollback (#21 21b): re-statusing the row to ``active``
        # makes it behave like any other active relic, with the tier it was
        # written under still frozen in ``meta``.
        memory.release(confirmed_by="operator")
        self.repo.save_memory(memory)
        visible = self.repo.list_memories(character)
        self.assertEqual([row.id for row in visible], [memory.id])
        self.assertEqual(visible[0].meta["source_trust"], "imported")
        self.assertEqual(
            visible[0].meta["quarantine"]["confirmed_by"], "operator"
        )

    def test_relationship_and_state(self):
        relationship = {
            "character_id": "lar_1",
            "user_id": "u",
            "affinity": 0.5,
            "level": 2,
            "interactions": 3,
            "last_interaction_at": 4.0,
        }
        self.repo.save_relationship(relationship)
        loaded = self.repo.get_relationship("lar_1", "u")
        self.assertEqual(loaded["affinity"], 0.5)

        state = LarState(lar_id="lar_1", affinity=0.4, pending=["event"])
        self.repo.save_state(state)
        restored = self.repo.get_state("lar_1")
        self.assertAlmostEqual(restored.affinity, 0.4)
        self.assertEqual(restored.pending, ["event"])

    def test_relationship_dimensions_have_bounds(self):
        self.repo.save_relationship(
            {"character_id": "c1", "user_id": "u1", "trust": 2.0,
             "intimacy": -1.0, "tension": 0.5}
        )
        state = self.repo.get_relationship("c1", "u1")
        self.assertEqual((state["trust"], state["intimacy"], state["tension"]),
                         (1.0, 0.0, 0.5))
        state = self.repo.apply_event("c1", "u1", "milestone",
                                      {"trust": 9.0, "tension": -9.0}, source_turn=1)
        self.assertEqual((state["trust"], state["tension"]), (1.0, 0.0))

    def test_skipped_transition_does_not_create_relationship_row(self):
        step, state = self.repo.apply_transition("c_missing", "u_missing", "repair", 1, now=1000.0)
        self.assertEqual((step.applied, step.reason, state["trust"]), (False, "repair_not_applicable", 0.0))
        self.assertIsNone(self.repo.get_relationship("c_missing", "u_missing"))
        self.assertEqual(self.repo.list_relationship_events("c_missing", "u_missing"), [])

    def test_apply_event_writes_state_and_event_together(self):
        self.repo.save_relationship(
            {"character_id": "c1", "user_id": "u1", "trust": 0.5,
             "intimacy": 0.2, "tension": 0.1, "updated_at": 1000.0}
        )
        state = self.repo.apply_event("c1", "u1", "repair",
                                      {"trust": 0.2, "tension": -0.3}, source_turn=7)
        self.assertEqual((state["trust"], state["tension"]), (0.7, 0.0))
        self.assertEqual(self.repo.get_relationship("c1", "u1"), state)
        # #777: the seeded 1000.0 is the defect detector. ``updated_at`` used
        # to ride through unchanged, so this row looked frozen even though the
        # dimensions beneath it moved.
        self.assertGreater(state["updated_at"], 1000.0)
        events = self.repo.list_relationship_events("c1", "u1")
        self.assertEqual([(e["type"], e["source_turn"]) for e in events],
                         [("repair", 7)])
        self.assertIn("trust", events[0]["delta_json"])

    def test_apply_event_is_idempotent_per_source_turn(self):
        first = self.repo.apply_event("c1", "u1", "promise_kept",
                                      {"trust": 0.3}, source_turn=4)
        replay = self.repo.apply_event("c1", "u1", "promise_kept",
                                       {"trust": 0.3}, source_turn=4)
        self.assertEqual(first, replay)
        self.assertAlmostEqual(self.repo.get_relationship("c1", "u1")["trust"], 0.3)
        self.assertEqual(len(self.repo.list_relationship_events("c1", "u1")), 1)

    def test_apply_event_keys_the_replay_by_conversation(self):
        # #777: ``source_turn`` restarts at 1 in every conversation, so a key
        # without ``conversation_id`` dropped the second conversation's turn 3
        # as a replay of the first one's.
        self.repo.apply_event("c1", "u1", "promise_kept", {"trust": 0.2},
                              source_turn=3, conversation_id="conv_a")
        state = self.repo.apply_event("c1", "u1", "conflict", {"tension": 0.4},
                                      source_turn=3, conversation_id="conv_b")
        self.assertAlmostEqual(state["trust"], 0.2)
        self.assertAlmostEqual(state["tension"], 0.4)
        events = self.repo.list_relationship_events("c1", "u1")
        self.assertEqual(
            sorted((e["type"], e["source_turn"], e["conversation_id"])
                   for e in events),
            [("conflict", 3, "conv_b"), ("promise_kept", 3, "conv_a")],
        )

    def test_decay_is_deterministic_and_never_crosses_neutral(self):
        self.repo.save_relationship(
            {"character_id": "c1", "user_id": "u1", "trust": 0.8,
             "intimacy": 0.2, "tension": 0.4, "updated_at": 1000.0}
        )
        week = self.repo.decayed_relationship("c1", "u1", now=1000.0 + 604800.0)
        self.assertEqual((round(week["trust"], 6), round(week["intimacy"], 6),
                          round(week["tension"], 6)), (0.4, 0.1, 0.2))
        self.assertEqual(week, self.repo.decayed_relationship(
            "c1", "u1", now=1000.0 + 604800.0))
        self.assertAlmostEqual(
            self.repo.decayed_relationship("c1", "u1", now=999.0)["trust"], 0.8)
        far = self.repo.decayed_relationship("c1", "u1", now=1000.0 + 604800.0 * 40)
        self.assertTrue(all(0.0 <= far[dim] < 1e-9
                            for dim in ("trust", "intimacy", "tension")))

    def test_reset_rolls_back_state_and_event_when_audit_fails(self):
        self.repo.save_relationship(
            {"character_id": "c_audit", "user_id": "u_audit",
             "affinity": 0.8, "level": 4, "interactions": 9,
             "last_interaction_at": 900.0, "trust": 0.7, "intimacy": 0.4,
             "tension": 0.3, "updated_at": 1000.0})
        before = self.repo.get_relationship("c_audit", "u_audit")
        seen = []

        def audit(result):
            seen.append(result)
            return None

        with self.assertRaises(RelationshipAuditError):
            self.repo.reset_relationship(
                "c_audit", "u_audit", confirmed=True, actor="operator",
                reason="audit must fail", now=1234.5, audit=audit)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["previous"]["trust"], 0.7)
        self.assertEqual(seen[0]["state"]["trust"], 0.0)
        self.assertEqual(self.repo.get_relationship("c_audit", "u_audit"), before)
        self.assertEqual(self.repo.list_relationship_events("c_audit", "u_audit"), [])

        result = self.repo.reset_relationship(
            "c_audit", "u_audit", confirmed=True, actor="operator",
            reason="audit succeeds", now=1234.5, audit=lambda _: "dec_audit")
        self.assertEqual(result["decision_id"], "dec_audit")
        self.assertEqual(result["state"]["trust"], 0.0)

    def test_reset_event_does_not_collide_with_turn_zero_replay_key(self):
        self.repo.save_relationship(
            {"character_id": "c_turn0", "user_id": "u_turn0", "trust": 0.7,
             "updated_at": 1000.0})
        self.repo.reset_relationship(
            "c_turn0", "u_turn0", confirmed=True, actor="operator",
            reason="start over", now=1234.5)
        state = self.repo.apply_event(
            "c_turn0", "u_turn0", "repair", {"trust": 0.2}, source_turn=0)
        self.assertAlmostEqual(state["trust"], 0.2)
        self.assertEqual(
            [event["type"] for event in
             self.repo.list_relationship_events("c_turn0", "u_turn0")],
            ["reset", "repair"])

        # The transition planner has the same duplicate check; a reset event
        # must not make a real transition at source_turn=0 look like a replay.
        self.repo.save_relationship(
            {"character_id": "c_turn0_tx", "user_id": "u_turn0_tx",
             "trust": 0.7, "updated_at": 1000.0})
        self.repo.reset_relationship(
            "c_turn0_tx", "u_turn0_tx", confirmed=True, actor="operator",
            reason="start over", now=1234.5)
        transition, state = self.repo.apply_transition(
            "c_turn0_tx", "u_turn0_tx", "milestone", 0,
            conversation_id=None, now=1300.0)
        self.assertTrue(transition.applied)
        self.assertEqual(transition.reason, "applied")
        self.assertAlmostEqual(state["trust"], 0.04)
        self.assertEqual(
            [event["type"] for event in
             self.repo.list_relationship_events("c_turn0_tx", "u_turn0_tx")],
            ["reset", "milestone"])

    def test_reset_relationship_requires_confirmation_and_audits_event(self):
        self.repo.save_relationship(
            {"character_id": "c1", "user_id": "u1", "affinity": 0.8,
             "level": 4, "interactions": 9, "last_interaction_at": 900.0,
             "trust": 0.7, "intimacy": 0.4, "tension": 0.3,
             "updated_at": 1000.0})
        with self.assertRaises(ValueError):
            self.repo.reset_relationship("c1", "u1", reason="user correction")
        with self.assertRaises(ValueError):
            self.repo.reset_relationship(
                "c1", "u1", confirmed=True, reason=" ", actor="operator")
        self.assertAlmostEqual(
            self.repo.get_relationship("c1", "u1")["trust"], 0.7)
        self.assertEqual(self.repo.list_relationship_events("c1", "u1"), [])
        result = self.repo.reset_relationship(
            "c1", "u1", confirmed=True, actor="operator",
            reason="user asked to start over", now=1234.5)
        state = result["state"]
        self.assertEqual(
            (state["trust"], state["intimacy"], state["tension"],
             state["affinity"], state["level"], state["interactions"],
             state["last_interaction_at"], state["updated_at"]),
            (0.0, 0.0, 0.0, 0.0, 0, 0, None, 1234.5))
        self.assertEqual(
            (result["previous"]["trust"], result["previous"]["tension"]),
            (0.7, 0.3))
        self.assertEqual(result["delta"],
                         {"trust": -0.7, "intimacy": -0.4, "tension": -0.3})
        self.assertEqual(self.repo.get_relationship("c1", "u1"), state)
        events = self.repo.list_relationship_events("c1", "u1")
        self.assertEqual([(e["type"], e["created_at"], e["source_turn"],
                           e["conversation_id"]) for e in events],
                         [("reset", 1234.5, 0, None)])
        self.assertEqual(json.loads(events[0]["delta_json"]), result["delta"])
        again = self.repo.reset_relationship(
            "c1", "u1", confirmed=True, reason="repeat", now=1300.0)
        self.assertEqual(len(self.repo.list_relationship_events("c1", "u1")), 2)
        self.assertAlmostEqual(again["delta"]["trust"], 0.0)
        self.assertIsNone(self.repo.reset_relationship(
            "missing", "u1", confirmed=True, reason="none", now=1.0))

    def test_concurrent_apply_loses_no_update(self):
        errors = []

        def worker(turn):
            try:
                self.repo.apply_event("c1", "u1", "milestone",
                                      {"trust": 0.05}, source_turn=turn)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(turn,)) for turn in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertAlmostEqual(self.repo.get_relationship("c1", "u1")["trust"], 0.4)
        self.assertEqual(len(self.repo.list_relationship_events("c1", "u1")), 8)

    def test_events_proactive_and_billing(self):
        self.repo.append_event({"type": "message.user", "session_id": "conv_1", "payload": {}})
        self.repo.append_event({"type": "message.assistant", "session_id": "conv_1", "payload": {}})
        self.assertEqual(len(self.repo.list_events("conv_1", 1)), 1)

        self.repo.append_proactive(
            {
                "character_id": "lar_1",
                "user_id": "u",
                "kind": "decision",
                "payload": {},
                "decision": {},
            }
        )
        self.assertEqual(len(self.repo.list_proactive("lar_1")), 1)

        self.repo.save_subscription(
            {"user_id": "u", "plan": "plus", "status": "active", "expires_at": 9.0}
        )
        self.assertEqual(self.repo.get_subscription("u")["plan"], "plus")
        self.repo.append_transaction(
            {
                "user_id": "u",
                "sku": "plan.plus",
                "amount": 9.99,
                "currency": "USD",
                "provider": "internal",
                "status": "succeeded",
            }
        )
        self.assertEqual(len(self.repo.list_transactions("u")), 1)

    def test_list_events_owner_predicate(self):
        """#151: one ownership predicate, and a dual match is selected once.

        Erase attributes an event by ``session_id OR payload.user_id``; the
        export selection asks for the same union in one query, so a row that
        matches both sides still comes back exactly once.
        """

        for conversation_id, user_id in (("conv_1", "u"), ("conv_2", "other")):
            self.repo.save_conversation(
                {
                    "id": conversation_id,
                    "character_id": "lar_1",
                    "user_id": user_id,
                    "branch_id": "main",
                    "parent_id": None,
                    "turn": 0,
                    "created_at": 1.0,
                }
            )
        # In by session only.
        self.repo.append_event(
            {"type": "message.user", "session_id": "conv_1", "payload": {}}
        )
        # In by payload only (session-less, like ``billing.*``).
        self.repo.append_event(
            {
                "type": "billing.coins",
                "session_id": None,
                "payload": {"user_id": "u", "amount": 4.99},
            }
        )
        # Out: another user's billing row.
        self.repo.append_event(
            {
                "type": "billing.coins",
                "session_id": None,
                "payload": {"user_id": "other", "amount": 1.0},
            }
        )
        # In by both sides.
        self.repo.append_event(
            {
                "type": "message.assistant",
                "session_id": "conv_1",
                "payload": {"user_id": "u"},
            }
        )
        # In by payload while sitting in another user's session.
        self.repo.append_event(
            {
                "type": "billing.subscribed",
                "session_id": "conv_2",
                "payload": {"user_id": "u", "plan": "plus"},
            }
        )

        rows = self.repo.list_events(owner_id="u")
        ids = [row["id"] for row in rows]
        self.assertEqual(len(ids), len(set(ids)), "owner selection returned a row twice")
        self.assertEqual(
            sorted(row["type"] for row in rows),
            ["billing.coins", "billing.subscribed", "message.assistant", "message.user"],
        )
        self.assertEqual(
            len(self.repo.list_events(owner_id="u", limit=2)),
            2,
        )
        self.assertEqual(self.repo.list_events(owner_id="nobody"), [])

    def test_list_events_subject_predicate(self):
        # #513: provenance asks for the write's decision event by subject. The
        # filter must exist on every store; a newer event for another subject
        # must not answer for this one.
        self.repo.append_event(
            {
                "type": "decision.recorded",
                "payload": {"subject": "mem_subject_a"},
                "created_at": 1.0,
            }
        )
        self.repo.append_event(
            {
                "type": "decision.recorded",
                "payload": {"subject": "mem_subject_b"},
                "created_at": 2.0,
            }
        )
        events = self.repo.list_events(
            subject="mem_subject_a", event_type="decision.recorded"
        )
        self.assertEqual(
            [event["payload"]["subject"] for event in events],
            ["mem_subject_a"],
        )
        self.assertEqual(self.repo.list_events(subject="mem_nobody"), [])

    def test_usage_ledger_contract(self):
        self.repo.append_usage_record(
            {
                "tenant_id": "a",
                "user_id": "u1",
                "character_id": "char-1",
                "conversation_id": "conv-1",
                "turn_id": "1",
                "attempt": 1,
                "provider": "openai-compatible",
                "model": "deepseek-chat",
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "cached_tokens": 200,
                "cost_micros": 850,
                "price_version": "test-v1",
                "estimated": 1,
                "status": "ok",
                "created_at": 10.0,
            }
        )
        self.repo.append_usage_record(
            {
                "tenant_id": "a",
                "user_id": "u1",
                "character_id": "char-1",
                "conversation_id": "conv-1",
                "turn_id": "1",
                "attempt": 1,
                "provider": "openai-compatible",
                "model": "deepseek-reasoner",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_micros": 0,
                "price_version": "test-v1",
                "estimated": 1,
                "status": "error",
                "error_class": "UpstreamError",
                "created_at": 11.0,
            }
        )
        self.repo.append_usage_record(
            {
                "tenant_id": "b",
                "user_id": "u2",
                "provider": "reference",
                "model": "reference",
                "prompt_tokens": 4,
                "completion_tokens": 4,
                "cost_micros": 0,
                "price_version": "test-v1",
                "created_at": 12.0,
            }
        )

        tenant_a = self.repo.list_usage_records(tenant_id="a")
        self.assertEqual(len(tenant_a), 2)
        self.assertEqual(
            [row["model"] for row in tenant_a],
            ["deepseek-reasoner", "deepseek-chat"],
        )
        self.assertEqual(
            len(self.repo.list_usage_records(user_id="u1", since=10.5)), 1
        )
        self.assertEqual(
            len(self.repo.list_usage_records(conversation_id="conv-1")), 2
        )
        totals = {
            row["group"]: row
            for row in self.repo.usage_totals("a", group_by="model")
        }
        self.assertEqual(totals["deepseek-chat"]["cost_micros"], 850)
        self.assertEqual(totals["deepseek-chat"]["prompt_tokens"], 1000)
        self.assertEqual(totals["deepseek-chat"]["estimated_records"], 1)
        self.assertEqual(totals["deepseek-chat"]["estimated_cost_micros"], 850)
        self.assertEqual(totals["deepseek-chat"]["unbilled_records"], 0)
        self.assertEqual(totals["deepseek-reasoner"]["error_records"], 1)
        self.assertEqual(totals["deepseek-reasoner"]["unbilled_records"], 1)
        self.assertEqual(
            self.repo.usage_totals("a", group_by="day")[0]["records"], 2
        )
        self.assertEqual(
            [row["group"] for row in self.repo.usage_totals("a", group_by="month")],
            ["1970-01"],
        )
        characters = self.repo.usage_totals("a", group_by="character")
        self.assertEqual([row["group"] for row in characters], ["char-1"])
        self.assertEqual(characters[0]["records"], 2)
        self.assertEqual(self.repo.list_usage_tenants(), ["a", "b"])
        self.assertEqual(self.repo.list_usage_tenants(since=10.5), ["a", "b"])
        self.assertEqual(self.repo.list_usage_tenants(since=11.5), ["b"])
        self.assertEqual(self.repo.list_usage_tenants(since=13.0), [])

        erased = self.repo.hard_delete_user_data("u1")
        self.assertEqual(erased["usage"], 2)
        self.assertEqual(self.repo.list_usage_records(user_id="u1"), [])
        self.assertEqual(len(self.repo.list_usage_records(tenant_id="b")), 1)

    def test_model_price_cards_roundtrip_and_upsert(self):
        base = {
            "model": "deepseek-chat",
            "version": "test-v1",
            "input_per_mtok": 100,
            "output_per_mtok": 200,
            "cached_per_mtok": 10,
            "currency": "usd",
            "effective_at": 0.0,
        }
        saved = self.repo.upsert_model_price(base)
        self.assertEqual(saved["currency"], "usd")
        self.repo.upsert_model_price(
            {
                "model": "deepseek-chat",
                "version": "test-v2",
                "input_per_mtok": 300,
                "output_per_mtok": 400,
                "cached_per_mtok": 30,
                "currency": "eur",
                "effective_at": 100.0,
            }
        )
        # The same card is idempotent; changing it under the same version is
        # refused because a version label must keep one meaning.
        self.assertEqual(self.repo.upsert_model_price(base), saved)
        with self.assertRaises(BadRequest):
            self.repo.upsert_model_price({**base, "input_per_mtok": 150})
        rows = self.repo.list_model_prices()
        self.assertEqual(
            [(row["version"], row["input_per_mtok"]) for row in rows],
            [("test-v1", 100), ("test-v2", 300)],
        )
        self.assertEqual(rows[0]["effective_at"], 0.0)
        self.assertEqual(rows[1]["currency"], "eur")

        with self.assertRaises(BadRequest):
            self.repo.upsert_model_price({**base, "currency": "US"})
        with self.assertRaises(BadRequest):
            self.repo.upsert_model_price({**base, "input_per_mtok": -1})
        with self.assertRaises(BadRequest):
            self.repo.upsert_model_price({**base, "version": ""})
        with self.assertRaises(BadRequest):
            self.repo.upsert_model_price({**base, "effective_at": float("inf")})

    def test_usage_rows_carry_currency(self):
        row = self.repo.append_usage_record(
            {
                "tenant_id": "a",
                "provider": "p",
                "model": "m",
                "price_version": "v1",
                "currency": "EUR",
                "created_at": 1.0,
            }
        )
        self.assertEqual(row["currency"], "eur")
        self.assertEqual(
            self.repo.usage_totals("a", group_by="model")[0]["currency"], "eur"
        )
        with self.assertRaises(BadRequest):
            self.repo.append_usage_record(
                {
                    "tenant_id": "a",
                    "provider": "p",
                    "model": "m",
                    "price_version": "v1",
                    "currency": "euros",
                }
            )

    def test_usage_spend_filters_tenant_character_and_window(self):
        for user_id, character_id, cost, created_at in (
            ("u1", "c1", 500, 10.0),
            ("u1", "c1", 300, 20.0),
            ("u1", "c2", 900, 15.0),
            ("u2", "c1", 700, 15.0),
        ):
            self.repo.append_usage_record(
                {
                    "tenant_id": "a",
                    "user_id": user_id,
                    "character_id": character_id,
                    "provider": "test",
                    "model": "reference",
                    "cost_micros": cost,
                    "price_version": "test-v1",
                    "created_at": created_at,
                }
            )

        self.assertEqual(self.repo.usage_spend("a"), 2400)
        self.assertEqual(self.repo.usage_spend("a", character_id="c1"), 1500)
        self.assertEqual(self.repo.usage_spend("a", since=12.0), 1900)
        self.assertEqual(
            self.repo.usage_spend("a", character_id="c1", since=15.0), 1000
        )
        self.assertEqual(self.repo.usage_spend("b"), 0)

        self.repo.append_usage_record(
            {
                "tenant_id": "a",
                "provider": "budget",
                "model": "budget",
                "price_version": "test-v1",
                "status": "rejected",
                "cost_micros": 999,
                "created_at": 30.0,
            }
        )
        # A rejection is auditable but never billable.
        self.assertEqual(self.repo.usage_spend("a"), 2400)
        row = self.repo.list_usage_records(tenant_id="a", limit=1)[0]
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["cost_micros"], 0)

    def test_usage_aggregation_is_per_currency(self):
        for model, cost, currency, created_at in (
            ("alpha", 500, "usd", 10.0),
            ("alpha", 700, "gbp", 11.0),
            ("alpha", 300, "usd", 12.0),
            ("beta", 100, "gbp", 13.0),
        ):
            self.repo.append_usage_record(
                {
                    "tenant_id": "a",
                    "provider": "test",
                    "model": model,
                    "cost_micros": cost,
                    "price_version": "test-v1",
                    "currency": currency,
                    "created_at": created_at,
                }
            )

        rows = self.repo.usage_totals("a", group_by="model")
        buckets = {(row["group"], row["currency"]): row for row in rows}
        self.assertEqual(
            sorted(buckets),
            [("alpha", "gbp"), ("alpha", "usd"), ("beta", "gbp")],
        )
        self.assertNotIn("mixed", {row["currency"] for row in rows})
        self.assertEqual(buckets[("alpha", "usd")]["cost_micros"], 800)
        self.assertEqual(buckets[("alpha", "usd")]["records"], 2)
        self.assertEqual(buckets[("alpha", "gbp")]["cost_micros"], 700)
        # A spend figure is only meaningful inside one currency.
        self.assertEqual(self.repo.usage_spend("a", currency="usd"), 800)
        self.assertEqual(self.repo.usage_spend("a", currency="gbp"), 800)

    def test_usage_spend_reads_a_currency_code_in_any_case(self):
        # seat 1 F1: "USD" is the same currency as "usd". Returning 0 for the
        # capitalised spelling silently reports an unbilled tenant.
        for currency, cost in (("usd", 500), ("gbp", 700)):
            self.repo.append_usage_record(
                {
                    "tenant_id": "a",
                    "provider": "test",
                    "model": "alpha",
                    "cost_micros": cost,
                    "price_version": "test-v1",
                    "currency": currency,
                    "created_at": 10.0,
                }
            )

        self.assertEqual(self.repo.usage_spend("a", currency="USD"), 500)
        self.assertEqual(self.repo.usage_spend("a", currency="Usd"), 500)
        self.assertEqual(self.repo.usage_spend("a", currency="GBP"), 700)
        self.assertEqual(self.repo.usage_spend("a", currency=" eur "), 0)

    def test_moderation_and_blocks(self):
        self.repo.append_moderation(
            {
                "content_type": "message",
                "content_id": "msg_1",
                "action": "report",
                "labels": ["spam"],
                "reporter_id": "u",
                "reason": "spam",
            }
        )
        self.assertEqual(len(self.repo.list_moderation()), 1)
        self.repo.add_block("u", "target")
        self.assertTrue(self.repo.is_blocked("u", "target"))
        self.assertFalse(self.repo.is_blocked("target", "u"))

    def test_list_blocks_returns_created_at_and_refreshes_it(self):
        self.repo.add_block("u", "target", tenant_id="a")
        first = self.repo.list_blocks("u")[0]["created_at"]
        self.assertIsInstance(first, float)

        time.sleep(0.01)
        self.repo.add_block("u", "target", tenant_id="a")

        rows = self.repo.list_blocks("u")
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            (rows[0]["tenant_id"], rows[0]["user_id"], rows[0]["target_id"]),
            ("a", "u", "target"),
        )
        self.assertGreater(rows[0]["created_at"], first)
        self.assertTrue(self.repo.is_blocked("u", "target"))
        self.assertTrue(self.repo.is_blocked("u", "target", "a"))
        self.assertFalse(self.repo.is_blocked("u", "target", "b"))

    def test_list_blocks_spans_tenants_filters_owner_orders_and_limits(self):
        with mock.patch("time.time", side_effect=[100.0, 200.0, 300.0]):
            self.repo.add_block("u", "older", tenant_id="a")
            self.repo.add_block("u", "newest", tenant_id="b")
            self.repo.add_block("other", "secret", tenant_id="b")

        rows = self.repo.list_blocks("u")
        self.assertEqual(
            [(row["tenant_id"], row["user_id"], row["target_id"]) for row in rows],
            [("b", "u", "newest"), ("a", "u", "older")],
        )
        self.assertEqual(self.repo.list_blocks("u", limit=1), rows[:1])
        self.assertEqual(self.repo.list_blocks("u", limit=0), [])
        self.assertEqual(self.repo.list_blocks("nobody"), [])

    def test_list_blocks_tie_breaks_on_ids(self):
        with mock.patch("time.time", return_value=100.0):
            self.repo.add_block("u", "z", tenant_id="b")
            self.repo.add_block("u", "a", tenant_id="b")
            self.repo.add_block("u", "m", tenant_id="a")

        self.assertEqual(
            [
                (row["tenant_id"], row["target_id"])
                for row in self.repo.list_blocks("u")
            ],
            [("a", "m"), ("b", "a"), ("b", "z")],
        )

    def test_failed_transaction_restores_blocks(self):
        self.repo.add_block("u", "kept")
        with self.assertRaises(RuntimeError):
            with self.repo.transaction():
                self.repo.add_block("u", "rolled-back")
                raise RuntimeError("rollback")

        self.assertEqual(
            [row["target_id"] for row in self.repo.list_blocks("u")], ["kept"]
        )
        self.assertTrue(self.repo.is_blocked("u", "kept"))
        self.assertFalse(self.repo.is_blocked("u", "rolled-back"))

    def test_billing_tenant_scope(self):
        self.repo.save_subscription(
            {
                "tenant_id": "a",
                "user_id": "u",
                "plan": "plus",
                "status": "active",
                "expires_at": 1.0,
                "updated_at": 1.0,
            }
        )
        self.repo.save_subscription(
            {
                "tenant_id": "b",
                "user_id": "u",
                "plan": "pro",
                "status": "active",
                "expires_at": 2.0,
                "updated_at": 2.0,
            }
        )
        self.assertEqual(self.repo.get_subscription("u", "a")["plan"], "plus")
        self.assertEqual(self.repo.get_subscription("u", "b")["plan"], "pro")

        self.repo.append_transaction(
            {
                "tenant_id": "a",
                "user_id": "u",
                "sku": "coins.a",
                "amount": 1.0,
                "currency": "USD",
                "provider": "internal",
                "status": "succeeded",
            }
        )
        self.repo.append_transaction(
            {
                "tenant_id": "b",
                "user_id": "u",
                "sku": "coins.b",
                "amount": 2.0,
                "currency": "USD",
                "provider": "internal",
                "status": "succeeded",
            }
        )
        self.assertEqual(len(self.repo.list_transactions("u", "a")), 1)
        self.assertEqual(len(self.repo.list_transactions("u", "b")), 1)

    def test_feature_flags_upsert_and_report_what_they_replaced(self):
        """Contract: one row per flag, and the flip names its predecessor.

        Both adapters must agree on the ``before`` value, because the audit row
        is written from it: an adapter that answered ``None`` on the second flip
        would make the log claim the flag went from unset to off twice.
        """

        self.assertIsNone(self.repo.get_feature_flag("webhooks.delivery"))
        first = self.repo.set_feature_flag(
            "webhooks.delivery", False, actor="op-a", now=100.0
        )
        self.assertIsNone(first["before"])
        self.assertIs(first["enabled"], False)
        self.assertEqual(first["updated_by"], "op-a")

        second = self.repo.set_feature_flag(
            "webhooks.delivery", True, actor="op-b", now=200.0
        )
        self.assertIs(second["before"], False)
        self.assertIs(second["enabled"], True)
        self.assertEqual(second["updated_at"], 200.0)
        self.assertEqual(second["updated_by"], "op-b")

        rows = self.repo.list_feature_flags()
        self.assertEqual([row["name"] for row in rows], ["webhooks.delivery"])
        self.assertIs(rows[0]["enabled"], True)
        self.assertIs(self.repo.get_feature_flag("webhooks.delivery")["enabled"], True)

    def test_resolve_moderation_is_one_terminal_decision(self):
        """Contract: both adapters answer the same three outcomes."""

        self.repo.append_moderation(
            {
                "tenant_id": "a",
                "content_type": "message",
                "content_id": "c_1",
                "action": "queued",
                "labels": [],
                "reporter_id": "u",
                "reason": "report",
            }
        )
        self.assertEqual(
            self.repo.resolve_moderation("c_1", "block", actor="op", tenant_id="a"),
            "resolved",
        )
        self.assertEqual(
            self.repo.resolve_moderation("c_1", "allow", actor="op", tenant_id="a"),
            "already_resolved",
        )
        self.assertEqual(
            self.repo.resolve_moderation("missing", "block", tenant_id="a"),
            "not_found",
        )
        # Another tenant cannot resolve it, and cannot see it either.
        self.assertEqual(
            self.repo.resolve_moderation("c_1", "block", tenant_id="b"),
            "not_found",
        )
        rows = self.repo.list_moderation(tenant_id="a")
        self.assertEqual([row["action"] for row in rows], ["block", "queued"])

    def test_moderation_and_block_tenant_scope(self):
        self.repo.append_moderation(
            {
                "tenant_id": "a",
                "content_type": "message",
                "action": "report",
                "labels": [],
            }
        )
        self.repo.append_moderation(
            {
                "tenant_id": "b",
                "content_type": "message",
                "action": "report",
                "labels": [],
            }
        )
        self.assertEqual(len(self.repo.list_moderation(tenant_id="a")), 1)
        self.assertEqual(len(self.repo.list_moderation(tenant_id="b")), 1)
        self.repo.add_block("u", "t", tenant_id="a")
        self.assertTrue(self.repo.is_blocked("u", "t", "a"))
        self.assertFalse(self.repo.is_blocked("u", "t", "b"))

    def test_hard_delete_erases_blocks_and_cached_responses(self):
        self.repo.add_block("u1", "enemy")
        self.repo.add_block("u2", "friend")
        for user_id in ("u1", "u2"):
            self.repo.save_subscription(
                {"user_id": user_id, "plan": "plus", "status": "active",
                 "expires_at": 9.0}
            )
        # u1's cached response carries its own id; u2's only mentions u1 in prose.
        self.repo.save_idempotency(
            "k-u1", "POST", "/v1/messages", 200,
            {"reply": "hello", "relationship": {"user_id": "u1"},
             "memory_written": [{"text": "My card is 4111 1111 1111 1111."}]},
        )
        self.repo.save_idempotency(
            "k-u2", "POST", "/v1/messages", 200,
            {"reply": "u1 mentioned a card", "relationship": {"user_id": "u2"}},
        )

        erased = self.repo.hard_delete_user_data("u1")

        self.assertEqual(
            (erased["blocks"], erased["idempotency"], erased["subscriptions"]),
            (1, 1, 1),
        )
        self.assertFalse(self.repo.is_blocked("u1", "enemy"))
        self.assertTrue(self.repo.is_blocked("u2", "friend"))
        self.assertEqual(self.repo.list_blocks("u1"), [])
        self.assertEqual(
            [row["target_id"] for row in self.repo.list_blocks("u2")], ["friend"]
        )
        self.assertIsNone(self.repo.get_idempotency("k-u1"))
        self.assertIsNotNone(self.repo.get_idempotency("k-u2"))
        self.assertIsNone(self.repo.get_subscription("u1"))
        self.assertIsNotNone(self.repo.get_subscription("u2"))

    def test_erase_removes_cached_response_by_subject_message_id(self):
        self.repo.save_conversation(
            {"id": "conv_u1", "character_id": "lar_1", "user_id": "u1",
             "branch_id": "main", "parent_id": None, "turn": 1,
             "created_at": 1.0}
        )
        self.repo.append_message(
            {"id": "msg_u1", "conversation_id": "conv_u1", "role": "user",
             "text": "hello", "turn": 1, "engine": None, "created_at": 2.0,
             "meta": {}}
        )
        self.repo.save_idempotency(
            "k-msg", "POST", "/v1/messages", 200,
            {"reply": "cached", "source_ids": ["msg_u1"]},
        )
        self.repo.save_idempotency(
            "k-other", "POST", "/v1/messages", 200,
            {"reply": "conv_u1 is just text, msg_u1 too",
             "source_id": "msg_other"},
        )

        erased = self.repo.hard_delete_user_data("u1")

        self.assertEqual(erased["idempotency"], 1)
        self.assertIsNone(self.repo.get_idempotency("k-msg"))
        self.assertIsNotNone(self.repo.get_idempotency("k-other"))

    def test_webhook_event_idempotency(self):
        self.assertTrue(
            self.repo.record_webhook_event(
                "stripe", "evt_1", "tenant-a", "checkout.session.completed", {"id": "evt_1"}
            )
        )
        self.assertFalse(
            self.repo.record_webhook_event(
                "stripe", "evt_1", "tenant-a", "checkout.session.completed", {"id": "evt_1"}
            )
        )
        events = self.repo.list_webhook_events(tenant_id="tenant-a")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_id"], "evt_1")

    def test_job_lifecycle(self):
        job = self.repo.enqueue_job(
            {"type": "x", "payload": {}, "available_at": 0.0, "created_at": 0.0}
        )
        claimed = self.repo.claim_job(0.0)
        self.assertEqual(claimed["id"], job["id"])
        self.repo.complete_job(job["id"])
        self.assertEqual(self.repo.job_stats().get("done"), 1)

    def test_priority_orders_claims_on_every_adapter(self):
        # #58: the same fixture and the same expected order on in-memory,
        # SQLite and Postgres. The SQLite and Postgres statements spell the
        # aging arithmetic in their own scalar functions, so a drift between
        # them is a real bug rather than a formatting difference.
        low = self.repo.enqueue_job(
            {"type": "low", "payload": {}, "available_at": 0.0, "created_at": 0.0}
        )
        high = self.repo.enqueue_job(
            {"type": "high", "payload": {}, "available_at": 0.0, "created_at": 0.0,
             "priority": 5}
        )
        self.assertEqual(self.repo.claim_job(0.0)["id"], high["id"])
        self.assertEqual(self.repo.claim_job(0.0)["id"], low["id"])

    def test_aging_overtakes_a_fresh_higher_priority_job_on_every_adapter(self):
        old = self.repo.enqueue_job(
            {"type": "old", "payload": {}, "available_at": 0.0, "created_at": 0.0}
        )
        fresh = self.repo.enqueue_job(
            {"type": "fresh", "payload": {}, "available_at": 900.0,
             "created_at": 900.0, "priority": 2}
        )
        claimed = self.repo.claim_job(900.0)
        self.assertEqual(claimed["id"], old["id"])
        self.assertEqual(self.repo.claim_job(900.0)["id"], fresh["id"])

    def test_disabling_aging_keeps_the_declared_priority_on_every_adapter(self):
        # #371: the SQL adapters bound `QUEUE_AGING_SECONDS or 1.0`, so zero
        # became a one-second divisor and every waiting job collected the full
        # cap — the documented "non-positive disables aging" inverted into
        # "zero is the harshest aging". Same fixture the aging test uses, with
        # the knob off: the fresh priority-4 job must win because nothing aged.
        # Waits under the cap: with the old one-second divisor every waiting
        # job saturated at +10 and priority decided, which *looks* like "aging
        # is off". The divergence needs a wait the bug can count: 5 seconds of
        # waiting must not beat a four-point priority gap when the knob is off.
        self.repo.enqueue_job(
            {"type": "old", "payload": {}, "available_at": 1000.0,
             "created_at": 1000.0}
        )
        fresh = self.repo.enqueue_job(
            {"type": "fresh", "payload": {}, "available_at": 1005.0,
             "created_at": 1005.0, "priority": 4}
        )
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            claimed = self.repo.claim_job(1005.0)
        self.assertEqual(claimed["id"], fresh["id"])

    def test_job_stats_depth_is_pending_only_on_every_adapter(self):
        # Two priority-3 jobs: one is claimed, one stays pending, so the depth
        # must read 1 rather than 2 or 0. The completed priority-0 job must
        # not appear at all: a done job is not backlog (#58).
        self.repo.enqueue_job(
            {"type": "a", "payload": {}, "available_at": 0.0, "created_at": 0.0,
             "priority": 3, "tenant_id": "acme"}
        )
        self.repo.enqueue_job(
            {"type": "b", "payload": {}, "available_at": 0.0, "created_at": 0.0,
             "priority": 3, "tenant_id": "acme"}
        )
        done = self.repo.enqueue_job(
            {"type": "c", "payload": {}, "available_at": 0.0, "created_at": 0.0,
             "tenant_id": "acme"}
        )
        self.repo.complete_job(done["id"])
        self.repo.claim_job(0.0)
        stats = self.repo.job_stats()
        self.assertEqual(stats["priority:3"], 1)
        self.assertEqual(stats["tenant:acme"], 1)
        self.assertEqual(stats["done"], 1)
        self.assertNotIn("priority:0", stats)

    def test_a_claim_spends_a_persisted_tenant_credit(self):
        # The contract for DRR: without any skip list, the adapter that just
        # served a tenant ranks it behind a tenant that has not been served,
        # and the balance is in the database rather than in the caller.
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            for index, tenant in enumerate(["bulk", "bulk", "bulk", "chat"]):
                self.repo.enqueue_job(
                    {
                        "type": "noop",
                        "payload": {"n": index},
                        "available_at": 0.0,
                        "created_at": float(index) / 1000.0,
                        "tenant_id": tenant,
                    }
                )
            first = self.repo.claim_job(10.0)
            second = self.repo.claim_job(10.0)
        self.assertEqual(
            [first["tenant_id"], second["tenant_id"]], ["bulk", "chat"]
        )
        self.assertGreaterEqual(self.repo.credit_queue_tenants(now=11.0), 1)

    def test_skip_tenants_is_honoured_by_every_adapter(self):
        # The tenant filter belongs to the claim query: a batch that skipped a
        # tenant after choosing it would return nothing while other tenants'
        # work sat unclaimed in the same queue (#58).
        for index in range(3):
            self.repo.enqueue_job(
                {"type": "bulk", "payload": {}, "available_at": 0.0,
                 "created_at": float(index) / 1000.0, "tenant_id": "bulk"}
            )
        self.repo.enqueue_job(
            {"type": "chat", "payload": {}, "available_at": 0.0,
             "created_at": 0.5, "tenant_id": "chat"}
        )
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            self.assertEqual(self.repo.claim_job(1000.0)["tenant_id"], "bulk")
            starved = self.repo.claim_job(1000.0, skip_tenants=("bulk",))
            self.assertEqual(starved["tenant_id"], "chat")
            self.assertIsNone(
                self.repo.claim_job(1000.0, skip_tenants=("bulk", "chat"))
            )
        # A skipped tenant's job stays pending: skipping is not consuming.
        self.assertEqual(self.repo.job_stats(tenant_id="bulk")["pending"], 2)

    def test_job_stats_narrows_to_one_tenant_on_every_adapter(self):
        # `--tenant` must narrow every number, including the dead-letter count:
        # filtering only the depth keys would leave "dead" reporting the whole
        # table and make the two halves of one report disagree (#58).
        #
        # created_at orders the claim, so the doomed job is enqueued first;
        # otherwise the retryable one is claimed and the tenant keeps its row.
        self.repo.enqueue_job(
            {"type": "b", "payload": {}, "available_at": 0.0, "created_at": 0.0,
             "tenant_id": "acme", "max_attempts": 1}
        )
        self.repo.enqueue_job(
            {"type": "a", "payload": {}, "available_at": 0.0, "created_at": 10.0,
             "tenant_id": "acme"}
        )
        self.repo.enqueue_job(
            {"type": "c", "payload": {}, "available_at": 0.0, "created_at": 20.0,
             "tenant_id": "other"}
        )
        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            failing = self.repo.claim_job(100.0)
        self.assertEqual(failing["tenant_id"], "acme")
        self.repo.fail_job(failing["id"], "boom", retry_at=0.0)

        acme = self.repo.job_stats(tenant_id="acme")
        self.assertEqual(acme["pending"], 1)
        self.assertEqual(acme["dead"], 1)
        self.assertEqual(self.repo.job_stats()["pending"], 2)
        self.assertEqual(self.repo.job_stats()["dead"], 1)
        self.assertEqual(self.repo.job_aging(tenant_id="acme")["pending_total"], 1)

    def test_job_aging_reports_timestamps_not_ages_on_every_adapter(self):
        # Aging is off for this fixture so priority alone decides the claim:
        # with the default divisor the aged priority-7 row would win and the
        # test would be measuring aging instead of the aging report.
        self.repo.enqueue_job(
            {"type": "a", "payload": {}, "available_at": 0.0, "created_at": 0.0,
             "priority": 2, "tenant_id": "acme"}
        )
        self.repo.enqueue_job(
            {"type": "b", "payload": {}, "available_at": 0.0, "created_at": 50.0,
             "priority": 7, "tenant_id": "acme"}
        )
        self.repo.enqueue_job(
            {"type": "c", "payload": {}, "available_at": 0.0, "created_at": 10.0,
             "priority": 2, "tenant_id": "acme"}
        )

        aging = self.repo.job_aging()
        self.assertEqual(aging["pending_total"], 3)
        self.assertEqual(aging["oldest_pending"], 0.0)
        self.assertEqual(aging["by_priority"], {"2": 0.0, "7": 50.0})

        with mock.patch.object(repository, "QUEUE_AGING_SECONDS", 0.0):
            claimed = self.repo.claim_job(1000.0)
        self.assertEqual(claimed["priority"], 7)

        # A claimed job leaves the pending set, so its level disappears from
        # the report instead of freezing at its last value (#58).
        aging = self.repo.job_aging()
        self.assertEqual(aging["pending_total"], 2)
        self.assertEqual(aging["by_priority"], {"2": 0.0})
        # Same type on every adapter: MIN() is a Decimal on Postgres, and a
        # Decimal would compare unequal to the float the CLI expects.
        self.assertIsInstance(aging["oldest_pending"], float)
        self.assertIsInstance(aging["by_priority"]["2"], float)

    def test_job_aging_is_empty_rather_than_zero_on_an_empty_queue(self):
        # None, not 0.0: a zero timestamp reads as "waited since the epoch",
        # which is the opposite of what an empty queue means (#58).
        self.assertEqual(
            self.repo.job_aging(),
            {"oldest_pending": None, "by_priority": {}, "pending_total": 0},
        )
        self.repo.enqueue_job(
            {"type": "a", "payload": {}, "available_at": 0.0, "created_at": 5.0,
             "priority": 1, "tenant_id": "acme"}
        )
        self.assertEqual(self.repo.job_aging(tenant_id="other")["pending_total"], 0)
        self.assertEqual(self.repo.job_aging(tenant_id="acme")["pending_total"], 1)

    def test_exhausted_job_becomes_dead_with_its_whole_history(self):
        job = self.repo.enqueue_job(
            {"type": "x", "payload": {"k": 1}, "available_at": 0.0,
             "created_at": 0.0, "max_attempts": 1}
        )
        self.repo.claim_job(0.0)
        self.repo.fail_job(job["id"], "boom", 0.0)
        stats = self.repo.job_stats()
        self.assertEqual(stats["dead"], 1)
        self.assertNotIn("failed", stats)
        dead = self.repo.list_jobs(status="dead")[0]
        self.assertEqual(dead["last_error"], "boom")
        self.assertEqual(len(dead["attempt_errors"]), 1)
        self.assertEqual(dead["attempt_errors"][0]["error"], "boom")
        self.assertGreater(dead["dead_at"], 0)
        # The payload survives: a dead job is replayable, not a tombstone.
        self.assertEqual(dead["payload"], {"k": 1})

    def test_replay_puts_dead_jobs_back_with_a_fresh_attempt_budget(self):
        job = self.repo.enqueue_job(
            {"type": "x", "payload": {}, "available_at": 0.0,
             "created_at": 0.0, "max_attempts": 1, "tenant_id": "acme"}
        )
        other = self.repo.enqueue_job(
            {"type": "y", "payload": {}, "available_at": 0.0,
             "created_at": 0.0, "max_attempts": 1, "tenant_id": "other"}
        )
        for job_id in (job["id"], other["id"]):
            self.repo.claim_job(0.0)
            self.repo.fail_job(job_id, "boom", 0.0)
        self.assertEqual(self.repo.job_stats()["dead"], 2)
        # Tenant scoping: replaying acme must not revive someone else's job.
        self.assertEqual(self.repo.replay_dead_jobs(tenant_id="acme", now=50.0), 1)
        stats = self.repo.job_stats()
        self.assertEqual(stats["dead"], 1)
        self.assertEqual(stats["pending"], 1)
        replayed = self.repo.list_jobs(status="pending")[0]
        self.assertEqual(replayed["id"], job["id"])
        self.assertEqual(replayed["attempts"], 0)
        self.assertIsNone(replayed["dead_at"])
        # History is kept: the replay decision was informed by it.
        self.assertEqual(len(replayed["attempt_errors"]), 1)
        # A replayed job claims again, which is the whole point.
        self.assertEqual(self.repo.claim_job(50.0)["id"], job["id"])

    def test_replaying_zero_dead_jobs_is_not_an_error(self):
        self.assertEqual(self.repo.replay_dead_jobs(limit=10, now=1.0), 0)
        self.assertEqual(self.repo.replay_dead_jobs(limit=0, now=1.0), 0)

    def test_idempotency_and_stats(self):
        self.repo.save_idempotency(
            "key", "POST", "/v1/x", 201, {"ok": True}, body_hash="hash"
        )
        cached = self.repo.get_idempotency("key")
        self.assertEqual(cached["status"], 201)
        self.assertTrue(cached["response"]["ok"])
        self.assertEqual(cached["body_hash"], "hash")
        self.assertGreater(cached["expires_at"], 0)
        self.assertIn("characters", self.repo.stats())

    def test_idempotency_expires(self):
        self.repo.save_idempotency(
            "old", "POST", "/v1/x", 200, {"ok": True}, ttl=-1
        )
        self.assertIsNone(self.repo.get_idempotency("old"))

    # ------------------------------------------------------------- provenance
    def _trace(self, turn_id="conv_1:1", **overrides):
        trace = {
            "turn_id": turn_id,
            "tenant_id": "default",
            "user_id": "u1",
            "conversation_id": "conv_1",
            "turn": 1,
            "trace_id": "a" * 32,
            "spans": [
                {
                    "name": "chat.turn",
                    "span_id": "b" * 16,
                    "parent_span_id": None,
                    "trace_id": "a" * 32,
                    "started_at": 1.0,
                    "ended_at": 1.5,
                    "duration_ms": 500.0,
                    "status": "ok",
                    "attributes": {"turn": 1},
                }
            ],
            "prompt_hash": "hash",
            "prompt_preview": "user: hi",
            "status": "ok",
            "created_at": 1.0,
            "updated_at": 1.0,
        }
        trace.update(overrides)
        return trace

    def _seed_trace_conversations(self):
        for conversation_id, user_id in (("conv_1", "u1"), ("conv_2", "u2")):
            self.repo.save_conversation(
                {
                    "id": conversation_id,
                    "character_id": "lar_1",
                    "user_id": user_id,
                    "branch_id": "main",
                    "parent_id": None,
                    "turn": 1,
                    "created_at": 1.0,
                }
            )

    def test_turn_trace_roundtrip_and_filters(self):
        self._seed_trace_conversations()
        self.repo.save_turn_trace(self._trace())
        self.repo.save_turn_trace(
            self._trace(
                "conv_2:1",
                conversation_id="conv_2",
                user_id="u2",
                trace_id="c" * 32,
                created_at=2.0,
            )
        )

        loaded = self.repo.get_turn_trace("conv_1:1")
        self.assertEqual(loaded["trace_id"], "a" * 32)
        self.assertEqual(loaded["spans"][0]["name"], "chat.turn")
        self.assertIsNone(self.repo.get_turn_trace("conv_1:1", tenant_id="other"))

        self.assertEqual(
            [row["turn_id"] for row in self.repo.list_turn_traces(user_id="u1")],
            ["conv_1:1"],
        )
        self.assertEqual(
            [
                row["turn_id"]
                for row in self.repo.list_turn_traces(conversation_id="conv_2")
            ],
            ["conv_2:1"],
        )
        self.assertEqual(
            [row["turn_id"] for row in self.repo.list_turn_traces(since=1.5)],
            ["conv_2:1"],
        )
        self.assertEqual(
            [row["turn_id"] for row in self.repo.list_turn_traces(limit=1)],
            ["conv_2:1"],
        )
        self.assertEqual(self.repo.list_turn_traces(limit=0), [])

    def test_turn_trace_save_is_an_upsert(self):
        self._seed_trace_conversations()
        self.repo.save_turn_trace(self._trace())
        self.repo.save_turn_trace(
            self._trace(status="error", prompt_preview="user: [redacted]")
        )
        rows = self.repo.list_turn_traces()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "error")
        self.assertEqual(rows[0]["prompt_preview"], "user: [redacted]")

    def test_turn_trace_prune(self):
        self._seed_trace_conversations()
        self.repo.save_turn_trace(self._trace(created_at=1.0))
        self.repo.save_turn_trace(
            self._trace("conv_1:2", turn=2, created_at=10.0,
                        trace_id="d" * 32)
        )
        self.assertEqual(self.repo.prune_turn_traces(5.0), 1)
        self.assertEqual(
            [row["turn_id"] for row in self.repo.list_turn_traces()],
            ["conv_1:2"],
        )

    def test_turn_trace_rejects_malformed_rows(self):
        with self.assertRaises(BadRequest):
            self.repo.save_turn_trace(self._trace(trace_id="not-hex"))
        with self.assertRaises(BadRequest):
            self.repo.save_turn_trace(self._trace(spans="not-a-list"))
        too_many = self._trace(spans=[{"name": "x", "span_id": "e" * 16}] * 129)
        with self.assertRaises(BadRequest):
            self.repo.save_turn_trace(too_many)
    def _turn_record(self, **overrides):
        record = {
            "tenant_id": "t1", "user_id": "u1", "conversation_id": "conv_1",
            "turn": 1, "character_id": "chr_1",
            "prompt_text": "system: be kind\nuser: hello",
            "retrieval": [{"memory_id": "mem_1"}], "params": {"temperature": 0.2},
            "output_text": "hello back", "created_at": 1.0,
        }
        record.update(overrides)
        return record

    @staticmethod
    def _digests(record):
        return (
            hashlib.sha256(record["prompt_text"].encode()).hexdigest(),
            hashlib.sha256(record["output_text"].encode()).hexdigest(),
        )

    def test_turn_record_roundtrip_recomputes_hashes(self):
        saved = self.repo.save_turn_record(self._turn_record(prompt_hash="x"))
        self.assertEqual(
            (saved["prompt_hash"], saved["output_hash"]), self._digests(saved)
        )
        self.assertEqual(
            self.repo.get_turn_record("conv_1", 1, tenant_id="t1"), saved
        )
        self.assertEqual(saved["retrieval"], [{"memory_id": "mem_1"}])

    def test_a_retried_finalisation_replaces_one_tenant_scoped_turn(self):
        self.repo.save_turn_record(self._turn_record())
        self.repo.save_turn_record(
            self._turn_record(output_text="the corrected reply", created_at=2.0)
        )
        self.repo.save_turn_record(
            self._turn_record(tenant_id="t2", conversation_id="conv_2")
        )
        loaded = self.repo.get_turn_record("conv_1", 1, tenant_id="t1")
        self.assertEqual(loaded["output_text"], "the corrected reply")
        self.assertEqual(loaded["created_at"], 2.0)
        self.assertIsNone(self.repo.get_turn_record("conv_2", 1, tenant_id="t1"))

    def test_turn_records_list_newest_first_and_scope(self):
        for conversation, turn, tenant, created in (
            ("conv_1", 1, "t1", 1.0),
            ("conv_1", 2, "t1", 3.0),
            ("conv_2", 1, "t1", 2.0),
            ("conv_2", 1, "t2", 4.0),
        ):
            self.repo.save_turn_record(
                self._turn_record(
                    conversation_id=conversation,
                    turn=turn,
                    tenant_id=tenant,
                    created_at=created,
                )
            )
        rows = self.repo.list_turn_records(tenant_id="t1", limit=10)
        self.assertEqual(
            [(row["conversation_id"], row["turn"]) for row in rows],
            [("conv_1", 2), ("conv_2", 1), ("conv_1", 1)],
        )
        self.assertEqual(
            [row["turn"] for row in self.repo.list_turn_records(
                tenant_id="t1", conversation_id="conv_1"
            )],
            [2, 1],
        )
        self.assertEqual(self.repo.list_turn_records(limit=0), [])
        self.assertEqual(len(self.repo.list_turn_records(tenant_id="t2")), 1)

    def test_turn_record_rejects_a_missing_identity_or_bad_json(self):
        for bad in (
            {"conversation_id": ""}, {"turn": 0}, {"retrieval": {"bad": True}}
        ):
            with self.assertRaises(BadRequest):
                self.repo.save_turn_record(self._turn_record(**bad))

    def test_a_fractional_or_boolean_turn_is_refused_not_truncated(self):
        # #56 review F3: int(1.9) and int(True) both used to become turn 1,
        # silently overwriting the real turn 1.
        for bad in (1.9, True, "2"):
            with self.assertRaises(BadRequest):
                self.repo.save_turn_record(self._turn_record(turn=bad))

    def test_a_colon_in_a_component_cannot_merge_two_turn_keys(self):
        # #56 review F2: the id is the upsert key, so the triple must survive
        # a conversation id that itself contains the separator.
        first = self.repo.save_turn_record(self._turn_record(conversation_id="conv:a"))
        second = self.repo.save_turn_record(
            self._turn_record(conversation_id="conv", turn=2)
        )
        self.assertNotEqual(first["id"], second["id"])
        self.assertIsNotNone(self.repo.get_turn_record("conv:a", 1, tenant_id="t1"))
        self.assertIsNotNone(self.repo.get_turn_record("conv", 2, tenant_id="t1"))

    def test_turn_records_are_pruned_and_erased_with_the_subject(self):
        self.repo.save_turn_record(self._turn_record(created_at=1.0))
        self.repo.save_turn_record(
            self._turn_record(tenant_id="t2", user_id="u2",
                              conversation_id="conv_2", created_at=10.0)
        )
        self.assertEqual(self.repo.prune_turn_records(5.0), 1)
        self.assertIsNone(self.repo.get_turn_record("conv_1", 1))
        self.assertIsNotNone(
            self.repo.get_turn_record("conv_2", 1, tenant_id="t2")
        )
        erased = self.repo.hard_delete_user_data("u2")
        self.assertEqual(erased["turn_records"], 1)
        self.assertIsNone(self.repo.get_turn_record("conv_2", 1, tenant_id="t2"))

    def test_a_failed_reservation_is_retried_not_replayed(self):
        # #235 review F1: a 5xx must not become the cached answer for the key.
        begun = self.repo.begin_idempotency(
            "retry", "POST", "/v1/x", "hash", ttl=60, lease=5, owner="first"
        )
        self.assertEqual(begun["outcome"], "owner")
        self.assertTrue(
            self.repo.finish_idempotency(
                "retry",
                "first",
                500,
                {"error": {"code": "internal_error"}},
                {},
                ttl=60,
            )
        )
        retried = self.repo.begin_idempotency(
            "retry", "POST", "/v1/x", "hash", ttl=60, lease=5, owner="second"
        )
        self.assertEqual(retried["outcome"], "owner")
        self.assertTrue(
            self.repo.finish_idempotency(
                "retry",
                "second",
                201,
                {"ok": True},
                {"Content-Type": "application/json"},
                ttl=60,
            )
        )
        replay = self.repo.begin_idempotency(
            "retry", "POST", "/v1/x", "hash", ttl=60, lease=5, owner="third"
        )
        self.assertEqual(replay["outcome"], "replay")
        self.assertEqual(replay["row"]["status_code"], 201)

    def test_a_legacy_save_does_not_clobber_a_reservation(self):
        # #235 review F3: save_idempotency must not reset lifecycle fields of
        # a row another request currently holds.
        begun = self.repo.begin_idempotency(
            "held", "POST", "/v1/x", "hash", ttl=60, lease=60, owner="holder"
        )
        self.assertEqual(begun["outcome"], "owner")
        self.repo.save_idempotency("held", "POST", "/v1/x", 201, {"legacy": True})
        row = self.repo.get_idempotency("held")
        self.assertEqual(row["state"], "in_flight")
        self.assertEqual(row["owner"], "holder")
        self.assertEqual(row["status"], 0)

    def _retrieval(self, turn_id="conv_1:1", **overrides):
        record = {
            "turn_id": turn_id,
            "tenant_id": "default",
            "user_id": "u1",
            "conversation_id": "conv_1",
            "turn": 1,
            "query_hash": "q" * 64,
            "candidate_count": 1,
            "selected_count": 1,
            "truncated": False,
            "dense": False,
            "candidates": [
                {
                    "memory_id": "mem_1",
                    "kind": "fact",
                    "text": "The keeper prefers tea.",
                    "text_truncated": False,
                    "branch_id": "main",
                    "source_turn": 1,
                    "source_id": "msg_1",
                    "status": "active",
                    "rank": 1,
                    "selected": True,
                    "dropped_reason": None,
                    "score": 0.9,
                    "components": {
                        "jaccard": 0.4,
                        "dense": None,
                        "graph": None,
                        "importance": 0.5,
                        "recency": 1.0,
                        "trust": 0.8,
                    },
                    "matched_terms": ["tea"],
                    "reason": "matched 1 query term",
                }
            ],
            "created_at": 1.0,
            "updated_at": 1.0,
        }
        record.update(overrides)
        return record

    def test_turn_retrieval_roundtrip_and_filters(self):
        self.repo.save_turn_retrieval(self._retrieval())
        self.repo.save_turn_retrieval(
            self._retrieval(
                "conv_2:1",
                conversation_id="conv_2",
                user_id="u2",
                created_at=2.0,
            )
        )

        loaded = self.repo.get_turn_retrieval("conv_1:1")
        self.assertEqual(loaded["candidates"][0]["memory_id"], "mem_1")
        self.assertEqual(loaded["candidates"][0]["components"]["trust"], 0.8)
        self.assertIsNone(
            self.repo.get_turn_retrieval("conv_1:1", tenant_id="other")
        )
        self.assertEqual(
            [
                row["turn_id"]
                for row in self.repo.list_turn_retrievals(user_id="u1")
            ],
            ["conv_1:1"],
        )
        self.assertEqual(
            [
                row["turn_id"]
                for row in self.repo.list_turn_retrievals(
                    conversation_id="conv_2"
                )
            ],
            ["conv_2:1"],
        )
        self.assertEqual(
            [
                row["turn_id"]
                for row in self.repo.list_turn_retrievals(since=1.5)
            ],
            ["conv_2:1"],
        )
        self.assertEqual(self.repo.list_turn_retrievals(limit=0), [])

    def test_turn_retrieval_does_not_persist_the_candidate_body(self):
        self.repo.save_turn_retrieval(self._retrieval())
        loaded = self.repo.get_turn_retrieval("conv_1:1")
        candidate = loaded["candidates"][0]
        self.assertNotIn("text", candidate)
        self.assertNotIn("text_truncated", candidate)
        self.assertNotIn("keeper prefers tea", json.dumps(loaded))

    def test_turn_retrieval_save_is_an_upsert(self):
        self.repo.save_turn_retrieval(self._retrieval())
        self.repo.save_turn_retrieval(
            self._retrieval(
                candidate_count=0,
                candidates=[],
                selected_count=0,
            )
        )
        rows = self.repo.list_turn_retrievals()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["candidates"], [])
        self.assertEqual(rows[0]["selected_count"], 0)

    def test_turn_retrieval_prune(self):
        self.repo.save_turn_retrieval(self._retrieval(created_at=1.0))
        self.repo.save_turn_retrieval(
            self._retrieval("conv_1:2", turn=2, created_at=10.0)
        )
        self.assertEqual(self.repo.prune_turn_retrievals(5.0), 1)
        self.assertEqual(
            [
                row["turn_id"]
                for row in self.repo.list_turn_retrievals()
            ],
            ["conv_1:2"],
        )

    def test_turn_retrieval_rejects_malformed_rows(self):
        with self.assertRaises(BadRequest):
            self.repo.save_turn_retrieval(self._retrieval(query_hash=""))
        with self.assertRaises(BadRequest):
            self.repo.save_turn_retrieval(
                self._retrieval(candidates="not-a-list")
            )
        with self.assertRaises(BadRequest):
            self.repo.save_turn_retrieval(
                self._retrieval(candidates=[{"memory_id": "mem_1",
                                              "dropped_reason": "guess"}]))
        with self.assertRaises(BadRequest):
            self.repo.save_turn_retrieval(
                self._retrieval(
                    candidates=[
                        {"memory_id": "mem_" + str(index), "components": {}}
                        for index in range(201)
                    ]
                )
            )



    # Fault-injection hooks: adapters with a real connection override these.
    def faulty_connection(self, real, fail_on):
        return None

    def install_faulty_connection(self, repo, fail_on):
        """Make every connection the repo hands out fail on ``fail_on``.

        Returns a callable that puts the adapter back the way it was. The
        SQLite adapter swaps one attribute; a pooled adapter has to change how
        new connections are made and drop the idle ones, so the decision
        belongs to the adapter and not to this test.
        """

        real = repo._connection
        repo._connection = self.faulty_connection(real, fail_on)

        def restore():
            repo._connection = real

        return restore

    def count_rows(self, table):
        raise NotImplementedError

    def _erase_marker(self, user_id):
        return {"type": "dsar.erased", "payload": {"user_id": user_id},
                "session_id": None, "created_at": 1.0}

    def test_erase_rolls_back_when_blocks_or_sweep_fails(self):
        """A failure at blocks or the cache sweep must undo the whole erase."""

        if self.faulty_connection(None, "x") is None:
            self.skipTest("adapter cannot inject connection failures")
        tables = ("blocks", "idempotency_keys", "conversations", "messages",
                  "memories", "events")
        for user_id in ("u1", "u2"):
            self.repo.add_block(user_id, "enemy-" + user_id)
            self.repo.save_idempotency("k-" + user_id, "POST", "/v1/messages",
                                       200, {"relationship": {"user_id": user_id}})
        before = {table: self.count_rows(table) for table in tables}

        for fail_on in ("DELETE FROM blocks", "DELETE FROM idempotency_keys"):
            restore = self.install_faulty_connection(self.repo, fail_on)
            try:
                with self.assertRaises(RuntimeError):
                    self.repo.hard_delete_user_data(
                        "u2", marker=self._erase_marker("u2"))
            finally:
                restore()
            self.assertEqual({t: self.count_rows(t) for t in tables}, before,
                             "partial erase after " + fail_on)
            self.assertFalse([e for e in self.repo.list_events(limit=100)
                              if e["type"] == "dsar.erased"])
            self.assertTrue(self.repo.is_blocked("u2", "enemy-u2"))
            self.assertIsNotNone(self.repo.get_idempotency("k-u2"))

        erased = self.repo.hard_delete_user_data(
            "u2", marker=self._erase_marker("u2"))
        self.assertGreaterEqual(erased["blocks"], 1)
        self.assertGreaterEqual(erased["idempotency"], 1)
        self.assertFalse(self.repo.is_blocked("u2", "enemy-u2"))
        self.assertTrue(self.repo.is_blocked("u1", "enemy-u1"))
        self.assertIsNone(self.repo.get_idempotency("k-u2"))
        self.assertIsNotNone(self.repo.get_idempotency("k-u1"))


    # ----------------------------------------------------------------- leases
    def test_lease_expires_and_is_taken_over(self):
        """An expired lease is free; a live one is not (#508)."""

        self.assertTrue(self.repo.acquire_lease("tick", "dev-1", 10.0, now=100.0))
        self.assertFalse(self.repo.acquire_lease("tick", "dev-2", 10.0, now=109.0))
        self.assertTrue(self.repo.acquire_lease("tick", "dev-2", 10.0, now=110.0))

    def test_lease_release_clears_the_holder(self):
        """Only the holder releases, and a released name is free at once."""

        self.assertTrue(self.repo.acquire_lease("tick", "dev-1", 30.0, now=100.0))
        self.assertFalse(self.repo.release_lease("tick", "dev-2", now=101.0))
        self.assertTrue(self.repo.release_lease("tick", "dev-1", now=101.0))
        self.assertFalse(self.repo.release_lease("tick", "dev-1", now=101.0))
        self.assertTrue(self.repo.acquire_lease("tick", "dev-2", 30.0, now=102.0))

    def test_lease_reacquire_by_the_same_owner_extends_it(self):
        """A renewal moves the expiry: the owner never waits out its own TTL."""

        self.assertTrue(self.repo.acquire_lease("tick", "dev-1", 10.0, now=100.0))
        self.assertTrue(self.repo.acquire_lease("tick", "dev-1", 10.0, now=105.0))
        # The first window closed at 110; the renewal holds it to 115.
        self.assertFalse(self.repo.acquire_lease("tick", "dev-2", 10.0, now=114.0))
        self.assertTrue(self.repo.acquire_lease("tick", "dev-2", 10.0, now=115.0))

    # ---- #47: the audit ledger, shared by all three adapters
    def _audit(self, tenant="t1", **payload):
        return self.repo.append_audit(
            {
                "tenant_id": tenant,
                "event_type": "auth.failure",
                "actor": "api",
                "payload": payload or {"n": 1},
            }
        )

    def test_audit_chain_is_global_and_tenant_scoped(self):
        self._audit("t1", n=1)
        self._audit("t2", n=2)
        self._audit("t1", n=3)
        rows = self.repo.iter_audit()
        self.assertEqual([row["tenant_id"] for row in rows], ["t1", "t2", "t1"])
        first = rows[0]["seq"]
        self.assertEqual([row["seq"] for row in rows], [first, first + 1, first + 2])
        report = verify_chain(rows)
        self.assertTrue(report["ok"], report)
        # Each tenant starts at GENESIS; t1's second row follows t1's first,
        # even though t2's row sits between them in the global sequence.
        self.assertEqual(rows[1]["prev_hash"], GENESIS)
        self.assertEqual(rows[2]["prev_hash"], rows[0]["hash"])

    def test_audit_range_tenant_and_limit_filters(self):
        for number in range(4):
            self._audit("t1", n=number)
        last = self._audit("t2", n=9)
        first = self.repo.iter_audit()[0]["seq"]
        self.assertEqual(
            [row["seq"] for row in self.repo.iter_audit(first + 1, first + 3)],
            [first + 1, first + 2, first + 3],
        )
        self.assertEqual(
            [row["seq"] for row in self.repo.iter_audit(tenant_id="t2")],
            [last["seq"]],
        )
        self.assertEqual(len(self.repo.iter_audit(limit=2)), 2)

    def test_audit_rejects_an_entry_without_identity_or_object_payload(self):
        for entry in (
            {"tenant_id": "", "event_type": "e", "actor": "a", "payload": {}},
            {"tenant_id": "t", "event_type": "", "actor": "a", "payload": {}},
            {"tenant_id": "t", "event_type": "e", "actor": "", "payload": {}},
            {"tenant_id": "t", "event_type": "e", "actor": "a", "payload": []},
        ):
            with self.assertRaises(BadRequest, msg=repr(entry)):
                self.repo.append_audit(entry)
        self.assertEqual(self.repo.iter_audit(), [])

    def test_audit_rejects_a_payload_json_cannot_carry(self):
        # The row is immutable and exempt from subject erase, so a value that is
        # not an identifier or a hash is refused before it is stored (#47 F3).
        for payload in (
            {"x": float("nan")},
            {"x": float("inf")},
            {"x": object()},
            {"note": "private text " * 40},
        ):
            with self.assertRaises(BadRequest, msg=repr(payload)):
                self.repo.append_audit(
                    {
                        "tenant_id": "t",
                        "event_type": "e",
                        "actor": "a",
                        "payload": payload,
                    }
                )
        self.assertEqual(self.repo.iter_audit(), [])

    def test_audit_rejects_an_oversized_field(self):
        with self.assertRaises(BadRequest):
            self.repo.append_audit(
                {
                    "tenant_id": "t",
                    "event_type": "e",
                    "actor": "a" * 500,
                    "payload": {},
                }
            )
        self.assertEqual(self.repo.iter_audit(), [])

    def test_audit_rejects_a_prose_actor(self):
        with self.assertRaises(BadRequest):
            self.repo.append_audit(
                {
                    "tenant_id": "t",
                    "event_type": "e",
                    "actor": "Alice Smith, alice@example.com",
                    "payload": {},
                }
            )
        self.assertEqual(self.repo.iter_audit(), [])

    def test_audit_joins_an_existing_transaction_and_rolls_back_with_it(self):
        # #47 R3 F3: a moderation write and its ledger row are one transaction,
        # and append_audit must not try to open a nested one.
        with self.assertRaises(RuntimeError):
            with self.repo.transaction():
                self.repo.append_moderation(
                    {
                        "id": "mod_tx_1",
                        "tenant_id": "t1",
                        "content_type": "message",
                        "content_id": "msg_1",
                        "action": "report",
                        "labels": [],
                        "reporter_id": "user_1",
                        "reason": None,
                        "created_at": 1.0,
                    }
                )
                self._audit("t1")
                raise RuntimeError("rollback")
        self.assertEqual(self.repo.list_moderation(tenant_id="t1"), [])
        self.assertEqual(self.repo.iter_audit(), [])

    def test_a_tenant_export_verifies_with_gaps_allowed(self):
        # A tenant-scoped read has holes where other tenants sit; the chain it
        # returns is still intact, which is what an export needs to prove (#47 F2).
        self._audit("t1", n=1)
        self._audit("t2", n=2)
        self._audit("t1", n=3)
        rows = self.repo.iter_audit(tenant_id="t1")
        self.assertFalse(verify_chain(rows)["ok"])
        report = verify_chain(rows, allow_gaps=True)
        self.assertTrue(report["ok"], report)

    def test_prune_events_leaves_the_audit_ledger(self):
        self._audit("t1")
        self.repo.append_event({"type": "x", "payload": {}, "created_at": 1.0})
        self.repo.prune_events(1e12)
        self.assertEqual(len(self.repo.iter_audit()), 1)

    def test_concurrent_audit_appends_do_not_fork(self):
        errors = []

        def worker(index):
            try:
                for number in range(5):
                    self._audit("t1", worker=index, n=number)
            except BaseException as error:  # pragma: no cover - failure path
                errors.append(error)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(errors, [])
        rows = self.repo.iter_audit()
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({row["seq"] for row in rows}), 20)
        self.assertTrue(verify_chain(rows)["ok"], verify_chain(rows))


    # ------------------------------------------------------------------ inbox
    def inbox_row(self, decision_id, **fields):
        row = {
            "decision_id": decision_id,
            "tenant_id": "t1",
            "user_id": "u1",
            "character_id": "c1",
            "created_at": 1000.0,
        }
        row.update(fields)
        return self.repo.save_inbox_item(row)

    def test_inbox_read_is_idempotent_and_dismiss_hides(self):
        first = self.inbox_row("dec_1")
        second = self.inbox_row("dec_2", created_at=1001.0)
        self.assertEqual(first["state"], "unread")
        self.assertTrue(self.repo.mark_inbox_read(first["id"], now=1010.0))
        self.assertFalse(self.repo.mark_inbox_read(first["id"], now=1020.0))
        self.assertEqual(self.repo.get_inbox_item(first["id"])["read_at"], 1010.0)
        with self.assertRaises(ValueError):
            self.repo.snooze_inbox_item(second["id"], until=900.0, now=1030.0)
        self.assertTrue(self.repo.dismiss_inbox_item(second["id"], now=1040.0))
        self.assertFalse(self.repo.dismiss_inbox_item(second["id"], now=1050.0))
        self.assertEqual(
            self.repo.get_inbox_item(second["id"])["dismissed_at"], 1040.0
        )
        visible = self.repo.list_inbox_items(tenant_id="t1", user_id="u1")
        self.assertEqual([item["id"] for item in visible], [first["id"]])
        self.assertEqual(
            len(
                self.repo.list_inbox_items(
                    tenant_id="t1", user_id="u1", state="dismissed"
                )
            ),
            1,
        )

    def test_inbox_is_tenant_and_user_scoped(self):
        item = self.inbox_row("dec_1")
        self.assertEqual(
            self.repo.list_inbox_items(tenant_id="t2", user_id="u1"), []
        )
        self.assertEqual(
            self.repo.list_inbox_items(tenant_id="t1", user_id="u2"), []
        )
        self.assertIsNone(self.repo.get_inbox_item(item["id"], tenant_id="t2"))
        self.assertIsNone(self.repo.get_inbox_item(item["id"], user_id="u2"))
        self.assertIsNotNone(
            self.repo.get_inbox_item(item["id"], tenant_id="t1", user_id="u1")
        )

    def test_inbox_dedupes_a_redelivered_decision(self):
        first = self.inbox_row("dec_1")
        again = self.inbox_row("dec_1", character_id="c2", created_at=2000.0)
        self.assertEqual(again["id"], first["id"])
        self.assertEqual(again["character_id"], "c2")
        self.assertEqual(again["created_at"], 1000.0)
        self.assertEqual(
            len(self.repo.list_inbox_items(tenant_id="t1", user_id="u1")), 1
        )

    def test_inbox_snooze_hides_until_expiry_then_returns(self):
        item = self.inbox_row("dec_1")
        self.assertTrue(
            self.repo.snooze_inbox_item(item["id"], until=1100.0, now=1000.0)
        )
        self.assertEqual(
            self.repo.list_inbox_items(tenant_id="t1", user_id="u1", now=1050.0),
            [],
        )
        later = self.repo.list_inbox_items(
            tenant_id="t1", user_id="u1", now=1101.0
        )
        self.assertEqual([row["id"] for row in later], [item["id"]])
        self.assertEqual(later[0]["state"], "snoozed")

    def test_inbox_snooze_cannot_resurrect_a_dismissed_row(self):
        item = self.inbox_row("dec_1")
        self.assertTrue(self.repo.dismiss_inbox_item(item["id"], now=1010.0))
        self.assertFalse(
            self.repo.snooze_inbox_item(item["id"], until=2000.0, now=1020.0)
        )
        row = self.repo.get_inbox_item(item["id"])
        self.assertEqual(row["state"], "dismissed")
        self.assertIsNone(row["snoozed_until"])
        self.assertEqual(row["dismissed_at"], 1010.0)
        self.assertEqual(
            self.repo.list_inbox_items(tenant_id="t1", user_id="u1", now=2500.0), []
        )

    def test_inbox_snooze_refuses_a_started_row(self):
        item = self.inbox_row("dec_1", state="started")
        self.assertFalse(
            self.repo.snooze_inbox_item(item["id"], until=2000.0, now=1020.0)
        )
        self.assertEqual(self.repo.get_inbox_item(item["id"])["state"], "started")

    def test_inbox_snooze_reads_a_missing_row_before_the_clock(self):
        # A missing id answers ``False``; only a row that could be snoozed
        # raises for a past instant.
        self.assertFalse(
            self.repo.snooze_inbox_item("inb_missing", until=900.0, now=1000.0)
        )
        item = self.inbox_row("dec_1")
        with self.assertRaises(ValueError):
            self.repo.snooze_inbox_item(item["id"], until=900.0, now=1000.0)
        self.assertEqual(self.repo.get_inbox_item(item["id"])["state"], "unread")
        self.assertTrue(
            self.repo.snooze_inbox_item(item["id"], until=2000.0, now=1000.0)
        )
        self.assertEqual(self.repo.get_inbox_item(item["id"])["state"], "snoozed")

    def test_inbox_rejects_an_unknown_state(self):
        with self.assertRaises(ValueError):
            self.inbox_row("dec_bad", state="archived")
        with self.assertRaises(ValueError):
            self.inbox_row("dec_missing", user_id="")
        self.assertEqual(
            self.repo.list_inbox_items(tenant_id="t1", user_id="u1"), []
        )


    # ------------------------------------------------- proactive ledger (#34)
    def test_proactive_ledger_reports_ips_excludes_pending_and_replays_once(self):
        base = dict(tenant_id="t1", user_id="u1", character_id="c1",
                    context_json={"idle_hours": 30}, utility=0.71,
                    model_version="rules-v1", created_at=1000.0)
        d1 = self.repo.log_proactive_decision(dict(base, action="nudge"))
        d2 = self.repo.log_proactive_decision(dict(base, action="wait", utility=0.2))
        d3 = self.repo.log_proactive_decision(dict(base, action="nudge", created_at=1060.0))
        first = self.repo.record_proactive_outcome(d1["id"], outcome="reply", latency=12.5)
        again = self.repo.record_proactive_outcome(d1["id"], outcome="reply", latency=12.5)
        self.assertEqual(first["decision_id"], again["decision_id"])
        with self.assertRaises(BadRequest):
            self.repo.record_proactive_outcome(d1["id"], outcome="mute", latency=12.5)
        self.repo.record_proactive_outcome(d2["id"], outcome="ignore", latency=4.0)
        report = self.repo.proactive_ips_report(since=0.0, tenant_id="t1")
        self.assertEqual((report["decisions"], report["decided"], report["pending"]), (3, 2, 1))
        self.assertEqual(report["outcome_rate"], 0.5)
        self.assertAlmostEqual(report["ips"], 0.5)
        self.assertTrue(report["ips_ci"][0] <= report["ips"] <= report["ips_ci"][1])
        self.assertEqual(self.repo.get_proactive_decision(d3["id"])["propensity"], 1.0)
        self.assertEqual(report["weights_version"], 1)

    def test_append_proactive_logs_a_ledger_row_and_erase_removes_it(self):
        self.repo.save_character({"id": "chr-ledger", "name": "A",
                                  "card": {"name": "A"}, "created_at": 1.0,
                                  "tenant_id": "t1"})
        self.repo.append_proactive({
            "id": "pro-ledger", "character_id": "chr-ledger", "user_id": "u-ledger",
            "kind": "decision", "payload": {"kind": "check_in", "reason_code": "sent"},
            "decision": {"selected": [{"kind": "check_in"}],
                         "utilities": [{"kind": "check_in", "utility": 0.7}]},
            "created_at": 1.0,
        })
        decision = self.repo.get_proactive_decision("pro-ledger")
        self.assertEqual((decision["tenant_id"], decision["utility"]), ("t1", 0.7))
        self.repo.record_proactive_outcome("pro-ledger", outcome="reply", latency=1.0)
        erased = self.repo.hard_delete_user_data("u-ledger")
        self.assertGreater(erased["proactive"], 0)
        self.assertIsNone(self.repo.get_proactive_decision("pro-ledger"))
        self.assertEqual(self.repo.proactive_ips_report(since=0.0, tenant_id="t1")["decisions"], 0)

    # ------------------------------------------------ lexical backend (#882)
    def _lexical_character(self, character_id, tenant_id):
        self.repo.save_character({
            "id": character_id,
            "name": character_id,
            "card": {"name": character_id},
            "created_at": 1.0,
            "tenant_id": tenant_id,
        })

    def test_lexical_search_top10_matches_reference_bm25_on_forty_docs(self):
        self._lexical_character("chr_lex", "acme")
        fillers = ("cedar", "stone", "river", "ember", "willow", "maple")
        documents = {}
        for index in range(40):
            if index < 12:
                terms = ["lantern"] * (index + 1)
                terms += [
                    fillers[(index + offset) % len(fillers)]
                    for offset in range(12 - len(terms))
                ]
            else:
                terms = [
                    fillers[(index + offset) % len(fillers)]
                    for offset in range(12)
                ]
            memory_id = "mem_lex_%02d" % index
            text = " ".join(terms)
            documents[memory_id] = tuple(tokens(text))
            self.repo.save_memory(new_memory(
                "fact", text, id=memory_id,
                meta={"character_id": "chr_lex"},
            ))
        scores = bm25_scores(documents, tokens("lantern"))
        expected = [
            memory_id
            for memory_id, score in sorted(
                scores.items(), key=lambda item: (-item[1], item[0])
            )
            if score > 0.0
        ][:10]
        rows = self.repo.lexical_search("acme", "lantern", limit=10)
        self.assertEqual([row["memory_id"] for row in rows], expected)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(row["score"] > 0.0 for row in rows))
        self.assertEqual(
            [row["score"] for row in rows],
            sorted((row["score"] for row in rows), reverse=True),
        )
        self.assertEqual(
            [
                row["memory_id"]
                for row in self.repo.lexical_search("acme", "lantern", limit=3)
            ],
            expected[:3],
        )

    def test_lexical_search_enforces_tenant_and_tracks_memory_writes(self):
        self._lexical_character("chr_acme", "acme")
        self._lexical_character("chr_bravo", "bravo")
        self.repo.save_memory(new_memory(
            "fact", "the lantern glows in the harbour",
            id="mem_acme_lantern", meta={"character_id": "chr_acme"},
        ))
        self.repo.save_memory(new_memory(
            "fact", "zephyr lantern", id="mem_bravo_lantern",
            meta={"character_id": "chr_bravo"},
        ))
        self.assertEqual(
            [
                row["memory_id"]
                for row in self.repo.lexical_search("acme", "lantern")
            ],
            ["mem_acme_lantern"],
        )
        self.assertEqual(
            [
                row["memory_id"]
                for row in self.repo.lexical_search("bravo", "lantern")
            ],
            ["mem_bravo_lantern"],
        )
        # A term only tenant B's memory carries never returns tenant A rows.
        self.assertEqual(self.repo.lexical_search("acme", "zephyr"), [])
        # Text update: the new term is found and the removed one is gone.
        memory = self.repo.get_memory("mem_acme_lantern", tenant_id="acme")
        memory.text = "fresh cedar marker"
        self.repo.save_memory(memory)
        self.assertEqual(
            [
                row["memory_id"]
                for row in self.repo.lexical_search("acme", "cedar")
            ],
            ["mem_acme_lantern"],
        )
        self.assertEqual(self.repo.lexical_search("acme", "lantern"), [])
        # Tombstone hides it, restore brings it back, delete removes it.
        memory.status = "tombstoned"
        self.repo.save_memory(memory)
        self.assertEqual(self.repo.lexical_search("acme", "cedar"), [])
        memory.status = "active"
        self.repo.save_memory(memory)
        self.assertEqual(
            [
                row["memory_id"]
                for row in self.repo.lexical_search("acme", "cedar")
            ],
            ["mem_acme_lantern"],
        )
        self.repo.delete_memory("mem_acme_lantern")
        self.assertEqual(self.repo.lexical_search("acme", "cedar"), [])
        # Empty, stopword-only and punctuation queries stay empty.
        self.assertEqual(self.repo.lexical_search("acme", ""), [])
        self.assertEqual(self.repo.lexical_search("acme", "the and of"), [])
        self.assertEqual(self.repo.lexical_search("acme", "!!! ... ???"), [])

    def test_lexical_search_follows_a_character_tenant_change(self):
        self._lexical_character("chr_move", "acme")
        self.repo.save_memory(new_memory(
            "fact", "cobalt feather", id="mem_move",
            meta={"character_id": "chr_move"},
        ))
        self.assertEqual(
            [
                row["memory_id"]
                for row in self.repo.lexical_search("acme", "cobalt")
            ],
            ["mem_move"],
        )
        self._lexical_character("chr_move", "bravo")
        self.assertEqual(self.repo.lexical_search("acme", "cobalt"), [])
        self.assertEqual(
            [
                row["memory_id"]
                for row in self.repo.lexical_search("bravo", "cobalt")
            ],
            ["mem_move"],
        )

    def test_lexical_search_matches_a_cjk_bigram_inside_a_sentence(self):
        self._lexical_character("chr_cjk", "acme")
        self.repo.save_memory(new_memory(
            "fact", "我收养了一只名叫味增的猫", id="mem_cjk",
            meta={"character_id": "chr_cjk"},
        ))
        self.repo.save_memory(new_memory(
            "fact", "the lantern glows", id="mem_other",
            meta={"character_id": "chr_cjk"},
        ))
        rows = self.repo.lexical_search("acme", "味增")
        self.assertEqual([row["memory_id"] for row in rows], ["mem_cjk"])
        self.assertGreater(rows[0]["score"], 0.0)

class PersonaVersionContract:
    """#28: immutable versions and canonical reuse across all adapters."""

    def test_persona_version_is_reused_by_canonical_spec_hash(self):
        first = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "dry", "temperature": 0.7})
        again = self.repo.save_persona_version(
            character_id="chr_pv", spec={"temperature": 0.7, "voice": "dry"})
        self.assertEqual((first["id"], first["semver"]), (again["id"], "1.0.0"))
        self.assertEqual(len(self.repo.list_persona_versions("chr_pv")), 1)

    def test_persona_edit_appends_and_leaves_the_old_row_intact(self):
        first = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "dry"})
        second = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "warm"})
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(second["semver"], "1.0.1")
        self.assertEqual(self.repo.get_persona_version(first["id"])["spec"],
                         {"voice": "dry"})
        self.assertEqual(self.repo.get_persona_version(second["id"])["spec"],
                         {"voice": "warm"})

    def test_persona_semver_bump_policy_follows_spec_structure(self):
        base = {"name": "Aurelia", "traits": {"warm": True},
                "canon": ["keeps the ledger"]}
        cases = (
            ("patch", {"name": "Aurelia", "traits": {"warm": False},
                       "canon": ["keeps the ledger"]}, "1.0.1"),
            ("added_key", {**base, "voice": "dry"}, "1.1.0"),
            ("nested_key", {**base, "traits": {"warm": True, "wry": True}},
             "1.1.0"),
            ("added_rule", {**base, "canon": ["keeps the ledger", "no AI"]},
             "1.1.0"),
            ("removed_key", {"name": "Aurelia", "traits": {"warm": True}},
             "2.0.0"),
            ("removed_rule", {**base, "canon": []}, "2.0.0"),
            ("type_change", {**base, "traits": "warm"}, "2.0.0"),
        )
        for character, spec, expected in cases:
            with self.subTest(character=character):
                cid = "chr_bump_" + character
                first = self.repo.save_persona_version(
                    character_id=cid, spec=base)
                second = self.repo.save_persona_version(
                    character_id=cid, spec=spec)
                self.assertEqual((first["semver"], second["semver"]),
                                 ("1.0.0", expected))
        cid = "chr_bump_series"
        self.assertEqual(self.repo.save_persona_version(
            character_id=cid, spec=base)["semver"], "1.0.0")
        self.assertEqual(self.repo.save_persona_version(
            character_id=cid, spec={**base, "voice": "dry"})["semver"], "1.1.0")
        self.assertEqual(self.repo.save_persona_version(
            character_id=cid, spec={**base, "voice": "warm"})["semver"], "1.1.1")

    def test_persona_semver_bump_counts_lists_and_inspects_list_items(self):
        cases = (
            ("duplicate_removed", {"canon": ["r1", "r1"]},
             {"canon": ["r1"]}, "major"),
            ("duplicate_added", {"canon": ["r1"]},
             {"canon": ["r1", "r1"]}, "minor"),
            ("reordered", {"canon": ["r1", "r2"]},
             {"canon": ["r2", "r1"]}, "patch"),
            ("list_dict_key_added",
             {"rules": [{"id": "r1", "text": "x"}]},
             {"rules": [{"id": "r1", "text": "x", "severity": "soft"}]},
             "minor"),
            ("list_dict_scalar_edit",
             {"rules": [{"id": "r1", "text": "x"}]},
             {"rules": [{"id": "r1", "text": "y"}]}, "patch"),
            ("list_dict_key_removed",
             {"rules": [{"id": "r1", "text": "x"}]},
             {"rules": [{"id": "r1"}]}, "major"),
            ("list_dict_replaced_id",
             {"rules": [{"id": "r2", "text": "y"}]},
             {"rules": [{"id": "r3", "text": "z"}]}, "major"),
            ("list_dict_replaced_id_two_entries",
             {"rules": [{"id": "r1", "text": "x"},
                        {"id": "r2", "text": "y"}]},
             {"rules": [{"id": "r1", "text": "x"},
                        {"id": "r3", "text": "z"}]}, "major"),
            ("list_dict_missing_id_replaced",
             {"rules": [{"text": "y"}]},
             {"rules": [{"text": "z"}]}, "major"),
            ("top_level_container_type_change",
             {"rules": []}, ["rules"], "major"),
            ("top_level_list_added_entry", ["a"], ["a", "b"], "minor"),
            ("top_level_scalar_edit", "x", "y", "patch"),
        )
        for name, old, new, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(
                    migrations.persona_semver_bump(old, new), expected)

    def test_persona_semver_progression_handles_duplicates_and_list_dicts(self):
        duplicate = "chr_semver_duplicate"
        self.assertEqual(self.repo.save_persona_version(
            character_id=duplicate, spec={"canon": ["r1", "r1"]})["semver"],
            "1.0.0")
        self.assertEqual(self.repo.save_persona_version(
            character_id=duplicate, spec={"canon": ["r1"]})["semver"],
            "2.0.0")
        rules = "chr_semver_list_rules"
        self.assertEqual(self.repo.save_persona_version(
            character_id=rules,
            spec={"rules": [{"id": "r1", "text": "x"}]})["semver"],
            "1.0.0")
        self.assertEqual(self.repo.save_persona_version(
            character_id=rules,
            spec={"rules": [{"id": "r1", "text": "x",
                              "severity": "soft"}]})["semver"],
            "1.1.0")
        self.assertEqual(self.repo.save_persona_version(
            character_id=rules,
            spec={"rules": [{"id": "r1", "text": "y",
                              "severity": "soft"}]})["semver"],
            "1.1.1")
        self.assertEqual(self.repo.save_persona_version(
            character_id=rules,
            spec={"rules": [{"id": "r1", "text": "y"}]})["semver"],
            "2.0.0")

    def test_persona_semver_progression_replacement_bumps_major(self):
        replaced = "chr_semver_replaced_rule"
        self.assertEqual(self.repo.save_persona_version(
            character_id=replaced,
            spec={"rules": [{"id": "r2", "text": "y"}]})["semver"], "1.0.0")
        self.assertEqual(self.repo.save_persona_version(
            character_id=replaced,
            spec={"rules": [{"id": "r3", "text": "z"}]})["semver"], "2.0.0")

    def test_persona_semver_bump_pairs_large_mapping_list_by_id(self):
        old = {"rules": [{"id": "r%d" % i, "text": "x"} for i in range(600)]}
        new = {"rules": [{"id": "r%d" % i, "text": "y"} for i in range(600)]}
        self.assertEqual(migrations.persona_semver_bump(old, new), "patch")

    def test_persona_minor_and_major_rollback_versions_keep_history(self):
        first = self.repo.save_persona_version(
            character_id="chr_bump_rb", spec={"voice": "dry"})
        second = self.repo.save_persona_version(
            character_id="chr_bump_rb", spec={"voice": "dry", "mood": "calm"})
        rolled = self.repo.rollback_persona_version("chr_bump_rb", first["id"])
        self.assertEqual((first["semver"], second["semver"], rolled["semver"]),
                         ("1.0.0", "1.1.0", "2.0.0"))
        self.assertEqual(rolled["spec"], first["spec"])
        self.assertEqual(self.repo.diff_persona_versions(first["id"], rolled["id"]), [])

    def test_persona_diff_reports_changed_fields_and_equal_versions(self):
        first = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "dry", "tone": "calm"})
        second = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "warm", "tone": "calm"})
        self.assertEqual(self.repo.diff_persona_versions(first["id"], second["id"]),
                         [("voice", "dry", "warm")])
        self.assertEqual(self.repo.diff_persona_versions(first["id"], first["id"]), [])

    def test_conversation_keeps_its_pin_and_a_new_one_takes_the_current_version(self):
        first = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "dry"})
        conversation = self.repo.create_conversation({
            "tenant_id": "t-pv", "character_id": "chr_pv",
            "persona_version_id": first["id"]})
        second = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "warm"})
        self.assertEqual(
            self.repo.get_conversation(conversation["id"], tenant_id="t-pv")
            ["persona_version_id"], first["id"])
        newer = self.repo.create_conversation(
            {"tenant_id": "t-pv", "character_id": "chr_pv"})
        self.assertEqual(newer["persona_version_id"], second["id"])

    def test_conditional_pin_switch_is_tenant_scoped_and_checks_expected(self):
        one, two = [self.repo.save_persona_version(character_id="chr_cas", spec={"voice": v}) for v in ("dry", "warm")]
        cid = self.repo.create_conversation({"tenant_id": "t", "character_id": "chr_cas", "persona_version_id": one["id"]})["id"]
        cas = self.repo.compare_and_set_conversation_persona
        self.assertEqual((cas(cid, tenant_id="other", expected=one["id"], target=two["id"]), cas(cid, tenant_id="t", expected=None, target=two["id"]), cas(cid, tenant_id="t", expected=one["id"], target=two["id"]), self.repo.get_conversation(cid, tenant_id="t")["persona_version_id"]), (False, False, True, two["id"]))
        self.assertFalse(cas(cid, tenant_id="t", expected=one["id"], target=one["id"]))

    def test_turn_save_preserves_a_concurrent_pin_and_pins_legacy_rows(self):
        legacy = self.repo.create_conversation({
            "id": "conv_turn_legacy", "tenant_id": "t-turn",
            "character_id": "chr_turn_legacy"})
        self.assertIsNone(legacy["persona_version_id"])
        first = self.repo.save_persona_version(
            character_id="chr_turn_legacy", spec={"voice": "dry"})
        second = self.repo.save_persona_version(
            character_id="chr_turn_legacy", spec={"voice": "warm"})
        cid = legacy["id"]
        self.assertFalse(self.repo.save_conversation_turn(
            cid, tenant_id="other", turn=2))
        self.assertTrue(self.repo.save_conversation_turn(
            cid, tenant_id="t-turn", turn=2))
        row = self.repo.get_conversation(cid, tenant_id="t-turn")
        self.assertEqual((row["turn"], row["persona_version_id"]),
                         (2, second["id"]))
        self.assertTrue(self.repo.compare_and_set_conversation_persona(
            cid, tenant_id="t-turn", expected=second["id"],
            target=first["id"]))
        self.assertTrue(self.repo.save_conversation_turn(
            cid, tenant_id="t-turn", turn=3))
        row = self.repo.get_conversation(cid, tenant_id="t-turn")
        self.assertEqual((row["turn"], row["persona_version_id"]),
                         (3, first["id"]))

    def test_a_pin_must_name_a_version_of_this_very_character(self):
        mine = self.repo.save_persona_version(
            character_id="chr_pin", spec={"voice": "dry"})
        foreign = self.repo.save_persona_version(
            character_id="chr_other", spec={"voice": "warm"})
        with self.assertRaises(PersonaVersionNotFound):
            self.repo.create_conversation({
                "id": "conv_foreign", "character_id": "chr_pin",
                "persona_version_id": foreign["id"]})
        with self.assertRaises(PersonaVersionNotFound):
            self.repo.create_conversation({
                "id": "conv_dangling", "character_id": "chr_pin",
                "persona_version_id": "pv_nope"})
        stored = self.repo.create_conversation({
            "id": "conv_ok", "character_id": "chr_pin",
            "persona_version_id": mine["id"]})
        self.assertEqual(stored["persona_version_id"], mine["id"])

    def test_saving_a_conversation_without_a_character_is_a_value_error(self):
        with self.assertRaises(ValueError):
            self.repo.save_conversation({"id": "conv_x", "turn": 1})

    def test_rollback_copies_the_spec_into_a_new_row_and_keeps_history(self):
        first = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "dry"})
        second = self.repo.save_persona_version(
            character_id="chr_pv", spec={"voice": "warm"})
        rolled = self.repo.rollback_persona_version("chr_pv", first["id"])
        self.assertNotEqual(rolled["id"], first["id"])
        self.assertEqual(rolled["spec"], first["spec"])
        self.assertEqual(self.repo.get_persona_version(first["id"])["spec"],
                         {"voice": "dry"})
        self.assertEqual(self.repo.get_persona_version(second["id"])["spec"],
                         {"voice": "warm"})
        self.assertEqual(self.repo.diff_persona_versions(first["id"], rolled["id"]), [])

    def test_a_character_save_versions_the_card(self):
        character = {"id": "chr_pv_card", "name": "Aurelia",
                     "card": {"name": "Aurelia", "description": "dry"},
                     "created_at": 1.0, "tenant_id": "t-pv"}
        self.repo.save_character(character)
        character["card"] = {"name": "Aurelia", "description": "warm"}
        self.repo.save_character(character)
        rows = self.repo.list_persona_versions("chr_pv_card")
        self.assertEqual([row["semver"] for row in rows], ["1.0.0", "1.0.1"])
        self.assertEqual([row["spec"]["description"] for row in rows],
                         ["dry", "warm"])

    def test_bulk_pin_upgrade_is_all_or_nothing(self):
        first = self.repo.save_persona_version(character_id="chr_bulk", spec={"voice": "dry"})
        target = self.repo.save_persona_version(character_id="chr_bulk", spec={"voice": "warm"})
        for cid, pin in (("conv_bulk_a", first["id"]), ("conv_bulk_b", first["id"]), ("conv_bulk_c", first["id"]), ("conv_bulk_z", target["id"])):
            self.repo.create_conversation({"id": cid, "tenant_id": "t-bulk", "character_id": "chr_bulk", "persona_version_id": pin})
        self.assertTrue(self.repo.bulk_upgrade_conversation_persona("chr_bulk", tenant_id="t-bulk", expected={"conv_bulk_a": first["id"], "conv_bulk_b": first["id"]}, target=target["id"]))
        self.assertEqual((self.repo.get_conversation("conv_bulk_a")["persona_version_id"], self.repo.get_conversation("conv_bulk_b")["persona_version_id"]), (target["id"], target["id"]))
        self.assertFalse(self.repo.bulk_upgrade_conversation_persona("chr_bulk", tenant_id="t-bulk", expected={"conv_bulk_c": first["id"], "conv_bulk_z": first["id"]}, target=target["id"]))
        self.assertEqual((self.repo.get_conversation("conv_bulk_c")["persona_version_id"], self.repo.get_conversation("conv_bulk_z")["persona_version_id"]), (first["id"], target["id"]))
        self.assertFalse(self.repo.bulk_upgrade_conversation_persona("chr_bulk", tenant_id="other", expected={"conv_bulk_c": first["id"]}, target=target["id"]))
        self.assertEqual(self.repo.get_conversation("conv_bulk_c")["persona_version_id"], first["id"])

    def test_missing_persona_version_raises_the_typed_error(self):
        with self.assertRaises(PersonaVersionNotFound):
            self.repo.get_persona_version("pv_missing")
        with self.assertRaises(PersonaVersionNotFound):
            self.repo.rollback_persona_version("chr_pv", "pv_missing")

    def test_persona_experiment_store_is_immutable_across_adapters(self):
        control = self.repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "dry"})
        treatment = self.repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "warm"})
        payload = {"name": "onboarding", "arms": [
            {"name": "treatment", "persona_version_id": treatment["id"],
             "weight": 2},
            {"name": "control", "persona_version_id": control["id"]}]}
        first = self.repo.save_persona_experiment(
            character_id="chr_exp", payload=payload)
        again = self.repo.save_persona_experiment(
            character_id="chr_exp",
            payload={**payload, "arms": list(reversed(payload["arms"]))})
        self.assertEqual((first["id"], first["definition_hash"]),
                         (again["id"], again["definition_hash"]))
        self.assertEqual(
            [a["name"] for a in first["definition"]["arms"]],
            ["control", "treatment"])
        self.assertEqual(self.repo.get_persona_experiment(
            "chr_exp", "onboarding")["id"], first["id"])
        self.assertEqual(self.repo.list_persona_experiments("chr_exp"),
                         [first])
        foreign = self.repo.save_persona_version(
            character_id="chr_foreign", spec={"voice": "cold"})
        with self.assertRaises(PersonaExperimentConflict):
            self.repo.save_persona_experiment(
                character_id="chr_exp", payload={**payload, "salt": "v2"})
        with self.assertRaises(PersonaExperimentNotFound):
            self.repo.get_persona_experiment("chr_exp", "missing")
        with self.assertRaises(PersonaVersionNotFound):
            self.repo.save_persona_experiment(
                character_id="chr_exp", payload={
                    "name": "foreign", "arms": [
                        {"name": "a", "persona_version_id": control["id"]},
                        {"name": "b", "persona_version_id": foreign["id"]}]})
        for character_id, bad in (
            ("chr_exp", {**payload, "arms": payload["arms"][:1]}),
            ("", payload),
        ):
            with self.assertRaises(ValueError):
                self.repo.save_persona_experiment(
                    character_id=character_id, payload=bad)
        self.assertEqual(
            [r["name"] for r in self.repo.list_persona_experiments("chr_exp")],
            ["onboarding"])

    def test_persona_patch_preview_apply_is_review_bound_and_idempotent(self):
        base = self.repo.save_persona_version(
            character_id="chr_patch",
            spec={"name": "Aurelia", "traits": {"warm": True},
                  "canon": ["must_mention: Aurelia"]})
        patch = {"traits": {"wry": True}, "voice": "dry",
                 "canon": ["must_mention: Aurelia"]}
        preview = self.repo.preview_persona_patch("chr_patch", base["id"], patch)
        self.assertEqual(
            [row["field"] for row in preview["changes"]],
            ["traits", "voice"])
        self.assertEqual(preview["semver"], "1.1.0")
        self.assertIsNone(preview["existing_version_id"])
        self.assertEqual(len(preview["reviewed_hash"]), 64)
        self.assertEqual(
            len(self.repo.list_persona_versions("chr_patch")), 1)
        self.assertEqual(self.repo.get_persona_version(base["id"])["spec"],
                         base["spec"])
        with self.assertRaises(PersonaPatchConflict):
            self.repo.apply_persona_patch(
                "chr_patch", base["id"], patch, reviewed_hash="0" * 64)
        self.assertEqual(
            len(self.repo.list_persona_versions("chr_patch")), 1)
        applied = self.repo.apply_persona_patch(
            "chr_patch", base["id"], patch,
            reviewed_hash=preview["reviewed_hash"],
            created_by="ops", notes="reviewed change")
        self.assertNotEqual(applied["id"], base["id"])
        self.assertEqual(applied["semver"], "1.1.0")
        self.assertEqual((applied["created_by"], applied["notes"]),
                         ("ops", "reviewed change"))
        self.assertEqual(applied["spec"]["traits"], {"warm": True, "wry": True})
        self.assertEqual(applied["spec"]["voice"], "dry")
        with self.assertRaises(PersonaPatchConflict):
            self.repo.apply_persona_patch(
                "chr_patch", base["id"], patch,
                reviewed_hash=preview["reviewed_hash"])
        revert = {"traits": {"wry": None}, "voice": None,
                  "canon": ["must_mention: Aurelia"]}
        back = self.repo.preview_persona_patch("chr_patch", applied["id"], revert)
        self.assertEqual(back["existing_version_id"], base["id"])
        self.assertEqual(back["semver"], "1.0.0")
        self.assertEqual(
            self.repo.apply_persona_patch(
                "chr_patch", applied["id"], revert,
                reviewed_hash=back["reviewed_hash"])["id"],
            base["id"])
        self.assertEqual(
            len(self.repo.list_persona_versions("chr_patch")), 2)

    def test_persona_patch_rejects_bad_input_and_canon_conflicts(self):
        base = self.repo.save_persona_version(
            character_id="chr_patch_bad",
            spec={"name": "Aurelia", "canon": ["must_mention: Aurelia"]})
        foreign = self.repo.save_persona_version(
            character_id="chr_patch_other", spec={"name": "Other"})
        with self.assertRaises(PersonaVersionNotFound):
            self.repo.preview_persona_patch("chr_patch_bad", "pv_missing", {})
        with self.assertRaises(PersonaVersionNotFound):
            self.repo.preview_persona_patch(
                "chr_patch_bad", foreign["id"], {"name": "Other"})
        with self.assertRaises(PersonaPatchConflict):
            self.repo.apply_persona_patch(
                "chr_patch_bad", base["id"], {"name": "Changed"},
                reviewed_hash="")
        for bad in ([], {}, {"name": "Aurelia"},
                    {"x": float("nan")}, {"x": {1: "a"}},
                    {"canon": ["must_mention: Aurelia",
                               "must_not_contain: Aurelia"]}):
            with self.subTest(patch=bad):
                with self.assertRaises(PersonaPatchError):
                    self.repo.preview_persona_patch(
                        "chr_patch_bad", base["id"], bad)

    def test_persona_patch_preview_is_json_type_and_presence_aware(self):
        typed = self.repo.save_persona_version(
            character_id="chr_patch_types", spec={"temperature": 1})
        preview = self.repo.preview_persona_patch(
            "chr_patch_types", typed["id"], {"temperature": True})
        self.assertIs(preview["spec"]["temperature"], True)
        self.assertEqual([row["field"] for row in preview["changes"]],
                         ["temperature"])
        self.assertEqual(type(preview["changes"][0]["before"]), int)
        self.assertIs(preview["changes"][0]["after"], True)

        explicit_null = self.repo.save_persona_version(
            character_id="chr_patch_null",
            spec={"voice": None, "name": "Aurelia"})
        removed = self.repo.preview_persona_patch(
            "chr_patch_null", explicit_null["id"], {"voice": None})
        self.assertEqual([row["field"] for row in removed["changes"]],
                         ["voice"])
        self.assertEqual(removed["spec"], {"name": "Aurelia"})

    def test_rollback_notes_are_reserved_for_internal_writes(self):
        with self.assertRaises(ValueError):
            self.repo.save_persona_version(
                character_id="chr_pv_reserved", spec={"voice": "dry"},
                notes="rollback:manual")
        self.assertEqual(self.repo.list_persona_versions("chr_pv_reserved"), [])

        base = self.repo.save_persona_version(
            character_id="chr_pv_reserved_apply", spec={"voice": "dry"})
        preview = self.repo.preview_persona_patch(
            "chr_pv_reserved_apply", base["id"], {"voice": "warm"})
        with self.assertRaises(ValueError):
            self.repo.apply_persona_patch(
                "chr_pv_reserved_apply", base["id"], {"voice": "warm"},
                reviewed_hash=preview["reviewed_hash"], notes="rollback:manual")
        self.assertEqual(
            [row["id"] for row in
             self.repo.list_persona_versions("chr_pv_reserved_apply")],
            [base["id"]])

    def test_persona_exposure_is_deterministic_idempotent_and_scoped(self):
        control = self.repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "dry"})
        treatment = self.repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "warm"})
        experiment = self.repo.save_persona_experiment(
            character_id="chr_exp", payload={
                "name": "onboarding", "arms": [
                    {"name": "treatment",
                     "persona_version_id": treatment["id"]},
                    {"name": "control",
                     "persona_version_id": control["id"]}]})
        conversation = self.repo.create_conversation({
            "tenant_id": "t1", "character_id": "chr_exp", "user_id": "u1"})
        kwargs = dict(character_id="chr_exp", name="onboarding",
                      conversation_id=conversation["id"], tenant_id="t1")
        exposure = self.repo.record_persona_exposure(**kwargs)
        chosen = assign_arm(parse_experiment(experiment["definition"]),
                            conversation["id"])
        self.assertEqual(
            (exposure["algorithm"], exposure["experiment_hash"],
             exposure["arm"], exposure["persona_version_id"]),
            ("sha256-weighted-v1", experiment["definition_hash"],
             chosen.name, chosen.persona_version_id))
        self.assertEqual(self.repo.record_persona_exposure(**kwargs), exposure)
        self.assertEqual(self.repo.get_persona_exposure(
            experiment["id"], conversation["id"]), exposure)
        self.assertEqual(
            self.repo.list_persona_exposures(experiment["id"]), [exposure])
        self.assertIsNone(self.repo.get_persona_exposure(
            experiment["id"], "conv_missing"))
        with self.assertRaises(BadRequest):
            self.repo.record_persona_exposure(**{**kwargs, "tenant_id": "t2"})
        other = self.repo.create_conversation({
            "tenant_id": "t1", "character_id": "chr_other", "user_id": "u1"})
        with self.assertRaises(BadRequest):
            self.repo.record_persona_exposure(
                **{**kwargs, "conversation_id": other["id"]})
        with self.assertRaises(PersonaExperimentNotFound):
            self.repo.record_persona_exposure(
                **{**kwargs, "name": "missing"})
        self.repo.hard_delete_user_data("u1")
        self.assertIsNone(self.repo.get_persona_exposure(
            experiment["id"], conversation["id"]))
        self.assertEqual(self.repo.list_persona_exposures(experiment["id"]), [])
        self.assertEqual(self.repo.list_persona_experiments("chr_exp"), [experiment])


    # --------------------------------------------------------- voice exemplars
    def voice_row(self, exemplar_id, text, tags=("market",), created_at=1.0,
                  consent=True, style=None):
        return self.repo.save_exemplar({
            "id": exemplar_id, "character_id": "lar_voice",
            "scene_tags": list(tags), "text": text, "source": "approved",
            "consent": consent,
            "style_json": compute_style_vector(text) if style is None else style,
            "created_at": created_at,
        })

    def test_exemplar_roundtrip_upserts_and_refuses_consent(self):
        self.voice_row("ex_round", "Keep your voice down.")
        self.assertEqual(self.repo.get_exemplar("ex_round")["scene_tags"],
                         ["market"])
        self.voice_row("ex_round", "Speak lower.", tags=("gate",), created_at=2.0)
        self.assertEqual(len(self.repo.list_exemplars("lar_voice")), 1)
        self.assertEqual(self.repo.get_exemplar("ex_round")["text"], "Speak lower.")
        self.assertIsNone(self.repo.get_exemplar("ex_missing"))
        self.assertEqual(self.repo.list_exemplars("lar_other"), [])
        with self.assertRaises(ValueError):
            self.voice_row("ex_bad", "x", consent="yes")

    def test_unconsented_is_never_selectable_and_budget_stops(self):
        self.voice_row("ex_no", "No consent here.", consent=False)
        self.assertEqual(self.repo.select_exemplars("lar_voice", "market"), [])
        self.assertEqual(self.repo.list_exemplars("lar_voice"), [])
        self.assertEqual(len(self.repo.list_exemplars(
            "lar_voice", include_unconsented=True)), 1)
        self.voice_row("ex_yes", "Keep your voice down.", created_at=2.0)
        picks = self.repo.select_exemplars("lar_voice", "market", 2, 4)
        self.assertEqual([pick["id"] for pick in picks], ["ex_yes"])
        self.assertTrue(picks[0]["reason"])
        self.assertEqual(picks[0]["tokens"], 4)
        self.assertEqual(
            self.repo.select_exemplars("lar_voice", "market", 2, 3), [])

    def test_a_non_binary_consent_is_refused_not_coerced(self):
        # #27 review: ``bool(7)`` is a "yes" nobody gave, and this is the one
        # field in the slice that must be exact.
        for bad in (7, 2, -1, 1.0, "1", None, [1]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.voice_row("ex_coerced", "Keep your voice down.", consent=bad)
        self.assertEqual(self.repo.list_exemplars("lar_voice"), [])
        self.assertIsNone(self.repo.get_exemplar("ex_coerced"))
        # The documented values still work and still read back as booleans.
        for good, visible in ((True, 1), (1, 1), (False, 0), (0, 0)):
            self.voice_row("ex_ok", "Keep your voice down.", consent=good)
            self.assertEqual(
                len(self.repo.list_exemplars(
                    "lar_voice", include_unconsented=True)), 1)
            self.assertEqual(len(self.repo.list_exemplars("lar_voice")), visible)

    def test_an_over_budget_row_is_skipped_not_a_stop(self):
        # #27 review: a 61-token row ranked first used to end the walk, so the
        # cheap row behind it was never considered.
        self.voice_row("ex_big", " ".join(["word"] * 61), ["market"], 3.0)
        self.voice_row("ex_small", "A gate sample.", ["gate"], 1.0)
        picks = self.repo.select_exemplars("lar_voice", "market", 2, 10)
        self.assertEqual([p["id"] for p in picks], ["ex_small"])

    def test_scene_match_outranks_style(self):
        self.voice_row("ex_match", "On scene.", ["market"], 1.0,
                       style=dict(_VOICE_BASE_STYLE, lexical_diversity=1.0))
        self.voice_row("ex_off", "Off scene.", ["gate"], 2.0,
                       style=dict(_VOICE_BASE_STYLE, lexical_diversity=0.0))
        self.assertEqual(
            [p["id"] for p in self.repo.select_exemplars(
                "lar_voice", "market", 1, 64)],
            ["ex_match"])

    def test_style_ranks_and_each_tag_is_spent_once(self):
        def styled(value):
            return dict(_VOICE_BASE_STYLE, lexical_diversity=value)

        self.voice_row("ex_far", "Far from bank voice.", ["market"], 4.0,
                       style=styled(1.0))
        self.voice_row("ex_near", "Close to bank voice.", ["market"], 3.0,
                       style=styled(0.5))
        self.voice_row("ex_gate", "A gate sample.", ["gate"], 2.0,
                       style=styled(1.0))
        self.voice_row("ex_road", "A road sample.", ["road"], 1.0,
                       style=styled(0.0))
        picks = self.repo.select_exemplars("lar_voice", "market", 4, 64)
        self.assertEqual([p["id"] for p in picks],
                         ["ex_near", "ex_gate", "ex_road"])
        values = [p["style_similarity"] for p in picks]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertTrue(all(p["reason"] for p in picks))

    def test_scene_similarity_ranks_a_scene_no_tag_names(self):
        # Same style on both rows, so without an embedder only recency decides
        # and the unrelated tag wins; "night market" is closer to "market".
        style = dict(_VOICE_BASE_STYLE)
        self.voice_row("ex_night", "A night market sample.", ["night market"],
                       1.0, style=style)
        self.voice_row("ex_gate", "A gate sample.", ["gate"], 2.0, style=style)
        plain = self.repo.select_exemplars("lar_voice", "market", 2, 64)
        self.assertEqual([p["id"] for p in plain], ["ex_gate", "ex_night"])
        self.assertEqual([p["scene_similarity"] for p in plain], [0.0, 0.0])
        self.assertNotIn("scene similarity", plain[0]["reason"])
        picks = self.repo.select_exemplars(
            "lar_voice", "market", 2, 64, embedder=DeterministicEmbedder())
        self.assertEqual([p["id"] for p in picks], ["ex_night", "ex_gate"])
        self.assertGreater(picks[0]["scene_similarity"], 0.0)
        self.assertEqual(picks[1]["scene_similarity"], 0.0)
        self.assertIn("scene similarity", picks[0]["reason"])

    def test_an_exact_scene_tag_still_outranks_scene_similarity(self):
        self.voice_row("ex_exact", "On scene.", ["market"], 1.0)
        self.voice_row("ex_close", "A night market sample.", ["night market"], 2.0)
        picks = self.repo.select_exemplars(
            "lar_voice", "market", 2, 64, embedder=DeterministicEmbedder())
        self.assertEqual([p["id"] for p in picks], ["ex_exact", "ex_close"])

    def test_the_scene_and_every_tag_go_out_in_one_batched_call(self):
        self.voice_row("ex_night", "A night market sample.", ["night market"])
        self.voice_row("ex_gate", "A gate sample.", ["gate"])
        self.voice_row("ex_gate2", "Another gate sample.", ["gate"])

        class Recorder:
            name = "recorder"

            def __init__(self):
                self.calls = []

            def embed(self, texts):
                self.calls.append(list(texts))
                return DeterministicEmbedder().embed(texts)

        recorder = Recorder()
        self.repo.select_exemplars(
            "lar_voice", "market", 3, 64, embedder=recorder)
        self.assertEqual(recorder.calls, [["market", "gate", "night market"]])

    def test_a_provider_answering_the_wrong_shape_is_refused(self):
        self.voice_row("ex_one", "Keep your voice down.")

        class Broken:
            name = "broken"

            def embed(self, texts):
                return [[0.0, 1.0]]

        with self.assertRaises(ValueError):
            self.repo.select_exemplars(
                "lar_voice", "market", 2, 64, embedder=Broken())

    def test_correctly_sized_but_malformed_vectors_are_refused(self):
        self.voice_row("ex_one", "Keep your voice down.", ["market", "gate"])

        class Fixed:
            name = "fixed"

            def __init__(self, vectors):
                self.vectors = vectors

            def embed(self, texts):
                if len(texts) != len(self.vectors):
                    raise AssertionError("unexpected batch size")
                return self.vectors

        cases = {
            "empty": [[], [], []],
            "one_empty": [[0.0, 1.0], [], [0.0, 1.0]],
            "mixed_dimensions": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0, 0.0]],
            "nan": [[0.0, 1.0], [float("nan"), 0.0], [0.0, 1.0]],
            "infinity": [[0.0, 1.0], [float("inf"), 0.0], [0.0, 1.0]],
            "non_numeric": [[0.0, 1.0], ["0.5", 0.0], [0.0, 1.0]],
            "boolean": [[0.0, 1.0], [True, 0.0], [0.0, 1.0]],
            "string_vector": [[0.0, 1.0], "10", [0.0, 1.0]],
            "not_a_sequence": [[0.0, 1.0], 7, [0.0, 1.0]],
        }
        for name, vectors in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                self.repo.select_exemplars(
                    "lar_voice", "market", 2, 64, embedder=Fixed(vectors))


class ShareContract:
    """The share API, asserted for every adapter that claims to store it.

    A share is a permission, not a copy: the relic keeps its own scope and
    owner, and this row only says who else may read it. That is why revocation
    is asserted to hide the grant rather than to touch anything the grantee
    could otherwise see.
    """

    def share_tenant(self) -> str:
        # Derived from the test id so an adapter that is not reset between
        # tests still starts from a tenant no other test has written.
        return "t_" + self.id().rsplit(".", 1)[-1]

    def seed_relic(self, tenant: str, memory_id: str, user_id: str = "u1") -> str:
        """A relic in ``tenant``: a grant must name something that exists."""

        character_id = "lar_" + memory_id
        self.repo.save_character(
            {
                "id": character_id,
                "name": "Share Keeper",
                "card": {"name": "Share Keeper"},
                "created_at": 1.0,
                "tenant_id": tenant,
            }
        )
        self.repo.save_memory(
            new_memory(
                "fact",
                "a relic that may be granted",
                id=memory_id,
                created_at=1.0,
                meta={"character_id": character_id, "user_id": user_id},
            )
        )
        return character_id

    def test_a_grant_refuses_a_relic_its_tenant_cannot_resolve(self):
        # #477 security block, defect 2: a grant is a permission over a relic
        # that exists in the caller's tenant. Without this check a typo mints a
        # permission for a relic that was never written.
        tenant = self.share_tenant()
        fields = dict(
            tenant_id=tenant,
            memory_id="mem_absent",
            grantee_kind="character",
            grantee_id="c2",
            granted_by="u1",
            now=10.0,
        )
        with self.assertRaises(KeyError):
            self.repo.grant_share(**fields)
        self.assertEqual(self.repo.list_shares(tenant_id=tenant), [])

        # A relic that exists in another tenant is just as unresolvable here.
        self.seed_relic(tenant + "_other", "mem_elsewhere")
        fields["memory_id"] = "mem_elsewhere"
        with self.assertRaises(KeyError):
            self.repo.grant_share(**fields)
        self.assertEqual(self.repo.list_shares(tenant_id=tenant), [])
        self.assertEqual(self.repo.list_shares(tenant_id=tenant + "_other"), [])

    def test_a_grant_never_moves_between_tenants(self):
        # #477 security block, defect 1: the unique key is (relic, grantee), so
        # a second tenant's grant used to rewrite ``tenant_id`` and take the row
        # over. The tenant is part of a grant's identity: the write is refused
        # and the owning tenant's row keeps its writer and its timestamp.
        owner = self.share_tenant()
        other = owner + "_other"
        self.seed_relic(owner, "mem_owned")
        self.repo.grant_share(
            tenant_id=owner,
            memory_id="mem_owned",
            grantee_kind="character",
            grantee_id="c2",
            granted_by="u1",
            now=1.0,
        )
        with self.assertRaises(KeyError):
            self.repo.grant_share(
                tenant_id=other,
                memory_id="mem_owned",
                grantee_kind="character",
                grantee_id="c2",
                granted_by="u2",
                now=2.0,
            )
        owned = self.repo.list_shares(tenant_id=owner)
        self.assertEqual(len(owned), 1)
        self.assertEqual(owned[0]["tenant_id"], owner)
        self.assertEqual(owned[0]["granted_by"], "u1")
        self.assertEqual(owned[0]["granted_at"], 1.0)
        self.assertEqual(self.repo.list_shares(tenant_id=other), [])

    def test_deleting_a_relic_deletes_its_grants(self):
        # #477 security block, defect 3: ``delete_memory`` is the relic's hard
        # erase, and a permission over a relic that no longer exists must not
        # outlive it — not even in the ``include_revoked`` audit view.
        tenant = self.share_tenant()
        self.seed_relic(tenant, "mem_doomed")
        self.seed_relic(tenant, "mem_bystander")
        for memory_id in ("mem_doomed", "mem_bystander"):
            self.repo.grant_share(
                tenant_id=tenant,
                memory_id=memory_id,
                grantee_kind="character",
                grantee_id="c2",
                granted_by="u1",
                now=1.0,
            )
        self.assertTrue(self.repo.delete_memory("mem_doomed"))
        self.assertEqual(
            self.repo.list_shares(
                tenant_id=tenant, memory_id="mem_doomed", include_revoked=True
            ),
            [],
        )
        self.assertEqual(
            len(self.repo.list_shares(tenant_id=tenant, memory_id="mem_bystander")),
            1,
        )
        with self.assertRaises(KeyError):
            self.repo.grant_share(
                tenant_id=tenant,
                memory_id="mem_doomed",
                grantee_kind="character",
                grantee_id="c2",
                granted_by="u1",
                now=3.0,
            )

    def test_erasing_a_subject_removes_the_grants_they_made(self):
        # #477 erase parity: ADR 0011 says the erased subject's shares go with
        # them. In-memory already dropped the grants the subject made on
        # another owner's relic; the SQL adapters kept that row, so the same
        # erase left one permission behind there and none in memory.
        tenant = self.share_tenant()
        self.seed_relic(tenant, "mem_other_owner", user_id="u2")
        self.repo.grant_share(
            tenant_id=tenant,
            memory_id="mem_other_owner",
            grantee_kind="character",
            grantee_id="c2",
            granted_by="u1",
            now=1.0,
        )
        self.repo.grant_share(
            tenant_id=tenant,
            memory_id="mem_other_owner",
            grantee_kind="user",
            grantee_id="u1",
            granted_by="u2",
            now=2.0,
        )
        erased = self.repo.hard_delete_user_data("u1")
        self.assertGreaterEqual(erased.get("shares", 0), 1)
        # The relic is another owner's, so it survives; only the grants go.
        self.assertIsNotNone(
            self.repo.get_memory("mem_other_owner", tenant_id=tenant)
        )
        self.assertEqual(
            self.repo.list_shares(tenant_id=tenant, include_revoked=True), []
        )

    def test_a_grant_is_listed_for_its_grantee_and_its_tenant(self):
        tenant = self.share_tenant()
        self.seed_relic(tenant, "mem_share_1")
        self.repo.grant_share(
            tenant_id=tenant,
            memory_id="mem_share_1",
            grantee_kind="character",
            grantee_id="c2",
            granted_by="u1",
            now=10.0,
        )
        rows = self.repo.list_shares(tenant_id=tenant)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["memory_id"], "mem_share_1")
        self.assertEqual(rows[0]["grantee_kind"], "character")
        self.assertEqual(rows[0]["grantee_id"], "c2")
        self.assertEqual(rows[0]["granted_by"], "u1")
        self.assertEqual(rows[0]["granted_at"], 10.0)
        self.assertIsNone(rows[0]["revoked_at"])
        # Narrowing by the grantee finds it; narrowing by someone else does not.
        self.assertEqual(
            len(self.repo.list_shares(tenant_id=tenant, grantee_id="c2")), 1
        )
        self.assertEqual(self.repo.list_shares(tenant_id=tenant, grantee_id="c3"), [])
        # Another tenant sees nothing, even for the same relic and grantee.
        self.assertEqual(self.repo.list_shares(tenant_id=tenant + "_other"), [])
        self.assertEqual(
            self.repo.list_shares(tenant_id=tenant, memory_id="mem_other"), []
        )

    def test_a_revoked_grant_is_hidden_and_a_re_grant_revives_one_row(self):
        tenant = self.share_tenant()
        self.seed_relic(tenant, "mem_share_2")
        grant = dict(
            tenant_id=tenant,
            memory_id="mem_share_2",
            grantee_kind="user",
            grantee_id="u9",
            granted_by="u1",
        )
        self.repo.grant_share(**grant, now=1.0)
        self.assertTrue(self.revoke(**grant, now=2.0))
        # A second revoke changes nothing and says so: the caller that lost a
        # race is told its revoke was the no-op, not that it revoked.
        self.assertFalse(self.revoke(**grant, now=3.0))
        self.assertEqual(self.repo.list_shares(tenant_id=tenant), [])
        revoked = self.repo.list_shares(tenant_id=tenant, include_revoked=True)
        self.assertEqual(len(revoked), 1)
        self.assertEqual(revoked[0]["revoked_at"], 2.0)

        # Re-granting revives the same row instead of accumulating one per
        # grant cycle, so "who may read this" stays one answer per grantee.
        self.repo.grant_share(**grant, now=4.0)
        live = self.repo.list_shares(tenant_id=tenant)
        self.assertEqual(len(live), 1)
        self.assertIsNone(live[0]["revoked_at"])
        self.assertEqual(live[0]["granted_at"], 4.0)
        self.assertEqual(
            len(self.repo.list_shares(tenant_id=tenant, include_revoked=True)), 1
        )

    def seed_profile(self, tenant: str, memory_id: str, user_id: str = "u1") -> str:
        """A ``user_profile`` relic about ``user_id``, owned by nobody's character.

        It carries no ``character_id``: that absence is the whole point, because
        a shared relic has to reach a reader its own row never names.
        """

        author = "lar_profile_" + str(tenant)
        self.repo.save_character(
            {
                "id": author,
                "name": "Profile Author",
                "card": {"name": "Profile Author"},
                "created_at": 1.0,
                "tenant_id": tenant,
            }
        )
        self.repo.save_memory(
            new_memory(
                "fact",
                "the user lives in Berlin",
                id=memory_id,
                created_at=1.0,
                meta={"scope": "user_profile", "user_id": user_id, "character_id": author},
            )
        )
        self.assertIsNotNone(tenant)
        return memory_id

    def granted(self, tenant: str, character_id: str) -> frozenset:
        """The relic ids a character may read, derived from its live shares."""

        return shared_scope_ids(
            self.repo.list_shares(
                tenant_id=tenant,
                grantee_kind="character",
                grantee_id=character_id,
            )
        )

    def test_shared_profile_fact_is_visible_to_the_granted_character(self):
        tenant = self.share_tenant()
        self.seed_profile(tenant, "mem_profile_visible")
        self.repo.grant_share(
            tenant_id=tenant,
            memory_id="mem_profile_visible",
            grantee_kind="character",
            grantee_id="char_reader",
            granted_by="u1",
        )

        ids = self.granted(tenant, "char_reader")
        self.assertEqual(ids, frozenset({"mem_profile_visible"}))
        listed = self.repo.list_memories(
            character_id="char_reader", shared_ids=ids, tenant_id=tenant
        )
        self.assertEqual([memory.id for memory in listed], ["mem_profile_visible"])
        # The row is the source relic, never a copy: id, scope and owner are
        # the ones the store holds, so a citation still reads the original.
        [profile] = listed
        self.assertEqual(profile.id, "mem_profile_visible")
        self.assertEqual(profile.meta.get("scope"), "user_profile")
        self.assertEqual(profile.meta.get("user_id"), "u1")
        self.assertEqual(profile.meta.get("character_id"), "lar_profile_" + tenant)
        # The row is still the user's: the read that admits it names the reader,
        # never the owner, so a grant cannot be mistaken for the owner's own read.
        self.assertTrue(
            visible_in_scope(
                listed[0],
                scopes=("user_profile",),
                character_id="char_reader",
                shared_ids=ids,
            )
        )

    def test_shared_profile_fact_stays_invisible_without_a_share(self):
        tenant = self.share_tenant()
        self.seed_profile(tenant, "mem_profile_hidden")

        listed = self.repo.list_memories(character_id="char_reader")
        self.assertEqual([memory.id for memory in listed], [])
        [profile] = [
            memory
            for memory in self.repo.list_memories(include_all=True)
            if memory.id == "mem_profile_hidden"
        ]
        self.assertFalse(
            visible_in_scope(
                profile,
                scopes=("user_profile",),
                character_id="char_reader",
                user_id=None,
            )
        )

    def test_revoking_the_share_hides_the_fact_immediately(self):
        tenant = self.share_tenant()
        self.seed_profile(tenant, "mem_profile_revoked")
        grant = dict(
            tenant_id=tenant,
            memory_id="mem_profile_revoked",
            grantee_kind="character",
            grantee_id="char_reader",
        )
        self.repo.grant_share(**grant, granted_by="u1")
        self.assertEqual(self.granted(tenant, "char_reader"), frozenset({"mem_profile_revoked"}))

        self.assertTrue(self.revoke(**grant))
        self.assertEqual(self.granted(tenant, "char_reader"), frozenset())
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id="char_reader",
                shared_ids=self.granted(tenant, "char_reader"),
                tenant_id=tenant,
            )],
            [],
        )

    def test_no_cross_character_leak(self):
        tenant = self.share_tenant()
        self.seed_profile(tenant, "mem_profile_for_b")
        grant = dict(
            tenant_id=tenant,
            memory_id="mem_profile_for_b",
            grantee_kind="character",
            grantee_id="char_b",
        )
        self.repo.grant_share(**grant, granted_by="u1")
        # Seed a real relic id for another character. Returning the character
        # id here was the old test's bug: it handed ``list_memories`` an id no
        # relic (and no share) ever named, so the leak assertion could not fail.
        other = "mem_char_a_fact"
        other_owner = self.seed_relic(tenant, other, user_id="u1")
        self.assertNotEqual(other_owner, other)
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id=other_owner
            )],
            [other],
        )
        shared = self.granted(tenant, "char_b")
        self.assertEqual(shared, frozenset({"mem_profile_for_b"}))

        # No caller tenant means no row to bind the grant to: the set is a
        # hint, not a licence. This is the shape of the old defect - any id
        # handed in was admitted - and it must read nothing.
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id="char_c",
                shared_ids=shared | {other},
            )],
            [],
        )

        # ``char_b`` reads its granted profile and not another character's
        # relic, even when the other's real id is handed over in the same set.
        listed = self.repo.list_memories(
            character_id="char_b",
            shared_ids=shared | {other},
            tenant_id=tenant,
        )
        self.assertEqual([memory.id for memory in listed], ["mem_profile_for_b"])

        # A different character with the *same* id set is refused: the grant
        # names ``char_b``, and an id alone cannot be lent to ``char_c``.
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id="char_c",
                shared_ids=shared | {other},
                tenant_id=tenant,
            )],
            [],
        )

        # The same character in a different tenant is refused: the share row
        # and the relic's own row both belong to ``tenant``.
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id="char_b",
                shared_ids=shared | {other},
                tenant_id=tenant + "_other",
            )],
            [],
        )

        # An id set without a caller tenant is not a licence either; the
        # admission point has no row to bind, so it fails closed.
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id="char_b",
                shared_ids=shared | {other},
            )],
            [],
        )

        # A revoked grant is refused on the next read, even though the id is
        # still in the caller's set.
        self.assertTrue(self.revoke(**grant))
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id="char_b",
                shared_ids=shared | {other},
                tenant_id=tenant,
            )],
            [],
        )

        # Blank ids are not ids and never name a relic.
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories(
                character_id="char_b",
                shared_ids={"", "   "},
                tenant_id=tenant,
            )],
            [],
        )

    def revoke(self, **grant) -> bool:
        return self.repo.revoke_share(
            tenant_id=grant["tenant_id"],
            memory_id=grant["memory_id"],
            grantee_kind=grant["grantee_kind"],
            grantee_id=grant["grantee_id"],
            now=grant.get("now"),
        )

    def test_a_share_refuses_a_grant_nobody_can_match(self):
        tenant = self.share_tenant()
        for kwargs in (
            dict(grantee_kind="world", grantee_id="w1"),
            dict(grantee_kind="character", grantee_id=""),
            dict(grantee_kind="character", grantee_id="c2", memory_id=""),
            dict(grantee_kind="character", grantee_id="c2", tenant_id=""),
        ):
            fields = dict(
                tenant_id=tenant,
                memory_id="mem_share_3",
                granted_by="u1",
            )
            fields.update(kwargs)
            with self.assertRaises(ValueError, msg=repr(fields)):
                self.repo.grant_share(**fields)
        # The refusals wrote nothing.
        self.assertEqual(self.repo.list_shares(tenant_id=tenant), [])


class DeliveryContract:
    """P32a (#35): the delivery ledger, asserted for every adapter."""

    def delivery(self, decision_id="dec_1", channel="inbox", dedupe_key="dk_1",
                 now=1000.0, **fields):
        return self.repo.record_delivery(
            decision_id, channel, dedupe_key, now, **fields
        )

    def test_delivery_replay_is_idempotent(self):
        first = self.delivery()
        again = self.delivery(now=1010.0)
        self.assertEqual((first["id"], again["attempts"]), (again["id"], 1))
        self.assertEqual((again["state"], again["created_at"]), ("pending", 1000.0))
        self.assertEqual(self.repo.get_delivery(first["id"])["dedupe_key"], "dk_1")

    def test_dedupe_key_cannot_be_stolen(self):
        self.delivery()
        for decision_id, channel in (("dec_3", "inbox"), ("dec_1", "email")):
            with self.assertRaises(DeliveryConflict):
                self.repo.record_delivery(decision_id, channel, "dk_1", 1030.0)
        with self.assertRaises(DeliveryConflict):
            self.repo.suppress_delivery("dec_4", "inbox", "dk_1", "opt_out", 1040.0)
        self.assertEqual(len(self.repo.list_deliveries()), 1)

    def test_suppression_records_every_reason_and_never_overwrites(self):
        for index, reason in enumerate(("opt_out", "block", "closed")):
            receipt = self.repo.suppress_delivery(
                f"dec_s{index}", "inbox", f"dk_s{index}", reason, 2000.0 + index)
            self.assertEqual(
                (receipt["state"], receipt["last_error"], receipt["attempts"]),
                ("suppressed", reason, 0))
        self.assertEqual(
            [(r["last_error"], r["decision_id"])
             for r in self.repo.list_deliveries("suppressed")],
            [("closed", "dec_s2"), ("block", "dec_s1"), ("opt_out", "dec_s0")])
        replay = self.delivery("dec_s0", "inbox", "dk_s0", now=3000.0)
        self.assertEqual(
            (replay["state"], replay["last_error"]), ("suppressed", "opt_out"))
        delivered = self.delivery("dec_ok", "inbox", "dk_ok", now=4000.0)
        self.assertEqual(self.repo.suppress_delivery(
            "dec_ok", "inbox", "dk_ok", "opt_out", now=4010.0)["state"], "pending")
        self.assertEqual(self.repo.get_delivery(delivered["id"])["attempts"], 1)
        with self.assertRaises(ValueError):
            self.repo.suppress_delivery("dec_bad", "inbox", "dk_bad", " ", now=1.0)

    def test_delivery_reads_are_tenant_scoped_and_newest_first(self):
        t1 = self.delivery("dec_1", "inbox", "dk_1", 1000.0, tenant_id="t1",
                           user_id="u1", character_id="c1")
        self.delivery("dec_2", "email", "dk_2", 1001.0, tenant_id="t1",
                      user_id="u1", character_id="c1")
        self.delivery("dec_3", "inbox", "dk_3", 1002.0, tenant_id="t2",
                      user_id="u2", character_id="c2")
        self.assertEqual(
            [r["decision_id"] for r in self.repo.list_deliveries(tenant_id="t1")],
            ["dec_2", "dec_1"])
        self.assertIsNone(self.repo.get_delivery(t1["id"], tenant_id="t2"))
        self.assertEqual(self.repo.list_deliveries(tenant_id="t9"), [])
        with self.assertRaises(ValueError):
            self.repo.list_deliveries(state="archived")


class DeliveryInsertRaceContract:
    """#785: a lost dedupe race must raise, never return the winner's receipt."""

    def test_delivery_insert_race_never_returns_the_winners_receipt(self):
        repo = self.repo

        def race_winner_in(key, loser):
            original_lookup = repo._delivery_by_key
            calls = 0

            def racing_lookup(dedupe_key):
                nonlocal calls
                calls += 1
                if calls == 1:
                    self.assertIsNone(original_lookup(dedupe_key))
                    # The winner commits between our pre-select and our INSERT.
                    repo.record_delivery("dec_winner", "inbox", dedupe_key, 1000.0)
                    return None
                return original_lookup(dedupe_key)

            repo._delivery_by_key = racing_lookup
            try:
                with self.assertRaises(DeliveryConflict):
                    loser()
            finally:
                repo._delivery_by_key = original_lookup

        cases = (
            ("dk_race_record", lambda: repo.record_delivery(
                "dec_loser", "inbox", "dk_race_record", 1001.0)),
            ("dk_race_suppress", lambda: repo.suppress_delivery(
                "dec_loser", "email", "dk_race_suppress", "opt_out", 1001.0)),
        )
        for key, loser in cases:
            race_winner_in(key, loser)
            winner = repo.record_delivery("dec_winner", "inbox", key, 1002.0)
            self.assertEqual(winner["decision_id"], "dec_winner")
            self.assertEqual(
                [r["decision_id"] for r in repo.list_deliveries()
                 if r["dedupe_key"] == key],
                ["dec_winner"],
            )


class DeliverySchemaTests(unittest.TestCase):
    """P32a (#35): v26 is forward-only and both bootstraps carry the ledger."""

    def test_v26_builds_the_ledger_and_leaves_no_pending_step(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        columns = {
            row[1]
            for row in repo._connection.execute(
                "PRAGMA table_info(proactive_deliveries)"
            )
        }
        self.assertEqual(columns, {
            "id", "decision_id", "tenant_id", "user_id", "character_id",
            "channel", "dedupe_key", "state", "attempts", "last_error",
            "created_at", "delivered_at"})
        self.assertEqual(repo.pending_migrations(), [])
        self.assertTrue(
            any("proactive_deliveries" in sql for sql in POSTGRES_SCHEMA)
        )


class SceneContract:
    """P30a (#33): scenes, asserted for every adapter."""

    def scene_fixture(self, tenant_id="t1"):
        self.repo.save_character(
            {
                "id": "lar_1",
                "name": "Aurelia",
                "card": {"name": "Aurelia"},
                "created_at": 1.0,
                "tenant_id": tenant_id,
            }
        )
        self.repo.save_conversation(
            {
                "id": "conv_1",
                "character_id": "lar_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 0,
                "created_at": 10.0,
                "tenant_id": tenant_id,
            }
        )
        return self.repo.save_scene(
            {
                "id": "scene_1",
                "conversation_id": "conv_1",
                "world_id": "world_1",
                "turn_policy": "round_robin",
                "created_at": 20.0,
            }
        )

    def test_scene_round_trip_and_tenant_isolation(self):
        scene = self.scene_fixture()
        self.assertEqual(
            (scene["id"], scene["world_id"], scene["turn_policy"]),
            ("scene_1", "world_1", "round_robin"),
        )
        self.assertEqual(
            self.repo.get_scene("scene_1", tenant_id="t1")["turn_policy"],
            "round_robin",
        )
        self.assertIsNone(self.repo.get_scene("scene_1", tenant_id="t2"))
        self.assertIsNone(self.repo.get_scene("scene_missing"))
        self.assertEqual(
            [row["id"] for row in self.repo.list_scenes(tenant_id="t1")],
            ["scene_1"],
        )
        self.assertEqual(self.repo.list_scenes(tenant_id="t2"), [])
        self.assertEqual(self.repo.list_scenes(conversation_id="conv_missing"), [])

    def test_unknown_policy_and_missing_conversation_are_typed(self):
        self.scene_fixture()
        for scene in (
            {"id": "scene_bad", "conversation_id": "conv_1", "turn_policy": "director"},
            {"id": "scene_bad", "conversation_id": "conv_missing"},
        ):
            with self.assertRaises(BadRequest):
                self.repo.save_scene(scene)
        self.assertIsNone(self.repo.get_scene("scene_bad"))

    def test_cast_is_idempotent_and_removable(self):
        self.scene_fixture()
        self.repo.save_character(
            {"id": "lar_2", "name": "Bram", "card": {}, "created_at": 2.0,
             "tenant_id": "t1"}
        )
        first = self.repo.join_scene("scene_1", "lar_1", "lead", 30.0)
        self.repo.join_scene("scene_1", "lar_2", "cast", 31.0)
        self.assertEqual(
            [row["character_id"] for row in self.repo.list_scene_members("scene_1")],
            ["lar_1", "lar_2"],
        )
        again = self.repo.join_scene("scene_1", "lar_1", "narrator", 32.0)
        self.assertEqual((again["role"], again["joined_at"]), ("narrator", 30.0))
        self.assertEqual(
            [row["character_id"] for row in self.repo.list_scene_members("scene_1")],
            ["lar_1", "lar_2"],
        )
        # Replaying the same join neither moves the member nor rewrites
        # the first join time, so the cast order stays stable.
        replay = self.repo.join_scene("scene_1", "lar_1", "narrator", 99.0)
        self.assertEqual((replay["role"], replay["joined_at"]), ("narrator", 30.0))
        self.assertEqual(
            [
                (row["character_id"], row["joined_at"])
                for row in self.repo.list_scene_members("scene_1")
            ],
            [("lar_1", 30.0), ("lar_2", 31.0)],
        )
        self.assertEqual(len(self.repo.list_scene_members("scene_1")), 2)
        self.assertTrue(self.repo.remove_scene_member("scene_1", "lar_2"))
        self.assertFalse(self.repo.remove_scene_member("scene_1", "lar_2"))
        self.assertEqual(
            [row["character_id"] for row in self.repo.list_scene_members("scene_1")],
            ["lar_1"],
        )
        for scene_id, character_id, role in (
            ("scene_missing", "lar_1", "cast"),
            ("scene_1", "lar_missing", "cast"),
            ("scene_1", "lar_1", " "),
        ):
            with self.assertRaises(BadRequest):
                self.repo.join_scene(scene_id, character_id, role)
        self.assertEqual(first["role"], "lead")

    def test_cast_is_tenant_scoped(self):
        self.scene_fixture(tenant_id="t1")
        for character_id, tenant_id in (("lar_2", "t2"), ("lar_3", "t1")):
            self.repo.save_character(
                {
                    "id": character_id,
                    "name": character_id,
                    "card": {},
                    "created_at": 2.0,
                    "tenant_id": tenant_id,
                }
            )
        joined = self.repo.join_scene(
            "scene_1", "lar_3", "cast", 30.0, tenant_id="t1"
        )
        self.assertEqual(joined["character_id"], "lar_3")
        # A foreign tenant cannot see the scene, so it can neither join nor
        # remove members: the scene lookup refuses before any write.
        for character_id in ("lar_1", "lar_2", "lar_missing"):
            with self.assertRaises(BadRequest):
                self.repo.join_scene(
                    "scene_1", character_id, "cast", 40.0, tenant_id="t2"
                )
        # A foreign-tenant character cannot join this tenant's scene either.
        with self.assertRaises(BadRequest):
            self.repo.join_scene("scene_1", "lar_2", "cast", 40.0, tenant_id="t1")
        self.assertEqual(
            [
                row["character_id"]
                for row in self.repo.list_scene_members("scene_1", tenant_id="t1")
            ],
            ["lar_3"],
        )
        self.assertEqual(
            self.repo.list_scene_members("scene_1", tenant_id="t2"), []
        )
        self.assertFalse(
            self.repo.remove_scene_member("scene_1", "lar_3", tenant_id="t2")
        )
        self.assertEqual(
            [
                row["character_id"]
                for row in self.repo.list_scene_members("scene_1", tenant_id="t1")
            ],
            ["lar_3"],
        )


class SceneSchemaTests(unittest.TestCase):
    """P30a (#33): v27 and v40 are forward-only and both bootstraps carry them."""

    def test_v27_v40_build_scenes_and_the_cast_with_no_pending_step(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        columns = {
            row[1]
            for row in repo._connection.execute("PRAGMA table_info(scenes)")
        }
        self.assertEqual(
            columns,
            {"id", "conversation_id", "world_id", "turn_policy", "created_at"},
        )
        member_columns = {
            row[1]
            for row in repo._connection.execute("PRAGMA table_info(scene_members)")
        }
        self.assertEqual(
            member_columns, {"scene_id", "character_id", "role", "joined_at"}
        )
        self.assertEqual(repo.pending_migrations(), [])
        self.assertTrue(
            any("scenes" in sql for sql in migrations.POSTGRES_MIGRATION_STEPS[27])
        )
        self.assertTrue(
            any("scene_members" in sql for sql in migrations.POSTGRES_MIGRATION_STEPS[40])
        )


class WorldFactContract:
    """P27a (#30): worlds, visibility, knowledge and the timeline, per adapter.

    The review of #30 found the read path had no tenant and no world in it and
    no test could see that, so every cell of the visibility matrix is asserted
    here against both adapters rather than probed once by hand.
    """

    NOW = 1000.0

    def world(self, world_id="world_a", tenant_id="tenant-a"):
        return self.repo.save_world(
            {"id": world_id, "tenant_id": tenant_id, "name": "Aurelia's court"}
        )["id"]

    def fact(self, world_id, text, visibility, tenant_id="tenant-a", **window):
        return self.repo.save_world_fact(
            {"world_id": world_id, "fact": text, "visibility": visibility, **window},
            tenant_id=tenant_id,
        )

    def know(self, fact_id, character_id="lar_1", knows=True, source="test"):
        return self.repo.save_character_knowledge(
            {"character_id": character_id, "fact_id": fact_id,
             "knows": knows, "source": source}
        )

    def visible(self, character_id="lar_1", tenant_id="tenant-a",
                world_id=None, as_of=None):
        rows = self.repo.world_facts_for(
            character_id, self.NOW if as_of is None else as_of,
            tenant_id=tenant_id, world_id=world_id,
        )
        return sorted(row["fact"] for row in rows)

    def forget_world(self, world_id):
        worlds = getattr(self.repo, "worlds", None)
        if worlds is not None:
            worlds.pop(world_id, None)
        else:
            self.repo._execute("DELETE FROM worlds WHERE id = ?", (world_id,))

    def test_only_public_is_free_and_every_other_level_needs_an_edge(self):
        world = self.world()
        facts = {level: self.fact(world, level, level)
                 for level in repository.WORLD_VISIBILITIES}
        self.assertEqual(self.visible(), ["public"])

        for level in ("faction", "private", "secret"):
            self.know(facts[level]["id"])
        self.assertEqual(self.visible(),
                         ["faction", "private", "public", "secret"])

        # Revocation keeps the edge row and hides the fact again.
        self.know(facts["secret"]["id"], knows=False, source="revoked")
        self.assertEqual(self.visible(), ["faction", "private", "public"])
        self.assertEqual(
            [row["knows"] for row in self.repo.list_character_knowledge("lar_1")
             if row["fact_id"] == facts["secret"]["id"]],
            [False],
        )

    def test_the_timeline_is_half_open_and_excludes_the_future(self):
        world = self.world()
        self.fact(world, "undated", "public")
        self.fact(world, "open", "public", valid_from=self.NOW - 10)
        self.fact(world, "ended", "public", valid_from=self.NOW - 20,
                  valid_to=self.NOW - 1)
        # ``valid_to`` is exclusive: ending exactly now already excludes it.
        self.fact(world, "ends-now", "public", valid_from=self.NOW - 20,
                  valid_to=self.NOW)
        self.fact(world, "future", "public", valid_from=self.NOW + 1)
        self.assertEqual(self.visible(), ["open", "undated"])
        self.assertEqual(self.visible(as_of=self.NOW + 2),
                         ["future", "open", "undated"])
        # A knowledge edge does not override the timeline.
        future = [row for row in self.repo.list_world_facts(world, tenant_id="tenant-a")
                  if row["fact"] == "future"][0]
        self.know(future["id"])
        self.assertEqual(self.visible(), ["open", "undated"])

    def test_another_tenants_world_is_invisible(self):
        mine = self.world()
        theirs = self.world("world_b", tenant_id="tenant-b")
        self.fact(mine, "mine", "public")
        self.fact(theirs, "theirs", "public", tenant_id="tenant-b")
        self.assertEqual(self.visible(), ["mine"])
        self.assertEqual(self.visible(tenant_id="tenant-b"), ["theirs"])
        # Naming the other tenant's world does not open a hole either.
        self.assertEqual(self.visible(world_id=theirs), [])
        self.assertEqual(self.visible(tenant_id="tenant-b", world_id=mine), [])

    def test_world_id_narrows_the_read(self):
        first = self.world()
        second = self.world("world_c", tenant_id="tenant-a")
        self.fact(first, "first", "public")
        self.fact(second, "second", "public")
        self.assertEqual(self.visible(), ["first", "second"])
        self.assertEqual(self.visible(world_id=first), ["first"])
        self.assertEqual(self.visible(world_id=second), ["second"])

    def test_a_fact_whose_world_is_gone_is_invisible(self):
        world = self.world()
        self.fact(world, "orphan", "public")
        self.assertEqual(self.visible(), ["orphan"])
        self.forget_world(world)
        self.assertEqual(self.visible(), [])
        self.assertEqual(
            [row["fact"] for row in self.repo.list_world_facts(
                world, tenant_id="tenant-a")],
            [],
        )

    def test_a_world_is_only_read_back_for_its_own_tenant(self):
        world = self.world()
        self.assertEqual(self.repo.get_world(world)["name"], "Aurelia's court")
        self.assertIsNone(self.repo.get_world(world, tenant_id="tenant-b"))
        self.assertIsNone(self.repo.get_world("world_missing"))

    def test_an_edge_belongs_to_one_character(self):
        world = self.world()
        fact = self.fact(world, "secret", "secret")
        self.know(fact["id"], character_id="lar_1")
        self.know(fact["id"], character_id="lar_2", knows=False)
        self.assertEqual(self.visible(character_id="lar_1"), ["secret"])
        self.assertEqual(self.visible(character_id="lar_2"), [])
        # One row per (character, fact): a second write replaces, never fans out.
        self.know(fact["id"], character_id="lar_1", source="second")
        rows = [row for row in self.repo.list_character_knowledge("lar_1")
                if row["fact_id"] == fact["id"]]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"], "second")

    def test_can_know_does_not_answer_across_tenants(self):
        world = self.world()
        fact = self.fact(world, "public fact", "public")
        self.assertTrue(self.repo.can_know(
            "lar_1", fact["id"], self.NOW, tenant_id="tenant-a"))
        self.assertFalse(self.repo.can_know(
            "lar_1", fact["id"], self.NOW, tenant_id="tenant-b"))

    def test_a_fact_is_only_written_into_its_own_tenants_world(self):
        theirs = self.world("world_b", tenant_id="tenant-b")
        with self.assertRaises(BadRequest):
            self.fact(theirs, "planted", "public", tenant_id="tenant-a")
        with self.assertRaises(BadRequest):
            self.fact("world_does_not_exist", "nowhere", "public")
        self.assertEqual(self.visible(), [])
        self.assertEqual(self.visible(tenant_id="tenant-b"), [])

    def test_an_inverted_window_is_refused_at_write_time(self):
        world = self.world()
        with self.assertRaises(BadRequest):
            self.fact(world, "backwards", "public",
                      valid_from=self.NOW, valid_to=self.NOW - 5)
        self.assertEqual(self.visible(), [])

    def test_the_timeline_order_is_stable_for_both_adapters(self):
        world = self.world()
        self.fact(world, "late", "public", valid_from=self.NOW - 1)
        self.fact(world, "undated", "public")
        self.fact(world, "early", "public", valid_from=self.NOW - 9,
                  valid_to=self.NOW - 2)
        self.fact(world, "middle", "public", valid_from=self.NOW - 5)
        order = [row["fact"] for row in self.repo.world_facts_for(
            "lar_1", self.NOW, tenant_id="tenant-a")]
        self.assertEqual(order, ["undated", "middle", "late"])


class PersonaExposureIntegrityTests(unittest.TestCase):
    def test_tampered_exposure_row_is_refused(self):
        repo = InMemoryRepository()
        control = repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "dry"})
        treatment = repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "warm"})
        repo.save_persona_experiment(
            character_id="chr_exp", payload={
                "name": "onboarding", "arms": [
                    {"name": "control",
                     "persona_version_id": control["id"]},
                    {"name": "treatment",
                     "persona_version_id": treatment["id"]}]})
        conversation = repo.create_conversation({
            "tenant_id": "t1", "character_id": "chr_exp", "user_id": "u1"})
        kwargs = dict(character_id="chr_exp", name="onboarding",
                      conversation_id=conversation["id"], tenant_id="t1")
        exposure = repo.record_persona_exposure(**kwargs)
        repo.persona_exposures[exposure["id"]]["arm"] = "tampered"
        with self.assertRaises(PersonaExposureConflict):
            repo.record_persona_exposure(**kwargs)


class InMemoryRepositoryTests(
    RepositoryContract, DeliveryContract, ShareContract, SceneContract,
    PersonaVersionContract, WorldFactContract, unittest.TestCase,
):
    def make_repo(self):
        return InMemoryRepository()


class InMemoryListMemoriesRaceTests(unittest.TestCase):
    """#150: ``list_memories`` must not iterate the live ``memories`` dict."""

    def test_list_memories_survives_a_concurrent_writer(self):
        repo = InMemoryRepository()
        for index in range(200):
            repo.save_memory(
                new_memory("fact", f"seed {index}", meta={"character_id": "lar_1"})
            )

        stop = threading.Event()

        def writer():
            index = 0
            while not stop.is_set():
                repo.save_memory(
                    new_memory("fact", f"live {index}", meta={"character_id": "lar_1"})
                )
                index += 1

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        deadline = time.monotonic() + 2.0
        calls = 0
        try:
            while calls < 2000 and time.monotonic() < deadline:
                memories = repo.list_memories("lar_1", "main")
                calls += 1
                # A swallowed exception must not pass: the rows must still be there.
                self.assertGreaterEqual(len(memories), 200)
                self.assertTrue(
                    all(item.meta.get("character_id") == "lar_1" for item in memories)
                )
        finally:
            stop.set()
            thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())
        self.assertGreater(calls, 0)

        texts = {memory.text for memory in repo.list_memories("lar_1", "main")}
        self.assertIn("seed 0", texts)
        self.assertTrue(any(text.startswith("live ") for text in texts))


class SqliteRepositoryTests(
    RepositoryContract, DeliveryContract, DeliveryInsertRaceContract,
    ShareContract, SceneContract, PersonaVersionContract, WorldFactContract,
    unittest.TestCase,
):
    def make_repo(self):
        return SqliteRepository(":memory:")

    def test_lexical_fts_index_matches_active_rows_through_writes(self):
        self.repo.save_character({
            "id": "chr_fts", "name": "FTS",
            "card": {"name": "FTS"}, "created_at": 1.0,
            "tenant_id": "acme",
        })
        for memory_id in ("mem_fts_1", "mem_fts_2", "mem_fts_3"):
            self.repo.save_memory(new_memory(
                "fact", f"lantern {memory_id}", id=memory_id,
                meta={"character_id": "chr_fts"},
            ))
        self.repo.save_memory(new_memory(
            "fact", "tombstoned lantern", id="mem_fts_gone",
            status="tombstoned", meta={"character_id": "chr_fts"},
        ))

        def counts():
            fts = self.repo._fetchone(
                "SELECT COUNT(*) AS n FROM memory_fts"
            )["n"]
            active = self.repo._fetchone(
                "SELECT COUNT(*) AS n FROM memories WHERE status = 'active'"
            )["n"]
            return fts, active

        self.assertEqual(counts(), (3, 3))
        memory = self.repo.get_memory("mem_fts_1", tenant_id="acme")
        memory.status = "tombstoned"
        self.repo.save_memory(memory)
        self.assertEqual(counts(), (2, 2))
        memory.status = "active"
        self.repo.save_memory(memory)
        self.assertEqual(counts(), (3, 3))
        self.repo.delete_memory("mem_fts_2")
        self.assertEqual(counts(), (2, 2))
        # A DSAR erase deletes rows with plain SQL; the delete trigger keeps
        # the index in step.
        self.repo.save_memory(new_memory(
            "fact", "erase lantern", id="mem_fts_erase",
            meta={"character_id": "chr_fts", "user_id": "u_fts_erase"},
        ))
        self.assertEqual(counts(), (3, 3))
        self.repo.hard_delete_user_data("u_fts_erase")
        self.assertEqual(counts(), (2, 2))
        self.assertEqual(
            sorted(
                row["memory_id"]
                for row in self.repo.lexical_search("acme", "lantern")
            ),
            ["mem_fts_1", "mem_fts_3"],
        )

    def test_concurrent_patch_apply_keeps_one_reviewed_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            first = SqliteRepository(path)
            second = SqliteRepository(path)
            self.addCleanup(first.close)
            self.addCleanup(second.close)
            base = first.save_persona_version(
                character_id="chr_patch_race", spec={"voice": "dry"})
            preview = first.preview_persona_patch(
                "chr_patch_race", base["id"], {"voice": "warm"})
            results, errors = [], []
            barrier = threading.Barrier(2)

            def worker(repo):
                try:
                    barrier.wait(timeout=5)
                    results.append(repo.apply_persona_patch(
                        "chr_patch_race", base["id"], {"voice": "warm"},
                        reviewed_hash=preview["reviewed_hash"]))
                except Exception as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(repo,))
                       for repo in (first, second)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10.0)
            self.assertEqual(len(results), 1)
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], PersonaPatchConflict)
            rows = first.list_persona_versions("chr_patch_race")
            self.assertEqual([row["semver"] for row in rows],
                             ["1.0.0", "1.0.1"])
    def test_concurrent_exposure_recording_keeps_one_row(self):
        control = self.repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "dry"})
        treatment = self.repo.save_persona_version(
            character_id="chr_exp", spec={"voice": "warm"})
        experiment = self.repo.save_persona_experiment(
            character_id="chr_exp", payload={
                "name": "onboarding", "arms": [
                    {"name": "control",
                     "persona_version_id": control["id"]},
                    {"name": "treatment",
                     "persona_version_id": treatment["id"]}]})
        conversation = self.repo.create_conversation({
            "tenant_id": "t1", "character_id": "chr_exp", "user_id": "u1"})
        results, errors = [], []

        def worker():
            try:
                results.append(self.repo.record_persona_exposure(
                    character_id="chr_exp", name="onboarding",
                    conversation_id=conversation["id"], tenant_id="t1"))
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        self.assertEqual(errors, [])
        self.assertEqual(len({row["id"] for row in results}), 1)
        self.assertEqual(
            len(self.repo.list_persona_exposures(experiment["id"])), 1)

    def faulty_connection(self, real, fail_on):
        class Faulty:
            def __init__(self, connection, failing_sql):
                self._real, self._fail_on = connection, failing_sql

            def execute(self, sql, *args, **kwargs):
                if isinstance(sql, str) and sql.startswith(self._fail_on):
                    raise RuntimeError("injected failure at " + self._fail_on)
                return self._real.execute(sql, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._real, name)

        return Faulty(real, fail_on)

    def count_rows(self, table):
        row = self.repo._connection.execute(
            f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row[0])

    def test_schema_version(self):
        self.assertEqual(self.repo.schema_version(), SCHEMA_VERSION)

    def test_erase_succeeds_without_outbox_tables(self):
        # A database upgraded from before the outbox slice has schema v7 but
        # no outbox tables. Erase must not fail just because it cannot sweep
        # a journal that does not exist.
        self.repo._execute("DROP TABLE outbox_consumers")
        self.repo._execute("DROP TABLE outbox")
        self.repo.save_idempotency(
            "cached",
            "POST",
            "/v1/messages",
            200,
            {"relationship": {"user_id": "u1"}},
        )

        erased = self.repo.hard_delete_user_data("u1")

        self.assertEqual(erased["outbox"], 0)
        self.assertEqual(erased["idempotency"], 1)

    def test_lease_acquire_is_exclusive_across_two_handles(self):
        """Two processes on one database file: one holder, no shared memory."""

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "leases.db")
            first = SqliteRepository(path)
            self.addCleanup(first.close)
            second = SqliteRepository(path)
            self.addCleanup(second.close)

            self.assertTrue(first.acquire_lease("tick", "dev-1", 30.0, now=100.0))
            self.assertFalse(
                second.acquire_lease("tick", "dev-2", 30.0, now=101.0)
            )
            # The second handle reads the stored row, not a cache of its own,
            # so the takeover happens in the database, not in this process.
            self.assertTrue(second.acquire_lease("tick", "dev-2", 30.0, now=130.0))
            self.assertFalse(
                first.acquire_lease("tick", "dev-1", 30.0, now=131.0)
            )

    def test_lease_acquire_is_atomic_under_a_barrier(self):
        """Two handles released together must not both win: one statement."""

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "leases.db")
            first = SqliteRepository(path)
            self.addCleanup(first.close)
            second = SqliteRepository(path)
            self.addCleanup(second.close)

            barrier = threading.Barrier(2)
            results = {}

            def take(handle, tag):
                barrier.wait(timeout=5)
                results[tag] = handle.acquire_lease("tick", tag, 300.0, now=1000.0)

            threads = [
                threading.Thread(target=take, args=(first, "dev-1")),
                threading.Thread(target=take, args=(second, "dev-2")),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(sorted(results.values()), [False, True], results)

    def test_lease_acquire_survives_a_paused_read(self):
        """A reader paused between read and write must not make both win.

        This is the shape of the two-process race in #508 review: two handles
        both read "expired", then both write. The winner must be decided by the
        write itself, so pausing a ``SELECT FROM leases`` cannot turn two
        readers into two winners.
        """

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "leases.db")
            first = SqliteRepository(path)
            self.addCleanup(first.close)
            second = SqliteRepository(path)
            self.addCleanup(second.close)

            reached = threading.Barrier(2)
            gate = threading.Barrier(2)

            def pause_between_read_and_write(handle):
                real = handle._fetchone

                def fetchone(sql, params=()):
                    row = real(sql, params)
                    if "FROM leases" in sql:
                        # Both reads land before either write proceeds.
                        reached.wait(timeout=5)
                        gate.wait(timeout=5)
                    return row

                handle._fetchone = fetchone

            pause_between_read_and_write(first)
            pause_between_read_and_write(second)

            results = {}

            def take(handle, tag):
                results[tag] = handle.acquire_lease("tick", tag, 300.0, now=1000.0)

            threads = [
                threading.Thread(target=take, args=(first, "dev-1")),
                threading.Thread(target=take, args=(second, "dev-2")),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(sorted(results.values()), [False, True], results)


if __name__ == "__main__":
    unittest.main()


class _InjectOnItems(dict):
    """A dict whose ``items()`` inserts one row on the second ``next()``.

    Models a writer landing mid-iteration: CPython raises
    ``RuntimeError: dictionary changed size during iteration`` on the next step.
    """

    def __init__(self, seed, inject):
        super().__init__(seed)
        self._inject = inject
        self.fired = False

    def items(self):
        def generate():
            for index, key in enumerate(dict.keys(self)):
                if index == 1 and not self.fired:
                    self.fired = True
                    self._inject()
                yield key, dict.__getitem__(self, key)

        return generate()


class _InjectOnIter(dict):
    """Same injection, on ``__iter__`` (the ``set(self.memories)`` site)."""

    def __init__(self, seed, inject):
        super().__init__(seed)
        self._inject = inject
        self.fired = False

    def __iter__(self):
        def generate():
            for index, key in enumerate(dict.keys(self)):
                if index == 1 and not self.fired:
                    self.fired = True
                    self._inject()
                yield key

        return generate()


class _AppendOnStop(list):
    """Appends one row when iteration stops: a writer landing in the rebuild."""

    def __init__(self, seed, extra):
        super().__init__(seed)
        self._extra = extra
        self.fired = False

    def __iter__(self):
        for item in list.__iter__(self):
            yield item
        if not self.fired:
            self.fired = True
            self.append(self._extra)


class InMemoryHardDeleteSnapshotTests(unittest.TestCase):
    """#160: ``hard_delete_user_data`` must snapshot each collection first."""

    @staticmethod
    def _conversation(conversation_id, user_id):
        return {
            "id": conversation_id,
            "character_id": "lar_1",
            "user_id": user_id,
            "branch_id": "main",
            "parent_id": None,
            "turn": 1,
            "created_at": 1.0,
        }

    @staticmethod
    def _memory(text, user_id="u1"):
        return new_memory("fact", text, meta={"user_id": user_id})

    def test_conversations_items_is_snapshotted(self):
        repo = InMemoryRepository()
        repo.save_conversation(self._conversation("conv_u1", "u1"))
        repo.save_conversation(self._conversation("conv_u2", "u2"))
        repo.conversations = _InjectOnItems(
            dict(repo.conversations),
            lambda: repo.save_conversation(self._conversation("conv_live", "u2")),
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["conversations"], 1)
        self.assertNotIn("conv_u1", repo.conversations)
        self.assertIn("conv_u2", repo.conversations)

    def test_memories_items_is_snapshotted(self):
        repo = InMemoryRepository()
        repo.save_memory(self._memory("one"))
        repo.save_memory(self._memory("two"))
        repo.save_memory(self._memory("other", user_id="u2"))
        repo.memories = _InjectOnItems(
            dict(repo.memories),
            lambda: repo.save_memory(self._memory("live", user_id="u2")),
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["memories"], 2)
        self.assertTrue(
            all(
                memory.meta.get("user_id") != "u1"
                for memory in repo.memories.values()
            )
        )

    def test_idempotency_items_is_snapshotted(self):
        repo = InMemoryRepository()
        repo.save_idempotency(
            "k-u1", "POST", "/v1/messages", 200,
            {"reply": "hi", "relationship": {"user_id": "u1"}},
        )
        repo.save_idempotency(
            "k-u2", "POST", "/v1/messages", 200,
            {"reply": "hi", "relationship": {"user_id": "u2"}},
        )
        repo.idempotency = _InjectOnItems(
            dict(repo.idempotency),
            lambda: repo.save_idempotency(
                "k-live", "POST", "/v1/messages", 200, {"reply": "live"}
            ),
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["idempotency"], 1)
        self.assertIsNone(repo.get_idempotency("k-u1"))
        self.assertIsNotNone(repo.get_idempotency("k-u2"))

    def test_embeddings_items_is_snapshotted(self):
        repo = InMemoryRepository()
        repo.save_embedding("mem_a", "model", [0.1])
        repo.save_embedding("mem_b", "model", [0.2])
        repo.embeddings = _InjectOnItems(
            dict(repo.embeddings),
            lambda: repo.save_embedding("mem_live", "model", [0.3]),
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["embeddings"], 2)

    def test_set_of_memories_is_snapshotted(self):
        repo = InMemoryRepository()
        repo.save_memory(self._memory("subject"))
        repo.save_memory(self._memory("other one", user_id="u2"))
        repo.save_memory(self._memory("other two", user_id="u2"))
        repo.memories = _InjectOnIter(
            dict(repo.memories),
            lambda: repo.save_memory(self._memory("live", user_id="u2")),
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["memories"], 1)

    def test_memory_saved_after_the_snapshot_survives(self):
        repo = InMemoryRepository()
        for text in ("one", "two"):
            repo.save_memory(self._memory(text))
        saved = {}

        class _DeleteHookDict(dict):
            def __delitem__(inner, key):
                if not saved:
                    saved["memory"] = new_memory(
                        "fact", "saved during erase", meta={"user_id": "u1"}
                    )
                    repo.save_memory(saved["memory"])
                dict.__delitem__(inner, key)

        repo.memories = _DeleteHookDict(dict(repo.memories))

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["memories"], 2)
        self.assertIn(saved["memory"].id, repo.memories)

    def test_transactions_keep_a_row_appended_when_iteration_stops(self):
        repo = InMemoryRepository()
        repo.transactions = _AppendOnStop(
            [
                {"id": "txn_1", "user_id": "u1", "amount": 1},
                {"id": "txn_2", "user_id": "u1", "amount": 2},
                {"id": "txn_3", "user_id": "u2", "amount": 3},
            ],
            {"id": "txn_late", "user_id": "u2", "amount": 4},
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["transactions"], 2)
        self.assertEqual(
            [row["id"] for row in repo.transactions], ["txn_3", "txn_late"]
        )

    def test_moderation_keeps_a_row_appended_when_iteration_stops(self):
        repo = InMemoryRepository()
        repo.moderation = _AppendOnStop(
            [
                {"id": "mod_1", "reporter_id": "u1"},
                {"id": "mod_2", "reporter_id": "u2"},
            ],
            {"id": "mod_late", "reporter_id": "u2"},
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["moderation"], 1)
        self.assertEqual(
            [row["id"] for row in repo.moderation], ["mod_2", "mod_late"]
        )

    def test_proactive_keeps_a_row_appended_when_iteration_stops(self):
        repo = InMemoryRepository()
        repo.proactive = _AppendOnStop(
            [
                {"id": "pro_1", "user_id": "u1"},
                {"id": "pro_2", "user_id": "u2"},
            ],
            {"id": "pro_late", "user_id": "u2"},
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["proactive"], 1)
        self.assertEqual(
            [row["id"] for row in repo.proactive], ["pro_2", "pro_late"]
        )

    def test_events_keep_a_row_appended_when_iteration_stops(self):
        repo = InMemoryRepository()
        repo.save_conversation(self._conversation("conv_u1", "u1"))
        repo.events = _AppendOnStop(
            [
                {"id": "evt_u1", "session_id": "conv_u1", "type": "billing.coins",
                 "payload": {}, "created_at": 1.0},
                {"id": "evt_u2", "session_id": "conv_u2", "type": "billing.coins",
                 "payload": {}, "created_at": 2.0},
            ],
            {"id": "evt_late", "session_id": "conv_u2", "type": "billing.coins",
             "payload": {}, "created_at": 3.0},
        )

        erased = repo.hard_delete_user_data("u1")

        self.assertEqual(erased["events"], 1)
        self.assertEqual(
            [event["id"] for event in repo.events], ["evt_u2", "evt_late"]
        )


class _PruneOnSecondStep(list):
    """Starts a prune on the second ``next()`` of an erase scan (#170).

    The prune runs in its own thread, which is what makes the interleaving real:
    with ``prune_events`` unlocked it rebinds ``self.events`` while the erase is
    still consuming the index list it computed from the old object, so the
    erase's ``del self.events[index]`` lands on the wrong row. Real caller:
    ``maintenance.py:131`` prunes events on a timer.
    """

    def __init__(self, seed, prune):
        super().__init__(seed)
        self._prune = prune
        self.fired = False
        self.thread = None
        self.result = {}
        self.finished = threading.Event()

    def __iter__(self):
        for index, item in enumerate(list.__iter__(self)):
            if index == 1 and not self.fired:
                self.fired = True

                def work():
                    self.result["removed"] = self._prune()
                    self.finished.set()

                self.thread = threading.Thread(target=work, daemon=True)
                self.thread.start()
                # The unlocked prune only needs a scheduling window; the lock,
                # when present, makes this wait time out and hands the prune
                # to run after the erase releases it.
                self.finished.wait(timeout=0.5)
            yield item


class InMemoryErasePruneInterleavingTests(unittest.TestCase):
    """#170: ``prune_events`` must rebind ``self.events`` under ``_list_lock``."""

    def test_prune_during_the_erase_scan_cannot_shift_the_delete_index(self):
        repo = InMemoryRepository()
        user = "u1"
        pruned = {
            "id": "evt_pruned",
            "session_id": None,
            "type": "heartbeat",
            "payload": {"user_id": "u2"},
            "created_at": 100.0,
        }
        doomed = {
            "id": "evt_doomed",
            "session_id": None,
            "type": "turn",
            "payload": {"user_id": user},
            "created_at": 300.0,
        }
        survivor = {
            "id": "evt_survivor",
            "session_id": None,
            "type": "turn",
            "payload": {"user_id": "u2"},
            "created_at": 300.0,
        }
        events = _PruneOnSecondStep(
            [pruned, doomed, survivor], lambda: repo.prune_events(200.0)
        )
        repo.events = events

        erased = repo.hard_delete_user_data(user)
        events.thread.join(timeout=5)

        self.assertFalse(events.thread.is_alive(), "the prune never returned")
        self.assertEqual(events.result.get("removed"), 1)
        self.assertEqual(erased["events"], 1)
        # Exactly the untouched row survives: the pruned row is not resurrected
        # and the stale index did not delete a row the erase did not select.
        self.assertEqual([event["id"] for event in repo.events], ["evt_survivor"])


class InMemoryReaderConcurrencyTests(unittest.TestCase):
    """#169: two readers must not iterate a container a writer can grow.

    Each witness pairs one public writer with one public reader, runs the
    writer on a background thread and the reader on this thread (so a
    ``RuntimeError`` raised by the reader is the test's error, not a swallowed
    thread exception), and asserts both sides actually raced: the writer made
    at least ``MIN_WRITES`` inserts and the reader at least ``MIN_READS``
    successful calls. ``sys.setswitchinterval(1e-6)`` makes the interleaving
    land inside the read loop instead of only between whole calls.
    """

    MIN_READS = 100_000
    MIN_WRITES = 10_000
    DEADLINE = 10.0

    def setUp(self):
        self._switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        self.addCleanup(sys.setswitchinterval, self._switch_interval)

    def _race(self, write, read):
        stop = threading.Event()
        writes = [0]

        def writer():
            index = 0
            while not stop.is_set():
                write(index)
                writes[0] += 1
                index += 1

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        reads = 0
        deadline = time.monotonic() + self.DEADLINE
        try:
            while reads < self.MIN_READS and time.monotonic() < deadline:
                read()
                reads += 1
        finally:
            stop.set()
            thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive(), "writer thread did not stop")
        self.assertGreaterEqual(reads, self.MIN_READS, "reader never completed its calls")
        self.assertGreaterEqual(writes[0], self.MIN_WRITES, "writer never performed inserts")

    def test_is_blocked_reads_a_snapshot_while_blocks_grow(self):
        repo = InMemoryRepository()
        for index in range(4):
            repo.add_block("u-1", "lar_%d" % index)

        def write(index):
            # ``add_block`` is the public writer; the pop only keeps the
            # container small so 100,000 reads fit in the deadline.
            repo.add_block("u-2", "lar_live_%d" % index)
            repo.blocks.pop(("default", "u-2", "lar_live_%d" % (index - 4)), None)

        self._race(write, lambda: repo.is_blocked("nobody", "nothing"))

        self.assertTrue(repo.is_blocked("u-1", "lar_0"))
        self.assertTrue(repo.is_blocked("u-1", "lar_3"))

    def test_list_blocks_reads_a_snapshot_while_blocks_grow(self):
        repo = InMemoryRepository()
        for index in range(4):
            repo.add_block("u-1", "lar_%d" % index)

        def write(index):
            # ``add_block`` is the public writer; the pop only keeps the
            # container small so 100,000 reads fit in the deadline.
            repo.add_block("u-2", "lar_live_%d" % index)
            repo.blocks.pop(("default", "u-2", "lar_live_%d" % (index - 4)), None)

        self._race(write, lambda: repo.list_blocks("u-1"))

        self.assertEqual(
            {row["target_id"] for row in repo.list_blocks("u-1")},
            {"lar_0", "lar_1", "lar_2", "lar_3"},
        )

    def test_get_subscription_reads_a_snapshot_while_subscriptions_grow(self):
        repo = InMemoryRepository()
        repo.save_subscription({"user_id": "u-1", "tenant_id": "t1"})

        def write(index):
            repo.save_subscription({"user_id": "live_%d" % index, "tenant_id": "t2"})
            repo.subscriptions.pop(("t2", "live_%d" % (index - 4)), None)

        self._race(write, lambda: repo.get_subscription("nobody"))

        self.assertEqual(repo.get_subscription("u-1")["user_id"], "u-1")


class _EnqueueBeforeRebindRepository(InMemoryRepository):
    """Fires ``enqueue`` once, between prune's scan and its rebind (#173)."""

    def __init__(self, enqueue):
        super().__init__()
        self._hook, self._rebinds = enqueue, 0

    def __setattr__(self, name, value):
        if name == "jobs" and "jobs" in self.__dict__:
            self._rebinds += 1
            if self._rebinds == 1:
                self._hook()
        object.__setattr__(self, name, value)


class InMemoryPruneJobsInterleavingTests(unittest.TestCase):
    """#173: no **unlocked** iteration of the live ``jobs`` dict."""

    def setUp(self):
        self._switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        self.addCleanup(sys.setswitchinterval, self._switch_interval)

    def test_a_job_enqueued_between_the_scan_and_the_rebind_survives(self):
        enqueued, landed = {}, threading.Event()

        def enqueue_once():
            enqueued["job"] = repo.enqueue_job({"status": "pending"})
            landed.set()

        def fire():
            thread = threading.Thread(target=enqueue_once, daemon=True)
            thread.start()
            # Unlocked: returns at once, rebind drops the insert. Locked: waits.
            landed.wait(timeout=0.5)
            enqueued["thread"] = thread

        repo = _EnqueueBeforeRebindRepository(fire)
        seeded = repo.enqueue_job({"status": "done"})
        repo.jobs[seeded["id"]]["updated_at"] = 10.0

        self.assertEqual(repo.prune_jobs(100.0), 1)
        enqueued["thread"].join(timeout=10.0)
        self.assertFalse(enqueued["thread"].is_alive(), "the enqueue never returned")
        job = repo.jobs.get(enqueued["job"]["id"])
        self.assertIsNotNone(
            job,
            "a job enqueued between prune_jobs' scan and its rebind was silently"
            " dropped",
        )
        self.assertEqual(job["status"], "pending", "the surviving job lost its status")

    def test_jobs_operations_racing_an_enqueue_are_neither_fatal_nor_lossy(self):
        repo = InMemoryRepository()
        seeded = repo.enqueue_job({"status": "done"})
        repo.jobs[seeded["id"]]["updated_at"] = 10.0
        stop, ids = threading.Event(), []

        def writer():
            try:
                while len(ids) < 3000:
                    ids.append(repo.enqueue_job({"status": "pending"})["id"])
            finally:
                stop.set()

        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        try:
            while not stop.wait(0.001):
                try:
                    repo.prune_jobs(100.0)
                    repo.claim_job(0.0)
                    repo.job_stats()
                    repo.list_jobs(limit=3)
                    repo.recover_stale_jobs(0.0, lease=0.0)
                except RuntimeError as exc:
                    self.fail("a jobs operation iterated the live dict: %r" % (exc,))
        finally:
            thread.join(timeout=10.0)
        self.assertFalse(thread.is_alive(), "the enqueue writer never stopped")
        self.assertGreaterEqual(len(ids), 3000, "the writer never enqueued its target")
        missing = [job_id for job_id in ids if job_id not in repo.jobs]
        self.assertEqual(
            missing,
            [],
            "jobs enqueued during a prune were silently dropped: %d" % len(missing),
        )

    def test_a_hard_delete_in_the_scan_rebind_seam_is_not_undone(self):
        landed, box, fatal = threading.Event(), {}, []

        def erase():
            try:
                box["erased"] = repo.hard_delete_user_data("victim")
            except Exception as exc:  # noqa: BLE001 - asserted, not swallowed
                fatal.append(exc)
            finally:
                landed.set()

        def fire():
            box["thread"] = threading.Thread(target=erase, daemon=True)
            box["thread"].start()
            # Locked erase waits for the rebind and deletes the live dict after
            # it; an unlocked erase runs in the seam and the rebind undoes it.
            landed.wait(timeout=0.5)

        repo = _EnqueueBeforeRebindRepository(fire)
        victim = repo.enqueue_job({"status": "pending", "payload": {"user_id": "victim"}})
        stale = repo.enqueue_job({"status": "done"})
        repo.jobs[stale["id"]]["updated_at"] = 10.0

        self.assertEqual(repo.prune_jobs(100.0), 1)
        box["thread"].join(timeout=10.0)
        self.assertFalse(box["thread"].is_alive(), "the erase never returned")
        self.assertEqual(fatal, [], "the erase raised during a prune: %r" % (fatal,))
        self.assertEqual(box["erased"]["jobs"], 1)
        self.assertNotIn(
            victim["id"],
            repo.jobs,
            "prune_jobs' rebind resurrected a job hard_delete_user_data erased",
        )
class OutboxSchemaMigrationTests(unittest.TestCase):
    """#105: the outbox tables need a versioned step, not only a bootstrap."""

    # Undo both the ``__init__`` bootstrap and the v8 row: the state a restored
    # or partially migrated database is really in.
    V7 = (
        "DROP TABLE IF EXISTS outbox_consumers;"
        "DROP TABLE IF EXISTS outbox;"
        "DELETE FROM schema_migrations WHERE version >= 8;"
    )

    def _tables(self, repo):
        sql = "SELECT name FROM sqlite_master WHERE type = 'table'"
        return {row["name"] for row in repo._fetchall(sql)}

    def test_v7_database_reaches_the_latest_version_through_migrate_alone(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        repo._connection.executescript(self.V7)
        self.assertEqual(repo.schema_version(), 7)
        self.assertEqual(repo.schema_status()["outbox_tables"], [])

        repo.migrate()

        self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
        status = repo.schema_status()
        self.assertEqual(status["pending_steps"], 0)
        self.assertEqual(status["outbox_tables"], ["outbox", "outbox_consumers"])

    def test_fresh_and_upgraded_installs_agree(self):
        fresh = SqliteRepository(":memory:")
        self.addCleanup(fresh.close)
        upgraded = SqliteRepository(":memory:")
        self.addCleanup(upgraded.close)
        upgraded._connection.executescript(self.V7)
        upgraded.migrate()

        self.assertEqual(fresh.schema_version(), upgraded.schema_version())
        self.assertEqual(self._tables(fresh), self._tables(upgraded))

    def test_schema_status_counts_pending_steps_on_a_v7_database(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        repo._connection.executescript(self.V7)

        status = repo.schema_status()

        self.assertEqual(status["schema_version"], 7)
        self.assertEqual(status["latest_version"], SCHEMA_VERSION)
        # 8..18: one more pending step than the v17 ladder had.
        self.assertEqual(status["pending_steps"], SCHEMA_VERSION - 7)
        self.assertEqual(status["outbox_tables"], [])


class PatternSchemaMigrationTests(unittest.TestCase):
    """#20 S1: v12 adds the pattern table through the registry, not a bootstrap."""

    V11 = (
        "DROP TABLE IF EXISTS memory_patterns;"
        "DELETE FROM schema_migrations WHERE version >= 12;"
    )

    def _tables(self, repo):
        sql = "SELECT name FROM sqlite_master WHERE type = 'table'"
        return {row["name"] for row in repo._fetchall(sql)}

    def test_v11_database_upgrades_and_reopen_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo = SqliteRepository(path)
            repo._connection.executescript(self.V11)
            self.assertEqual(repo.schema_version(), 11)
            self.assertNotIn("memory_patterns", self._tables(repo))

            repo.migrate()
            self.assertEqual(
                (repo.schema_version(), repo.pending_migrations()),
                (SCHEMA_VERSION, []),
            )
            self.assertIn("memory_patterns", self._tables(repo))
            repo.close()

            reopened = SqliteRepository(path)
            self.addCleanup(reopened.close)
            self.assertEqual(
                (reopened.schema_version(), reopened.pending_migrations()),
                (SCHEMA_VERSION, []),
            )
            self.assertIn("memory_patterns", self._tables(reopened))


class LoreCardMappingTests(unittest.TestCase):
    """#31 slice 1: the only Tavern ``character_book`` mapping."""

    def test_a_tavern_book_maps_every_storage_field(self):
        card = {"spec": "chara_card_v2", "data": {"name": "Mira", "character_book": {
            "entries": [
                {"keys": ["harbor", "tide"], "secondary_keys": ["night"],
                 "content": "The harbor sleeps after dark.", "insertion_order": 40,
                 "position": 0, "disabled": True, "recursive": True},
                {"key": "moon", "content": "   ", "insertion_order": 1},
                {"key": "moon", "content": "  Moon lore.  ", "position": "AFTER",
                 "insertion_order": "7"},
                "not an entry",
            ]}}}

        entries = entries_from_card(card)

        self.assertEqual(len(entries), 2, "empty content and non-dict are skipped")
        self.assertEqual(entries[0], {
            "keys": ["harbor", "tide"], "secondary_keys": ["night"],
            "content": "The harbor sleeps after dark.", "priority": 40,
            "position": "before", "recursive": 1, "enabled": 0,
            "embedding": None, "ordinal": 0,
        })
        second = entries[1]
        self.assertEqual(second["keys"], ["moon"], "V1 ``key`` becomes a list")
        self.assertEqual((second["priority"], second["position"]), (7, "after"))
        self.assertEqual((second["enabled"], second["ordinal"]), (1, 2))

    def test_a_card_without_a_book_maps_to_nothing(self):
        self.assertEqual(entries_from_card({"name": "Mira"}), [])
        self.assertEqual(entries_from_card({"data": {"character_book": None}}), [])
        self.assertEqual(
            entries_from_card({"data": {"character_book": {"entries": "nope"}}}), []
        )


class LoreEntriesMigrationTests(unittest.TestCase):
    """#31 slice 1: one forward step, the same DDL text on both dialects."""

    def _connection(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        self.addCleanup(conn.close)

        def run_script(script):
            for statement in script.split(";"):
                if statement.strip():
                    conn.execute(statement)

        return conn, migrations.SqliteMigrationConnection(conn.execute, run_script)

    def test_the_newest_step_ships_on_both_dialects(self):
        # The dialect-parity assertions below were written for v19's ALTERs, so
        # they keep pointing at it by name; the *newest* step is asserted
        # separately, which is what catches a step registered on one ladder only.
        step = next(
            item
            for item in migrations.STEPS
            if item.name == "memory scope, trust and embedding identity"
        )
        self.assertEqual(step.version, 19)
        newest = migrations.STEPS[-1]
        self.assertEqual(
            (newest.version, newest.name),
            (migrations.SCHEMA_VERSION, "lexical memory search backend"),
        )
        # v42 ships the FTS5 index/triggers on SQLite and the generated
        # tsvector plus GIN index on Postgres.
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[newest.version]), 2)
        newest_postgres = "\n".join(migrations.POSTGRES_MIGRATION_STEPS[newest.version])
        self.assertIn("text_tsv tsvector", newest_postgres)
        self.assertIn("GIN (text_tsv)", newest_postgres)
        self.assertIn("memory_fts", newest.statements[0])
        # v41 still rebuilds ``turn_traces`` with the cascade FK on both
        # dialects, asserted by version so adding a step cannot hide it.
        v41 = next(item for item in migrations.STEPS if item.version == 41)
        self.assertEqual(v41.name, "cascading turn traces")
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[41]), 2)
        v41_postgres = "\n".join(migrations.POSTGRES_MIGRATION_STEPS[41])
        self.assertIn("DELETE FROM turn_traces", v41_postgres)
        self.assertIn("ON DELETE CASCADE", v41_postgres)
        self.assertIn("ON DELETE CASCADE", v41.statements[0])
        # #30 review: one command per element, because ``Migration.up``
        # executes each statement on its own connection call.
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[32]), 4)
        newest_sql = "\n".join(migrations.POSTGRES_MIGRATION_STEPS[32])
        for table in ("worlds", "world_facts", "character_knowledge"):
            self.assertIn("CREATE TABLE IF NOT EXISTS " + table, newest_sql)
        approvals = next(
            item for item in migrations.STEPS if item.name == "memory write approvals"
        )
        self.assertEqual(approvals.version, 29)
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[29]), 4)
        self.assertIn(
            "memory_approvals", migrations.POSTGRES_MIGRATION_STEPS[29][0]
        )
        # #56: the replay record ships in both dialects, one statement per
        # element so each runs on its own connection call.
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[34]), 5)
        self.assertIn("turn_records", migrations.POSTGRES_MIGRATION_STEPS[34][0])
        feature_flags = next(
            item for item in migrations.STEPS if item.name == "feature flag overrides"
        )
        self.assertEqual(feature_flags.version, 24)
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[24]), 1)
        self.assertIn("feature_flags", migrations.POSTGRES_MIGRATION_STEPS[24][0])
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[26]), 2)
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[39]), 4)
        self.assertIn(
            "proactive_deliveries",
            migrations.POSTGRES_MIGRATION_STEPS[26][0],
        )
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[40]), 2)
        self.assertIn("scene_members", migrations.POSTGRES_MIGRATION_STEPS[40][0])

        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[30]), 4)
        self.assertIn(
            "proactive_decisions",
            migrations.POSTGRES_MIGRATION_STEPS[30][0],
        )
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[31]), 3)
        self.assertIn(
            "persona_versions",
            migrations.POSTGRES_MIGRATION_STEPS[31][0],
        )
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[27]), 2)
        self.assertIn("scenes", migrations.POSTGRES_MIGRATION_STEPS[27][1])
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[28]), 2)
        self.assertIn("inbox_items", migrations.POSTGRES_MIGRATION_STEPS[28][0])
        embeddings = next(
            item
            for item in migrations.STEPS
            if item.name == "tenant and model keyed embeddings"
        )
        self.assertEqual(embeddings.version, 25)
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[25]), 5)
        self.assertIn(
            "tenant_id", migrations.POSTGRES_MIGRATION_STEPS[25][0]
        )
        self.assertIn(
            "relationship_events",
            migrations.POSTGRES_MIGRATION_STEPS[33][-1],
        )
        # #47: the audit chain is written by both dialects.
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[35]), 2)
        self.assertIn(
            "audit_ledger",
            migrations.POSTGRES_MIGRATION_STEPS[35][0],
        )
        # #27: the exemplar table came with its own tenant arm.
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[36]), 2)
        self.assertIn(
            "voice_exemplars", migrations.POSTGRES_MIGRATION_STEPS[36][0]
        )
        leases = next(
            item for item in migrations.STEPS if item.name == "named leases"
        )
        self.assertEqual(leases.version, 23)
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[23]), 1)
        self.assertIn(
            "leases", migrations.POSTGRES_MIGRATION_STEPS[23][0]
        )
        shares = next(
            item for item in migrations.STEPS if item.name == "memory shares"
        )
        self.assertEqual(shares.version, 20)
        outbox = next(
            item for item in migrations.STEPS if item.name == "outbox tenant indexes"
        )
        self.assertEqual(outbox.version, 21)
        self.assertEqual(
            len(migrations.POSTGRES_MIGRATION_STEPS[outbox.version]),
            len(outbox.statements[0].split(";")) - 1,
            "v21 must run the same two statements on both dialects",
        )
        expiry = next(
            item for item in migrations.STEPS if item.name == "api key expiry"
        )
        self.assertEqual(expiry.version, 22)
        self.assertEqual(len(migrations.POSTGRES_MIGRATION_STEPS[22]), 1)
        self.assertIn(
            "api_keys ADD COLUMN", migrations.POSTGRES_MIGRATION_STEPS[22][0]
        )
        lore = next(item for item in migrations.STEPS if item.name == "lore entries")
        self.assertEqual(lore.version, 18)
        sqlite_parts = [
            part.strip() for part in step.statements[0].split(";") if part.strip()
        ]
        postgres_parts = list(migrations.POSTGRES_MIGRATION_STEPS[step.version])
        # The two dialects may differ in exactly three documented ways - ``ADD
        # COLUMN IF NOT EXISTS`` (SQLite has no such form), the JSON path
        # (``json_extract`` vs ``meta::jsonb``) and each dialect's own way of
        # measuring a stored JSON array (``json_array_length`` vs
        # ``jsonb_array_length`` behind a validity guard, since Postgres casts
        # where SQLite validates) - but never in how many statements run or
        # which column each one touches, because a dropped statement is a
        # silently half-migrated table.
        self.assertEqual(len(postgres_parts), len(sqlite_parts))
        for sqlite_sql, postgres_sql in zip(sqlite_parts, postgres_parts):
            if sqlite_sql.startswith("ALTER TABLE"):
                self.assertTrue(postgres_sql.startswith("ALTER TABLE"))
                self.assertIn("IF NOT EXISTS", postgres_sql)
                pattern = r"ALTER TABLE (\w+) ADD COLUMN (?:IF NOT EXISTS )?(\w+)"
                self.assertEqual(
                    re.match(pattern, sqlite_sql).groups(),
                    re.match(pattern, postgres_sql).groups(),
                    "same table, same column, in the same order",
                )
            elif sqlite_sql.startswith("UPDATE") and "json_extract" in sqlite_sql:
                self.assertIn("jsonb", postgres_sql)
            elif sqlite_sql.startswith("UPDATE memory_embeddings SET embedding_dim"):
                self.assertIn("jsonb_array_length(vector::jsonb)", postgres_sql)
                self.assertIn("json_array_length(vector)", sqlite_sql)
            elif sqlite_sql.startswith("UPDATE"):
                self.assertEqual(sqlite_sql, postgres_sql)
            else:
                self.assertEqual(sqlite_sql, postgres_sql)

    def test_replaying_the_step_twice_leaves_one_table_and_one_index(self):
        step = next(
            item for item in migrations.STEPS if item.name == "lore entries"
        )
        conn, adapter = self._connection()
        step.up(adapter)
        step.up(adapter)

        found = conn.execute(
            "SELECT name FROM sqlite_master WHERE name IN "
            "('lore_entries', 'idx_lore_entries_character') ORDER BY name"
        ).fetchall()
        self.assertEqual(
            [row[0] for row in found], ["idx_lore_entries_character", "lore_entries"]
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(lore_entries)")}
        self.assertEqual(columns, {
            "id", "character_id", "keys_json", "secondary_keys_json", "content",
            "priority", "position", "recursive", "enabled", "embedding_json",
            "ordinal", "created_at",
        })

    def test_postgres_inherits_both_bodies_and_the_order_clause(self):
        # The third adapter in the contract, proven without a live DSN: Postgres
        # runs the SQLite bodies, and the DSN-gated PostgresRepositoryTests in
        # test_postgres runs the same contract against a real database.
        self.assertIs(
            PostgresRepository.save_lore_entries, SqliteRepository.save_lore_entries
        )
        self.assertIs(
            PostgresRepository.list_lore_entries, SqliteRepository.list_lore_entries
        )
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        seen = []
        repo._connection.set_trace_callback(seen.append)
        repo.save_lore_entries("lar_sql", [{"content": "x"}])
        repo.list_lore_entries("lar_sql")
        selects = [sql for sql in seen if "FROM lore_entries" in sql]
        self.assertTrue(selects)
        self.assertIn("ORDER BY priority DESC, ordinal ASC, id ASC", selects[-1])

class LexicalBackendMigrationTests(unittest.TestCase):
    """#882: v42 upgrades a v41 store and keeps ``lares db check`` clean."""

    def _downgrade_to_v41(self, path):
        connection = sqlite3.connect(path)
        try:
            for trigger in migrations._V42_FTS_TRIGGER_NAMES:
                connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
            connection.execute("DROP TABLE IF EXISTS memory_fts")
            connection.execute(
                "DELETE FROM schema_migrations WHERE version = 42"
            )
            connection.commit()
        finally:
            connection.close()

    def test_v41_database_migrates_and_backfills_the_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo = SqliteRepository(path)
            repo.save_character({
                "id": "chr_v42", "name": "V42",
                "card": {"name": "V42"}, "created_at": 1.0,
                "tenant_id": "acme",
            })
            repo.save_memory(new_memory(
                "fact", "lantern kept", id="mem_v42_active",
                meta={"character_id": "chr_v42"},
            ))
            repo.save_memory(new_memory(
                "fact", "lantern gone", id="mem_v42_gone",
                status="tombstoned", meta={"character_id": "chr_v42"},
            ))
            repo.close()
            self._downgrade_to_v41(path)

            reopened = SqliteRepository(path)
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.schema_version(), 42)
            self.assertEqual(reopened.pending_migrations(), [])
            self.assertEqual(
                [
                    row["memory_id"]
                    for row in reopened.lexical_search("acme", "lantern")
                ],
                ["mem_v42_active"],
            )
            self.assertEqual(
                reopened._fetchone(
                    "SELECT COUNT(*) AS n FROM memory_fts"
                )["n"],
                1,
            )
            status = reopened.schema_status()
            self.assertEqual(status["schema_version"], 42)
            self.assertEqual(status["pending_steps"], 0)
            self.assertEqual(
                {row["checksum"] for row in status["migrations"]}, {"ok"}
            )

    def test_db_check_reports_the_v42_store_clean(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            SqliteRepository(path).close()
            buffer = io.StringIO()
            with mock.patch.dict(
                os.environ,
                {"LARES_DATABASE_URL": "sqlite:///" + path},
                clear=False,
            ), contextlib.redirect_stdout(buffer):
                self.assertEqual(cli.main(["db", "check"]), 0)
            report = buffer.getvalue()
            self.assertIn("'schema_version': 42", report)
            self.assertIn("'latest_version': 42", report)
            self.assertIn("'pending_steps': 0", report)
            self.assertIn("'checksum': 'ok'", report)


class LexicalBackendWiringTests(unittest.TestCase):
    """#882: LARES_LEXICAL_BACKEND selects the repository lexical leg."""

    def test_resolver_defaults_to_python_and_refuses_unknown(self):
        self.assertEqual(resolve_lexical_backend(None), "python")
        self.assertEqual(resolve_lexical_backend(""), "python")
        self.assertEqual(resolve_lexical_backend("python"), "python")
        self.assertEqual(resolve_lexical_backend(" FTS "), "fts")
        with self.assertRaises(ValueError):
            resolve_lexical_backend("sqlite")

    def test_app_refuses_an_unknown_lexical_backend(self):
        from lares.app import App

        with mock.patch.dict(
            os.environ, {"LARES_LEXICAL_BACKEND": "bogus"}, clear=False
        ):
            with self.assertRaises(ValueError):
                App()

    def _run_retrieve(self, backend):
        from lares.app import App

        with mock.patch.dict(
            os.environ, {"LARES_LEXICAL_BACKEND": backend}, clear=False
        ):
            app = App(repository=SqliteRepository(":memory:"))
        self.addCleanup(app.repo.close)
        character = app.create_character({
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
            "canon": [],
        })
        fillers = ("cedar", "stone", "river", "ember", "willow", "maple")
        for index in range(12):
            tf = index + 1
            terms = ["lantern"] * tf
            terms += [
                fillers[(index + offset) % len(fillers)]
                for offset in range(12 - tf)
            ]
            app.repo.save_memory(new_memory(
                "fact", " ".join(terms), id="mem_app_%02d" % index,
                created_at=1000.0,
                meta={
                    "character_id": character["id"],
                    "scope": "character",
                    "scope_id": character["id"],
                    "branch_id": "main",
                },
            ))
        calls = []
        original = app.repo.lexical_search

        def counted(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        app.repo.lexical_search = counted
        payload = app.retrieve({
            "character_id": character["id"],
            "query": "lantern",
            "top_k": 5,
        })
        return [item["id"] for item in payload["items"]], calls

    def test_fts_backend_keeps_the_fused_top_k_and_uses_the_index(self):
        python_ids, python_calls = self._run_retrieve("python")
        fts_ids, fts_calls = self._run_retrieve("fts")
        self.assertEqual(python_ids, fts_ids)
        self.assertEqual(python_calls, [])
        self.assertTrue(fts_calls)
