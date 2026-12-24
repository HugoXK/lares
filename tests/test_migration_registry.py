"""#232: one ordered registry drives both migration ladders."""

import os
import re
import sqlite3
import tempfile
import unittest
from unittest import mock

from lares import migrations
from lares.memory import Memory
from lares.migrations import (
    SCHEMA_VERSION,
    STEPS,
    SqliteMigrationConnection,
    pending_migrations,
    validate_steps,
)
from lares.postgres import POSTGRES_MIGRATION_STEPS, POSTGRES_SCHEMA
from lares.repository import MIGRATION_STEPS, SqliteRepository, migration_checksum

# #224 hashes the SQL each step executes into ``schema_migrations``. Moving the
# constants into the registry must not change a single byte, so the digests are
# pinned here by value: a reworded statement fails this test before it can show
# up as drift on every existing database.
PINNED_DIGESTS = {
    1: "43252364a9baae208c51894bd76c536120d9f483b365c37e78b004e89f11b56f",
    2: "fa0358f6fdbfd94d50b0cc4265b1c69f23e397c6e9089c9938b25a7132f827a1",
    3: "e3ad1861c214f1384cf8332e3ac572f44c45440d98a5f50d958155ce41824fb5",
    4: "406f0a28e2c2a80e0d44cfd31d7d17051bfadcb62fd58a9340d19ac28ade2d65",
    5: "89b50f775b653ed1f6fd1d8d019d8c0f8b685f6e1e44e49bab82833581fa3a8a",
    6: "bf0b0cc4beeb12f4919ecd0b554e300a33e0fea62fcdd34db59da2c27320b3ce",
    7: "1cb01bf2fe0fcf8cd64d830849070250a6085a2932cf5890c74eb46a4deda605",
    8: "c4ec1b9b9f148433d9188e919759b5ed94f92af7039d022d36450593a697d5e0",
    9: "28f55ad72d513b1e70be78f2710e921ea5823792d044ba1961aa6ee2b26affe0",
    10: "2646a60114be1f5771b66476ae6781d6cb2fedf4c7ed5696c84dba0422cadc9b",
    11: "eb4b14031207bf20fb951f14132e4a9040e24ac2f3bb9351a2e1aa6e48fd8baa",
    12: "25ee39688a991a729f45552fda82b7f50dfc78ba2bf86b1512c5e482722a571f",
    13: "0f566af2e853be92f9e0da08a2d2167a5a5f8d27c9a687c67b83a055f8f7e542",
    14: "c80f28143aeaa70fffa71ce6ce1757a8c262ec0cfbf274cc101530b27e3d4cb5",
    15: "56754ebc64e2233804efbe356f48e10909dea949024ab5f9de2294604feadedb",
    16: "d2754794fd813b4390276df830b59db995009a9596aa8703ded0141a9640a37c",
    17: "1dba9b1b3203666418c650a5170d6d7ce13c72a3df9896770e669ef43fa24aee",
    18: "75c3a68e15ea724d30696f9e5652ee11062a63fd1ba8c745d002ba4a71f943c1",
    19: "07d9c412edc18e8bab96e91ad0175981a16d17bf463ddd5c5bc5862f0975e69f",
    20: "67c1a2397fc46d069a887394b3f8b792c06040d09a27fbf138a0d173ae067f30",
    21: "66d714440f096f580e394f5fdbde77e6c486519303adc66593e194094ae50923",
    22: "900bd529e3350afbe242a9873465827d98a491ea60b609609eaa33cc2ea3925f",
    23: "60901e8c79232f41f6fc86b9801fd851368e5243994f5d48520e11dc9c3a4beb",
    24: "d158cf962646cf3ad1949327e8c6c80c0707f9319d2619cd4a4f1847b1dd4cc5",
    25: "470b2c7387a167b437842b81558f411cf4b1a9d4b556b66e8b9c6a01b52d0570",
    26: "cf9e262982530d50daeb5209b8944cd6e5e8eaa37896f237b59d3c5801b04a17",
    27: "362190b1451243bcf6c71c8560244bbe5c3d392fc1317c138dceee4406c17ac9",
    28: "dc37bc77afe9752490f8f90a79d9e281a9856295279af1b87ca9e15810710ea6",
    29: "6494fc54ab8f8ad5fc0a25c1b51da79619e02ba50027bdff9d5dd4bed753e93f",
    30: "ade4944eecdaf50f8a942979516344f18d373521ef831d3749cab11044296879",
    31: "edaac9fa5ff697dda3b0669c9ea29fc714fcea5db4e7c5ee46d8032f803053aa",
    32: "6146b277bec84904f21f888cd0beffd0096a202189eaf392eb94ed94aa363e9f",
    33: "adeb44bfdca5b480ad7abe82852d3e79ea3f7964ce01828caa67a1ec7f3f8869",
    34: "554247024aee9555e3f65e2f83b62dd2c3b6f2ccc22abc959deb0eb27b5d5cb2",
    35: "a8eb0f651c8268599189964aa60788ab99e71804389e4f92d1084319852793e1",
    36: "fc5f8ff8db0e49e9c853467e9a99dfa07941acea49e4a210b8b52012b24b5040",
    37: "e164dacf38d93617bd853bef783d1d836fe86ec918b64ce60c9368ef2442bc1a",
    38: "4308ede79826c53ded9ac3c28241eb0a72a01736885e3a5dc08f06d0f01e2265",
    39: "71518b957d1e2697b948c600c9978ef625ad4150fdad84ac69c13534751b73ab",
    40: "367c87ba8624a40bf889a4d2d61ab926a0518fe22bd34aa6b64fdad468d1ef9a",
    41: "c48ab26b1d3c3b34c2aae83f216531358e709a6a110589747dd3a1420b4c56e7",
    42: "247f8034e6ebf31f5f7fc408b47b649fe3dc7f4e85d4ae242a21fb1951f99d0f",
}

# The Postgres ladder is not a textual clone: v1 has no counterpart, so a step
# only runs there when it carries its own text. Pinned for the same reason as
# the SQLite digests, against the pre-#232 adapter.
PINNED_POSTGRES_DIGESTS = {
    2: "7d40e6cd73c2fda9ed2b5dda0c9a568cfbabf6fedeab85931ff4221d815d9e05",
    3: "f585087c0cd6445c4ea85c3198ac5e6ad714ec45fed79fd619a802187812f81f",
    4: "53c2e46cb7cc80138d2cba182cd1845d7a1ca480734e86abb8b07cd81fcd80f5",
    5: "60c45caf7d5a43c1a5aa64537c57a9484a14f89ce20c644529bdefeff57f8bd3",
    6: "9c0416375e6603bc0c1465c19509ed86caf5e5974a26ddee13edec3459087458",
    7: "89bcb3f98caeb0c66ef41b3dc6aedd818957056b7039c18ac94d1ec64e9d32f3",
    8: "a2060702faa34c535f9f2f08fdccf55a17fe0fdf0573c094cacc496afb99e2a6",
    9: "2133797d3ae74b1fc77117f1487e47801e8e2d3c007c5923a8bbeb061b98e732",
    10: "6bd6cdb5cf8555acfbc77ff649ac48b026922350206694d96a1fa9ad08748b00",
    11: "39d3e95ecfd9c243dd4a6fd0f68e03e837855b64ec22ec3709dd4281707e9e64",
    12: "68c8e698376753849838e7c9c8ee93361feacaa2096156bfbd72b96769a16266",
    13: "6796d19b22dfe0226f1c97e9505326aa84923fa4323f96c18cc5ce69402fba2b",
    14: "88f6df264b1c61b9f1e7dc7d44ffcdcdb9b2570e891c3b2da3c51f0c0ae48395",
    15: "9eceda4e9ac8cf62321dd41fbcc7f4af6669c5c4955777f043f5a36eda5f299d",
    16: "658e39af8ef1d19cfa62465c83a0aa124b3252a6a64d1536b8bd6b835a3468eb",
    17: "2fe124adefb613110d72b085911ea917dc983709e968dcd0624b1a33a5355d18",
    18: "16e389576bf4359e80d4bfb33ccc9634df60e214d4125db6292da507cc26cc55",
    19: "17a1b433d39da3f7695558709505f52ae6b15f23bae0d16a87b96098dd7c2382",
    20: "3d94bb7446d18d95b4f00a9e2a716118a3292ed316842974b34fa1e77679bb3e",
    21: "81541d490f4b5e3159fbb6cbee6b0ef3b12de2cd5ec3decde5b181b5607e89b1",
    22: "04577b3cacdd8ab1c0143e9b0a41528185b8a33f16273940314b1d87d7a39d70",
    23: "a35bed33a9b313857fe0502be746f0fc130e4332596f7f6db81b8c910bbe8bf1",
    24: "d158cf962646cf3ad1949327e8c6c80c0707f9319d2619cd4a4f1847b1dd4cc5",
    25: "e8751d9dd34dde339cc0aaea47bfa9a0ba8e4b490989c21dc3d1fbb880d4aa88",
    26: "40850ece40800a873ea9c68b5dd416708eb7ce228cc2ff8856545239f9fc5051",
    27: "f4c8da23269cc7f22bf0f4d0a13c7cd4c4d5eebb59268bd6bec90a7acadd9c15",
    28: "81eeca519f84308aa3285de82fa7c631f93511cde88a2a04a6d62c6d8c4a9d6e",
    29: "f21a4ecdd33495fb9dcf758019d9fe87db8d5798b9392d17a9f9c145aaacc387",
    30: "afd56a5770456586fbff00bc470defa9280a3651ec91d0d26cf18994c78e8f40",
    31: "178d0bf2a594dcb439b0be74d6d4965d0e7285e8869bd3cefb953171b5d439d7",
    32: "96fd4d8028079e3b2cd53c1b061bc77936d2d22a381a20c1906519edc64a710e",
    33: "19a41736871e1ac97ee56beeceb838890289dd9875ba3bef68eaa70b9f2de075",
    34: "4075f6142ccd2ecd6b4cc69b3a77aee22d48e94b163da42c4726e8e9c77fbf6e",
    35: "9b690a65eafdc17e50bc27ea54994dea8e93e3be66a50a955afb6ab8f99e3a68",
    36: "79a9f9b4226008f7a856adf1d1f5a0dfed6313dfa461ec48d38382d204705eb3",
    37: "a1bfb8704176e4d1910826545c865ff7010d46eacaf8fee64b98b3995c6425b7",
    38: "51ec98bc4c5d37c9d314865a4e3c7b0659c21aa674f0fe8c3bdabc501fb67d70",
    39: "78b791a4e43b858d7f1effe67dbf212a5f8e120ae87c8059d04de14414bdd762",
    40: "12b904b7bb233fcd27eca2dbbbfe4256cbc8b67bb4f18b41325cd5972e7ba452",
    41: "b43b42849320b70dd50b1f293100dfce3ddd346331a36089211249f3fe96395b",
    42: "27959fb5cd55933dfa668c0fec4898fff9be55bec21f59f44188b7926ffae208",
}


class RegistryShapeTests(unittest.TestCase):
    def test_versions_are_contiguous_and_named(self):
        self.assertEqual([step.version for step in STEPS], list(range(1, SCHEMA_VERSION + 1)))
        self.assertTrue(all(step.name.strip() for step in STEPS))
        self.assertEqual(len({step.name for step in STEPS}), len(STEPS))

    def test_steps_accessor_returns_and_revalidates_the_registry(self):
        self.assertEqual(migrations.steps(), STEPS)
        validate_steps(migrations.steps())

    def test_maps_are_derived_from_the_registry(self):
        self.assertEqual(
            MIGRATION_STEPS,
            {step.version: step.statements for step in STEPS},
        )
        self.assertEqual(
            migrations.MIGRATION_NAMES,
            {step.version: step.name for step in STEPS},
        )
        self.assertEqual(
            POSTGRES_MIGRATION_STEPS,
            {
                step.version: step.postgres_statements
                for step in STEPS
                if step.postgres_statements
            },
        )

    def test_steps_keep_the_frozen_sql_digests(self):
        self.assertEqual(
            {
                step.version: migration_checksum(step.statements)
                for step in STEPS
            },
            PINNED_DIGESTS,
        )

    def test_postgres_steps_keep_the_frozen_sql_digests(self):
        self.assertEqual(
            {
                step.version: migration_checksum(step.postgres_statements)
                for step in STEPS
                if step.postgres_statements
            },
            PINNED_POSTGRES_DIGESTS,
        )

    def test_postgres_ladder_skips_the_sqlite_only_steps(self):
        self.assertEqual(
            [step.version for step in STEPS if step.postgres_statements],
            [
                2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
                39, 40, 41, 42,
            ],
            "v1 (core schema) has no Postgres step",
        )

    def test_pending_comes_from_the_registry(self):
        self.assertEqual(
            pending_migrations(range(1, 9)),
            [
                {"version": 9, "name": "rate limit buckets and concurrency leases"},
                {"version": 10, "name": "idempotency reservation lifecycle"},
                {"version": 11, "name": "proactive preferences"},
                {"version": 12, "name": "memory patterns"},
                {"version": 13, "name": "scoped api keys"},
                {"version": 14, "name": "webhook endpoints and deliveries"},
                {"version": 15, "name": "memory timeline, write decisions, episodes"},
                {"version": 16, "name": "job priority and dead letters"},
                {"version": 17, "name": "queue tenant deficits"},
                {"version": 18, "name": "lore entries"},
                {"version": 19, "name": "memory scope, trust and embedding identity"},
                {"version": 20, "name": "memory shares"},
                {"version": 21, "name": "outbox tenant indexes"},
                {"version": 22, "name": "api key expiry"},
                {"version": 23, "name": "named leases"},
                {"version": 24, "name": "feature flag overrides"},
                {"version": 25, "name": "tenant and model keyed embeddings"},
                {"version": 26, "name": "proactive delivery ledger"},
                {"version": 27, "name": "multi-character scenes"},
                {"version": 28, "name": "proactive inbox items"},
                {"version": 29, "name": "memory write approvals"},
                {"version": 30, "name": "proactive decision and outcome ledger"},
                {"version": 31, "name": "immutable persona versions and conversation pinning"},
                {"version": 32, "name": "world facts and character knowledge"},
                {"version": 33, "name": "relationship state and append-only events"},
                {"version": 34, "name": "replayable turn records"},
                {"version": 35, "name": "audit ledger"},
                {"version": 36, "name": "voice exemplars"},
                {"version": 37, "name": "media quarantine store"},
                {"version": 38, "name": "media review chain"},
                {"version": 39, "name": "persona experiments and exposure ledger"},
                {"version": 40, "name": "scene cast"},
                {"version": 41, "name": "cascading turn traces"},
                {"version": 42, "name": "lexical memory search backend"},
            ],
        )
        self.assertEqual(pending_migrations(()), [
            {"version": step.version, "name": step.name} for step in STEPS
        ])
        self.assertEqual(pending_migrations(list(range(1, SCHEMA_VERSION + 1))), [])

    def test_pending_can_be_narrowed_to_one_adapter_ladder(self):
        self.assertEqual(
            [item["version"] for item in pending_migrations((), [2, 7, 9])],
            [2, 7, 9],
        )
        self.assertEqual(
            [item["version"] for item in pending_migrations(range(1, 14), [2, 7, 9])],
            [],
        )

    def test_a_short_registry_is_refused(self):
        # Acceptance 4: patching ``STEPS`` after import must still be caught by
        # the accessor both adapters use.
        broken = (STEPS[0], STEPS[1], STEPS[3])  # 1, 2, 4
        with mock.patch.object(migrations, "STEPS", broken):
            with self.assertRaises(RuntimeError):
                migrations.steps()
            with self.assertRaises(RuntimeError):
                pending_migrations(())
            with self.assertRaises(RuntimeError):
                validate_steps(broken)

    def test_a_registry_missing_its_last_step_is_refused(self):
        # The likeliest hand edit is deleting the last step, and ``1..len``
        # cannot see it: the truncated list validates against its own length,
        # migrates to 8 and never builds the v9 tables. The registry is pinned
        # to ``SCHEMA_VERSION`` instead, so the ladder refuses before one
        # statement runs (#232 pin 5).
        self.assertEqual(SCHEMA_VERSION, STEPS[-1].version)
        truncated = STEPS[:-1]
        self.assertEqual(
            [step.version for step in truncated], list(range(1, SCHEMA_VERSION))
        )
        with mock.patch.object(migrations, "STEPS", truncated):
            with self.assertRaises(RuntimeError):
                migrations.steps()
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "truncated.db")
                with self.assertRaises(RuntimeError):
                    SqliteRepository(path)
                if os.path.exists(path):
                    connection = sqlite3.connect(path)
                    self.addCleanup(connection.close)
                    self.assertEqual(
                        connection.execute(
                            "SELECT count(*) FROM sqlite_master"
                        ).fetchone()[0],
                        0,
                    )

    def test_duplicate_and_unordered_registries_are_refused(self):
        with self.assertRaises(RuntimeError):
            validate_steps((STEPS[0], STEPS[1], STEPS[1]))
        with self.assertRaises(RuntimeError):
            validate_steps((STEPS[1], STEPS[0]))


class MemoryTrustStepTests(unittest.TestCase):
    """#403: the scope/trust columns are a one-time derivation of ``meta``.

    The backfill is the interesting half. Undoing step 19 on a live database with
    a row in it is the only way to see it run: the ladder re-applies the step and
    the row that was written while the columns did not exist has to come out with
    the values its ``meta`` already implied.
    """

    NEW_COLUMNS = (
        ("memories", "scope"),
        ("memories", "scope_id"),
        ("memories", "source_trust"),
        ("memories", "provenance_ref"),
        ("memory_embeddings", "embedding_dim"),
        ("memory_embeddings", "index_version"),
    )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "trust.db")

    def _undo_step_19(self) -> None:
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        repo._connection.execute(
            "DROP INDEX IF EXISTS idx_memories_scope"
        )
        repo._connection.execute("DROP INDEX IF EXISTS idx_memories_trust")
        for table, column in self.NEW_COLUMNS:
            repo._connection.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        # Undo back to the state before *any* later step, not just 19: the
        # ladder resumes from MAX(version), so leaving a higher record behind
        # would skip the replay this helper exists to set up.
        repo._connection.execute("DELETE FROM schema_migrations WHERE version >= 19")
        repo._connection.commit()
        repo.close()
        self.addCleanup(lambda: None)

    # Each row is a shape ``memory_scope`` resolves differently, including the
    # two the first version of this migration got wrong: a declared scope with
    # case or padding (``memory_scope`` strips and lowercases) and a declared
    # ``character`` that also carries world provenance (a declared scope wins).
    CORPUS = (
        ({"scope": "World"}, "world"),
        ({"scope": " world "}, "world"),
        ({"scope": "character", "world_id": "w1"}, "character"),
        ({"conversation_id": "c1", "world_id": "w1"}, "conversation"),
        ({"scope": "nope", "conversation_id": "c1"}, "conversation"),
        ({"scope": "nope"}, "character"),
        ({"world_id": "w2"}, "world"),
        ({"scope": "user_profile", "user_id": "u1"}, "user_profile"),
        ({}, "character"),
        ({"scope": "conversation", "scope_id": "c2", "conversation_id": "c9"}, "conversation"),
        # The ``ELSE character_id`` arm: a relic that names its character in
        # ``meta`` but has no explicit scope_id must get that id, not ''.
        ({"character_id": "ch1"}, "character"),
        # The shapes a review measured the first SQL backfill getting wrong
        # (#423): ``str.strip()`` removes more than SQL ``trim()``, ``''`` is
        # absent to ``or`` but present to ``COALESCE``, and Python truthiness
        # rejects the ids SQL's ``<> ''`` accepts.
        ({"scope": "world\n"}, "world"),
        ({"scope": "\tworld"}, "world"),
        ({"scope": " character "}, "character"),
        ({"scope": "world", "world_id": ""}, "world"),
        ({"conversation_id": 0}, "character"),
        ({"conversation_id": []}, "character"),
        ({"world_id": 0}, "character"),
        ({"world_id": False}, "character"),
        ({"conversation_id": 0, "world_id": "w1"}, "world"),
        ({"character_id": 0}, "character"),
        ({"scope_id": 0, "conversation_id": "c1"}, "conversation"),
        ({"scope": "World\r\n"}, "world"),
    )

    def test_the_backfill_agrees_with_memory_scope(self):
        """Frozen columns must equal the derivation they replace, for good.

        The column exists because a derivation cannot be indexed or made
        ``NOT NULL``; it does not exist to disagree with one. A backfill runs
        once, so any divergence here is permanent, which is why the corpus is
        compared against ``memory_scope`` itself rather than against a second
        hand-written table of expectations.
        """

        from lares.memory import Memory, memory_scope, memory_scope_id

        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        for index, (meta, _) in enumerate(self.CORPUS):
            repo.save_memory(
                Memory(id=f"mem_{index}", kind="fact", text=f"row {index}", meta=dict(meta))
            )
        repo.close()
        self._undo_step_19()
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        # A row written *after* the ladder reaches 19 goes through the new-write
        # path, so it is the reference the migrated row has to match; comparing
        # the two is what makes "a migrated row is indistinguishable from a
        # fresh one" testable rather than a claim in a comment.
        for index, (meta, _) in enumerate(self.CORPUS):
            repo.save_memory(
                Memory(id=f"fresh_{index}", kind="fact", text=f"fresh {index}",
                       meta=dict(meta))
            )

        for index, (meta, expected) in enumerate(self.CORPUS):
            row = repo._connection.execute(
                "SELECT scope, scope_id, source_trust, character_id, provenance_ref "
                "FROM memories WHERE id = ?",
                (f"mem_{index}",),
            ).fetchone()
            fresh = repo._connection.execute(
                "SELECT scope, scope_id, source_trust, provenance_ref "
                "FROM memories WHERE id = ?",
                (f"fresh_{index}",),
            ).fetchone()
            self.assertEqual(tuple(row[:3]), tuple(fresh[:3]), meta)
            self.assertEqual(row[4], fresh[3], meta)
            record = Memory(
                id=f"mem_{index}", kind="fact", text="x", meta=dict(meta)
            )
            self.assertEqual(row[0], expected, meta)
            self.assertEqual(row[0], memory_scope(record), meta)
            self.assertEqual(
                row[1], memory_scope_id(record) or "", meta
            )

    def test_the_backfill_measures_a_vector_instead_of_assuming_one(self):
        """A stored vector's dimension is its length, or nothing at all.

        ``json_array_length`` in SQL and ``len()`` in Python agree on the happy
        path; they differ on a JSON value that is not an array, where SQL froze
        ``0`` and the reader would have treated it as a real dimension (#423).
        """

        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        vectors = {
            "vec_two": "[0.1, 0.2]",
            "vec_object": '{"a": 1}',
            "vec_broken": "not json",
        }
        for memory_id, vector in vectors.items():
            repo._connection.execute(
                "INSERT OR REPLACE INTO memory_embeddings "
                "(memory_id, model, vector, updated_at) VALUES (?, ?, ?, ?)",
                (memory_id, "m1", vector, 0.0),
            )
        repo._connection.commit()
        self._undo_step_19()
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        measured = {
            row[0]: (row[1], row[2])
            for row in repo._connection.execute(
                "SELECT memory_id, embedding_dim, index_version FROM memory_embeddings"
            )
        }
        self.assertEqual(measured["vec_two"], (2, "json"))
        self.assertIsNone(measured["vec_object"][0])
        self.assertIsNone(measured["vec_broken"][0])

    def test_a_relic_written_after_the_migration_carries_its_derivation(self):
        """The columns are written, not left to their defaults.

        B1 of the review at 7d9600e: every insert path named a fixed column list
        without the four new columns, so a post-v19 row took the defaults
        (``character``/``''``/``extracted``/NULL) whatever its ``meta`` said and
        was indistinguishable from a migrated row. The row a caller writes now
        has to equal the derivation the readers still use.
        """

        from lares.memory import Memory, memory_scope, memory_scope_id

        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        memory = Memory(
            id="mem_new",
            kind="fact",
            text="a relic written today",
            meta={
                "conversation_id": "c1",
                "source_trust": "imported",
                "provenance_ref": "chat:c1:2",
            },
        )
        repo.save_memory(memory)
        row = repo._connection.execute(
            "SELECT scope, scope_id, source_trust, provenance_ref FROM memories "
            "WHERE id = ?",
            ("mem_new",),
        ).fetchone()
        self.assertEqual(row[0], memory_scope(memory))
        self.assertEqual(row[1], memory_scope_id(memory) or "")
        self.assertEqual(row[2], "imported")
        self.assertEqual(row[3], "chat:c1:2")

    def test_an_embedding_written_after_the_migration_carries_its_identity(self):
        from lares.memory import Memory

        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        repo.save_memory(Memory(id="mem_vec", kind="fact", text="vector"))
        repo.save_embedding("mem_vec", "hash-256", [0.1, 0.2, 0.3])
        row = repo._connection.execute(
            "SELECT embedding_dim, index_version FROM memory_embeddings "
            "WHERE memory_id = ?",
            ("mem_vec",),
        ).fetchone()
        self.assertEqual(row[0], 3)
        self.assertEqual(row[1], "json")

    def test_the_backfill_fills_the_embedding_dimension(self):
        """An old vector's length is its dimension; the backfill must say so."""

        from lares.memory import Memory

        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        repo.save_memory(Memory(id="mem_old", kind="fact", text="old vector"))
        repo.save_embedding("mem_old", "hash-256", [0.5] * 7)
        repo.close()
        self._undo_step_19()
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        row = repo._connection.execute(
            "SELECT embedding_dim, index_version FROM memory_embeddings "
            "WHERE memory_id = ?",
            ("mem_old",),
        ).fetchone()
        self.assertEqual(row[0], 7)
        self.assertEqual(row[1], "json")

    def test_step_19_can_be_replayed(self):
        """A database whose recorded version lags its schema must not die.

        SQLite has no ``ADD COLUMN IF NOT EXISTS``, so the step guards each
        ``ALTER`` on ``PRAGMA table_info``; without that, replaying 19 over a
        schema that already has the columns raises "duplicate column name".
        """

        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        step = next(item for item in migrations.STEPS if item.version == 19)
        adapter = SqliteMigrationConnection(
            repo._connection.execute, repo._exec_script
        )
        step.up(adapter)
        step.up(adapter)
        columns = {
            row[1] for row in repo._connection.execute("PRAGMA table_info(memories)")
        }
        self.assertLessEqual(
            {"scope", "scope_id", "source_trust", "provenance_ref"}, columns
        )

    def test_baseline_adds_the_conversation_column_before_indexing_it(self):
        """#29: ``POSTGRES_SCHEMA`` replays on every open, before ``_migrate``.

        A database that predates the column would die inside ``__init__``:
        Postgres resolves an index's columns before it consults ``IF NOT
        EXISTS``, so the add has to be ordered ahead of the index.
        """

        statements = [" ".join(sql.split()) for sql in POSTGRES_SCHEMA]
        alter = next(
            i
            for i, sql in enumerate(statements)
            if sql.startswith("ALTER TABLE relationship_events")
        )
        index = next(
            i
            for i, sql in enumerate(statements)
            if "idx_relationship_events_turn" in sql
        )
        self.assertLess(alter, index)

    def test_step_33_upgrades_a_legacy_relationship_event_table(self):
        """A deployed database predates the conversation-scoped replay key.

        The step's ``CREATE TABLE IF NOT EXISTS`` is a no-op on the old table,
        so without the guarded ``ALTER TABLE`` the four-column index would name
        a column that does not exist and the upgrade would abort (#29).
        """

        conn = sqlite3.connect(self.path)
        self.addCleanup(conn.close)
        conn.executescript(
            "CREATE TABLE relationships (character_id TEXT NOT NULL, "
            "user_id TEXT NOT NULL, affinity DOUBLE PRECISION NOT NULL, "
            "level INTEGER NOT NULL, interactions INTEGER NOT NULL, "
            "last_interaction_at DOUBLE PRECISION, "
            "PRIMARY KEY (character_id, user_id));"
            "CREATE TABLE relationship_events (id TEXT PRIMARY KEY, "
            "character_id TEXT NOT NULL, user_id TEXT NOT NULL, "
            "type TEXT NOT NULL, delta_json TEXT NOT NULL, "
            "source_turn INTEGER NOT NULL, created_at REAL NOT NULL);"
            "CREATE UNIQUE INDEX idx_relationship_events_turn "
            "ON relationship_events(character_id, user_id, source_turn);"
        )
        step = next(item for item in migrations.STEPS if item.version == 33)
        adapter = SqliteMigrationConnection(conn.execute, conn.executescript)
        step.up(adapter)
        step.up(adapter)
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(relationship_events)")
        }
        self.assertIn("conversation_id", columns)
        self.assertEqual(
            [row[2] for row in conn.execute(
                "PRAGMA index_info(idx_relationship_events_turn)"
            )],
            ["character_id", "user_id", "conversation_id", "source_turn"],
        )
        insert = (
            "INSERT INTO relationship_events (id, character_id, user_id, type, "
            "delta_json, source_turn, conversation_id, created_at) "
            "VALUES (?, 'c1', 'u1', ?, '{}', 3, ?, 1.0)"
        )
        conn.execute(insert, ("ev_a", "promise_kept", "conv-a"))
        conn.execute(insert, ("ev_b", "conflict", "conv-b"))

    def test_columns_exist_and_the_backfill_derives_them_from_meta(self):
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        repo.save_memory(
            Memory(
                id="mem_scope",
                kind="fact",
                text="likes tea",
                meta={
                    "scope": "conversation",
                    "conversation_id": "conv_1",
                    "source_trust": "imported",
                    "provenance_ref": "chat:conv_1:2",
                },
            )
        )
        repo.save_memory(Memory(id="mem_plain", kind="fact", text="likes rain"))
        repo.close()

        self._undo_step_19()
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
        columns = {
            row[1]
            for row in repo._connection.execute("PRAGMA table_info(memories)")
        }
        self.assertLessEqual({"scope", "scope_id", "source_trust", "provenance_ref"}, columns)
        embedding_columns = {
            row[1]
            for row in repo._connection.execute(
                "PRAGMA table_info(memory_embeddings)"
            )
        }
        self.assertLessEqual({"embedding_dim", "index_version"}, embedding_columns)

        scoped = repo._connection.execute(
            "SELECT scope, scope_id, source_trust, provenance_ref "
            "FROM memories WHERE id = 'mem_scope'"
        ).fetchone()
        self.assertEqual(tuple(scoped), ("conversation", "conv_1", "imported", "chat:conv_1:2"))
        plain = repo._connection.execute(
            "SELECT scope, scope_id, source_trust, provenance_ref "
            "FROM memories WHERE id = 'mem_plain'"
        ).fetchone()
        self.assertEqual(tuple(plain), ("character", "", "extracted", None))


class PostgresBackfillTests(unittest.TestCase):
    """#433: with ``row_factory: dict_row`` a positional unpack lands on names."""

    DSN = os.environ.get("LARES_TEST_POSTGRES_DSN")

    def setUp(self):
        dsn = os.environ.get("LARES_TEST_POSTGRES_DSN")
        if not dsn:
            self.skipTest("set LARES_TEST_POSTGRES_DSN to run this test")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError:
            # The plain test jobs install no Postgres driver; the coverage of
            # this class belongs to the postgres integration job, so an absent
            # driver is a skip, never an error that reddens every PR.
            self.skipTest("psycopg is not installed in this environment")
        self.conn = psycopg.connect(dsn, row_factory=dict_row, autocommit=True)
        self.addCleanup(self.conn.close)
        self.cur = self.conn.cursor()
        self.addCleanup(self.cur.close)
        schema = f"lares_v19_backfill_{os.getpid()}"
        self.cur.execute(f"CREATE SCHEMA {schema}; SET search_path TO {schema}")
        self.addCleanup(lambda: self.cur.execute(f"DROP SCHEMA {schema} CASCADE"))
        self.cur.execute(
            "CREATE TABLE memories (id TEXT PRIMARY KEY, meta TEXT NOT NULL,"
            " scope TEXT NOT NULL DEFAULT 'character', scope_id TEXT NOT NULL"
            " DEFAULT '', source_trust TEXT NOT NULL DEFAULT 'extracted',"
            " provenance_ref TEXT);"
            "CREATE TABLE memory_embeddings (memory_id TEXT PRIMARY KEY,"
            " vector TEXT, embedding_dim INTEGER, index_version TEXT)"
        )

    def test_the_backfill_writes_the_derivation_through_a_dict_row_cursor(self):
        import json

        from lares.memory import memory_scope, memory_scope_id, memory_trust_tier

        corpus = MemoryTrustStepTests.CORPUS
        self.cur.executemany(
            "INSERT INTO memories (id, meta) VALUES (%s, %s)",
            [(f"pg_{i}", json.dumps(m)) for i, (m, _) in enumerate(corpus)],
        )
        self.cur.executemany(
            "INSERT INTO memory_embeddings (memory_id, vector) VALUES (%s, %s)",
            [(f"pg_{i}", json.dumps([0.5, 0.25])) for i in range(len(corpus))],
        )
        migrations._backfill_v19_postgres(self.cur)
        self.cur.execute("SELECT id, meta, scope, scope_id, source_trust FROM memories")
        rows = self.cur.fetchall()
        self.assertEqual(len(rows), len(corpus))
        for row in rows:
            meta = json.loads(row["meta"])
            record = Memory(id=row["id"], kind="fact", text="x", meta=meta)
            self.assertEqual(row["scope"], memory_scope(record), meta)
            self.assertEqual(row["scope_id"], memory_scope_id(record) or "", meta)
            self.assertEqual(row["source_trust"], memory_trust_tier(record), meta)
        self.cur.execute("SELECT embedding_dim, index_version FROM memory_embeddings")
        got = self.cur.fetchall()
        self.assertEqual(
            [(r["embedding_dim"], r["index_version"]) for r in got],
            [(2, "json")] * len(corpus),
        )


class PostgresTruncateCoverageTests(unittest.TestCase):
    """``reset()`` truncates a hand-written list; the list had drifted.

    ``queue_tenants`` was the table that made this visible: the Postgres
    contract tests share one database, so a balance left behind by one test
    reordered another test's claims. Every table the migration ladder creates
    is now required to be truncated, except ``schema_migrations`` itself —
    truncating that would make the tables and the recorded version disagree.
    """

    def test_every_migrated_table_is_truncated_by_reset(self):
        from lares.postgres import TRUNCATE_TABLES

        sql = "\n".join(
            " ".join(step) if isinstance(step, (list, tuple)) else str(step)
            for step in POSTGRES_MIGRATION_STEPS.values()
        )
        created = {
            name.lower()
            for name in re.findall(
                r"CREATE TABLE (?:IF NOT EXISTS )?(\w+)", sql, re.IGNORECASE
            )
        }
        truncated = {name.strip() for name in TRUNCATE_TABLES.split(",")}
        self.assertEqual(created - truncated, set())
        self.assertNotIn("schema_migrations", truncated)


class LadderBehaviourTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")

    def _dump(self, repo):
        return [
            tuple(row)
            for row in repo._connection.execute(
                "SELECT type, name, sql FROM sqlite_master ORDER BY name"
            )
        ]

    def test_fresh_database_applies_each_step_once(self):
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        versions = [
            int(row["version"])
            for row in repo._fetchall(
                "SELECT version FROM schema_migrations ORDER BY version"
            )
        ]
        self.assertEqual(versions, list(range(1, SCHEMA_VERSION + 1)))
        self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
        digests = [
            row["checksum"]
            for row in repo._fetchall(
                "SELECT checksum FROM schema_migrations ORDER BY version"
            )
        ]
        self.assertEqual(
            digests, [PINNED_DIGESTS[n] for n in range(1, SCHEMA_VERSION + 1)]
        )
        first_dump = self._dump(repo)

        reopened = SqliteRepository(self.path)
        self.addCleanup(reopened.close)
        second_dump = self._dump(reopened)
        self.assertEqual(first_dump, second_dump)
        self.assertEqual(
            [
                int(row["version"])
                for row in reopened._fetchall(
                    "SELECT version FROM schema_migrations ORDER BY version"
                )
            ],
            list(range(1, SCHEMA_VERSION + 1)),
            "no step re-runs and no row is duplicated on reopen",
        )

    def test_broken_registry_is_refused_before_any_sql_runs(self):
        broken = (STEPS[0], STEPS[1], STEPS[3])  # 1, 2, 4
        with mock.patch.object(migrations, "STEPS", broken):
            with self.assertRaises(RuntimeError):
                SqliteRepository(self.path)
        # Not one statement ran: the file the driver opened is still empty.
        with sqlite3.connect(self.path) as connection:
            tables = connection.execute(
                "SELECT name FROM sqlite_master"
            ).fetchall()
        self.assertEqual(tables, [], "a refused registry must run no DDL")

    def test_v8_post_check_raises_when_outbox_is_missing(self):
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)
        connection = SqliteMigrationConnection(
            repo._connection.execute, repo._exec_script
        )
        STEPS[7].post_check(connection)
        repo._connection.execute("DROP TABLE outbox")
        with self.assertRaises(RuntimeError):
            STEPS[7].post_check(connection)


if __name__ == "__main__":
    unittest.main()


class TurnTraceCascadeMigrationTests(unittest.TestCase):
    """#603 / ADR 0017: v41 adds the cascading conversation FK to turn_traces."""

    LEGACY_TRACE_SCHEMA = """
CREATE TABLE turn_traces (
    turn_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT,
    conversation_id TEXT,
    turn INTEGER NOT NULL DEFAULT 0,
    trace_id TEXT NOT NULL,
    spans_json TEXT NOT NULL,
    prompt_hash TEXT,
    prompt_preview TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX idx_turn_traces_tenant_created
    ON turn_traces(tenant_id, created_at);
CREATE INDEX idx_turn_traces_user_created
    ON turn_traces(user_id, created_at);
CREATE INDEX idx_turn_traces_conversation
    ON turn_traces(conversation_id, turn);
CREATE INDEX idx_turn_traces_trace
    ON turn_traces(trace_id);
"""
    INDEX_NAMES = {
        "idx_turn_traces_tenant_created",
        "idx_turn_traces_user_created",
        "idx_turn_traces_conversation",
        "idx_turn_traces_trace",
    }

    def _conversation(self, conversation_id):
        return {
            "id": conversation_id,
            "character_id": "lar_1",
            "user_id": "u1",
            "branch_id": "main",
            "parent_id": None,
            "turn": 1,
            "created_at": 1.0,
        }

    def _trace(self, turn_id, conversation_id):
        return {
            "turn_id": turn_id,
            "tenant_id": "default",
            "user_id": "u1",
            "conversation_id": conversation_id,
            "turn": 1,
            "trace_id": "a" * 32,
            "spans": [],
            "prompt_hash": "hash",
            "prompt_preview": "user: hi",
            "status": "ok",
            "created_at": 1.0,
            "updated_at": 1.0,
        }

    def _assert_cascade_fk(self, repo):
        rows = repo._connection.execute(
            "PRAGMA foreign_key_list(turn_traces)"
        ).fetchall()
        self.assertTrue(
            any(
                row["table"] == "conversations"
                and row["from"] == "conversation_id"
                and str(row["on_delete"]).upper() == "CASCADE"
                for row in rows
            ),
            rows,
        )

    def test_fresh_schema_has_cascade_and_deleting_a_conversation_removes_its_traces(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        repo.save_conversation(self._conversation("conv_1"))
        repo.save_turn_trace(self._trace("conv_1:1", "conv_1"))
        repo.save_turn_trace(self._trace("loose:1", None))
        self._assert_cascade_fk(repo)

        repo._execute("DELETE FROM conversations WHERE id = ?", ("conv_1",))

        self.assertIsNone(repo.get_turn_trace("conv_1:1"))
        self.assertIsNotNone(repo.get_turn_trace("loose:1"))
        self.assertEqual(
            [row["turn_id"] for row in repo.list_turn_traces()],
            ["loose:1"],
        )

    def test_v41_rebuilds_a_legacy_table_removing_orphans_and_keeping_indexes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legacy.db")
            repo = SqliteRepository(path)
            repo.save_conversation(self._conversation("conv_live"))
            repo.close()

            connection = sqlite3.connect(path)
            connection.row_factory = sqlite3.Row
            connection.execute("DROP TABLE turn_traces")
            connection.executescript(self.LEGACY_TRACE_SCHEMA)
            connection.executemany(
                "INSERT INTO turn_traces (turn_id, tenant_id, user_id, "
                "conversation_id, turn, trace_id, spans_json, prompt_hash, "
                "prompt_preview, status, created_at, updated_at) "
                "VALUES (?, 'default', 'u1', ?, 1, ?, '[]', 'hash', "
                "'user: hi', 'ok', 1.0, 1.0)",
                [
                    ("live:1", "conv_live", "a" * 32),
                    ("orphan:1", "conv_missing", "b" * 32),
                    ("loose:1", None, "c" * 32),
                ],
            )
            connection.execute("DELETE FROM schema_migrations WHERE version >= 41")
            connection.commit()
            connection.close()

            upgraded = SqliteRepository(path)
            self.addCleanup(upgraded.close)
            rows = {
                row["turn_id"]
                for row in upgraded._fetchall("SELECT turn_id FROM turn_traces")
            }
            self.assertEqual(rows, {"live:1", "loose:1"})
            self._assert_cascade_fk(upgraded)
            indexes = {
                row["name"]
                for row in upgraded._fetchall(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'turn_traces'"
                )
            }
            self.assertTrue(self.INDEX_NAMES <= indexes, indexes)
            recorded = upgraded._fetchone(
                "SELECT version FROM schema_migrations WHERE version = 41"
            )
            self.assertIsNotNone(recorded)
            upgraded.close()

            # Replaying v41 on an already-cascading table is a no-op for data.
            connection = sqlite3.connect(path)
            connection.execute("DELETE FROM schema_migrations WHERE version >= 41")
            connection.commit()
            connection.close()
            replayed = SqliteRepository(path)
            self.addCleanup(replayed.close)
            self.assertEqual(
                {
                    row["turn_id"]
                    for row in replayed._fetchall("SELECT turn_id FROM turn_traces")
                },
                {"live:1", "loose:1"},
            )
            self.assertIsNotNone(
                replayed._fetchone(
                    "SELECT version FROM schema_migrations WHERE version = 41"
                )
            )
