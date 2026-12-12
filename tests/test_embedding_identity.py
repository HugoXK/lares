"""#623 P14b-1: vectors are keyed by tenant and model, and spaces never mix.

A model swap occupies its own row instead of overwriting an incompatible
space. The v25 rebuild derives the tenant; an orphan stays unattributed.
"""

import sqlite3
import unittest

from lares import migrations
from lares.maintenance import run_maintenance
from lares.memory import new_memory
from lares.repository import SCHEMA_VERSION, InMemoryRepository, SqliteRepository


class ModelSwapTests(unittest.TestCase):
    def _roundtrip(self, repo):
        for memory_id in ("mem_a", "mem_b"):
            repo.save_memory(new_memory("fact", memory_id, id=memory_id))
        repo.save_embedding("mem_a", "model-a", [1.0, 0.0])
        repo.save_embedding("mem_b", "model-a", [0.0, 1.0])
        repo.save_embedding("mem_a", "model-b", [0.5, 0.5])  # the old row stays
        self.assertEqual(
            repo.get_embeddings(["mem_a"], model="model-a"), {"mem_a": [1.0, 0.0]}
        )
        self.assertEqual(
            repo.get_embeddings(["mem_a", "mem_b"], model="model-b"),
            {"mem_a": [0.5, 0.5]},
        )
        def scan(model, query):
            return [
                row["memory_id"]
                for row in repo.exact_embedding_scan(
                    "default", query, 10, model=model
                )
            ]
        self.assertEqual(scan("model-a", [1.0, 0.0]), ["mem_a", "mem_b"])
        self.assertEqual(scan("model-b", [0.5, 0.5]), ["mem_a"])

    def test_both_adapters_keep_two_models(self):
        sqlite_repo = SqliteRepository(":memory:")
        self.addCleanup(sqlite_repo.close)
        for repo in (InMemoryRepository(), sqlite_repo):
            with self.subTest(repo=type(repo).__name__):
                self._roundtrip(repo)
        self.assertEqual(sqlite_repo.schema_version(), SCHEMA_VERSION)


class MigrationRebuildTests(unittest.TestCase):
    """The v25 rebuild, on the pre-v25 shape it will meet in production."""

    def test_rebuild_derives_the_tenant_and_replays_safely(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.executescript(
            "CREATE TABLE characters (id TEXT PRIMARY KEY,"
            " tenant_id TEXT NOT NULL DEFAULT 'default');"
            "CREATE TABLE memories (id TEXT PRIMARY KEY, meta TEXT NOT NULL,"
            " character_id TEXT);"
            "CREATE TABLE memory_embeddings (memory_id TEXT PRIMARY KEY,"
            " model TEXT NOT NULL, vector TEXT NOT NULL, updated_at REAL NOT NULL,"
            " embedding_dim INTEGER, index_version TEXT);"
            "INSERT INTO characters VALUES ('chr_1', 't1');"
            "INSERT INTO memories VALUES ('mem_owned', '{\"character_id\": \"chr_1\"}',"
            " 'chr_1');"
            "INSERT INTO memories VALUES ('mem_plain', '{}', NULL);"
            "INSERT INTO memory_embeddings VALUES"
            " ('mem_owned', 'model-a', '[1.0, 0.0]', 1.0, 2, 'json'),"
            " ('mem_plain', 'model-a', '[1.0, 0.0]', 1.0, 2, 'json'),"
            " ('mem_orphan', 'model-a', '[0.0, 1.0]', 1.0, 2, 'json');"
        )
        step = next(
            item
            for item in migrations.STEPS
            if item.name == "tenant and model keyed embeddings"
        )
        self.assertEqual(step.version, 25)
        adapter = migrations.SqliteMigrationConnection(
            conn.execute, conn.executescript
        )
        step.up(adapter)
        step.up(adapter)  # a replayed ledger must not duplicate or crash
        rows = {
            row[0]: (row[1], row[2], row[3])
            for row in conn.execute(
                "SELECT memory_id, tenant_id, model, embedding_dim"
                " FROM memory_embeddings"
            )
        }
        self.assertEqual(
            rows,
            {
                "mem_owned": ("t1", "model-a", 2),
                "mem_plain": ("default", "model-a", 2),
                "mem_orphan": ("", "model-a", 2),
            },
        )
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        self.assertNotIn("memory_embeddings_v25", tables)


if __name__ == "__main__":
    unittest.main()


class FixedEmbedder:
    """One fixed vector per model name, so a space is easy to tell apart."""

    def __init__(self, name, vector):
        self.name = name
        self.vector = list(vector)

    def embed(self, texts):
        return [list(self.vector) for _ in texts]


class ServiceReaderModelTests(unittest.TestCase):
    """#623 F1/F2: the service reads and copies vectors in one model's space."""

    def _app(self, name, vector):
        from tests.test_embeddings import make_app

        return make_app(embedding_provider=FixedEmbedder(name, vector))

    def _relic(self, app, character_id, memory_id, text, *, user_id="keeper"):
        memory = new_memory(
            "fact",
            text,
            id=memory_id,
            branch_id="main",
            meta={"character_id": character_id, "user_id": user_id},
        )
        app.repo.save_memory(memory)
        return memory

    def test_retrieval_does_not_compare_a_foreign_model_vector(self):
        app, character, _ = self._app("model-b", [1.0, 0.0])
        old = self._relic(app, character["id"], "mem_old", "The ledger is in the study.")
        new = self._relic(app, character["id"], "mem_new", "The ledger is in the attic.")
        app.repo.save_embedding(old.id, "model-a", [0.0, 1.0])
        app.repo.save_embedding(new.id, "model-b", [1.0, 0.0])

        result = app.retrieve(
            {
                "character_id": character["id"],
                "query": "ledger",
                "branch": "main",
                "top_k": 8,
            }
        )
        components = {item["id"]: item["components"] for item in result["items"]}
        self.assertIn("mem_new", components)
        self.assertAlmostEqual(components["mem_new"]["dense"], 1.0, places=6)
        if "mem_old" in components:
            self.assertIsNone(
                components["mem_old"].get("dense"),
                "a model-a vector must not be scored against a model-b query",
            )

    def test_fork_does_not_relabel_a_foreign_model_vector(self):
        app, character, conversation = self._app("model-b", [1.0, 0.0])
        parent = self._relic(
            app,
            character["id"],
            "mem_parent",
            "The ledger is kept.",
            user_id=conversation["user_id"],
        )
        app.repo.save_embedding(parent.id, "model-a", [0.0, 1.0])

        child = app.branch_conversation(conversation["id"], {})
        clones = app.repo.list_memories(character["id"], child["branch_id"])
        self.assertTrue(clones)
        clone_ids = [memory.id for memory in clones]
        self.assertEqual(app.repo.get_embeddings(clone_ids, model="model-b"), {})
        self.assertEqual(app.repo.get_embeddings(clone_ids), {})

    def test_backfill_embeds_a_relic_that_only_has_a_foreign_model_vector(self):
        app, character, _ = self._app("model-b", [1.0, 0.0])
        relic = self._relic(app, character["id"], "mem_backfill", "The ledger is kept.")
        app.repo.save_embedding(relic.id, "model-a", [0.0, 1.0])

        report = run_maintenance(app, consolidate=False, retention_days=0)
        self.assertEqual(report.embeddings_backfilled, 1)
        self.assertEqual(
            app.repo.get_embeddings([relic.id], model="model-b"),
            {relic.id: [1.0, 0.0]},
        )
        self.assertEqual(
            app.repo.get_embeddings([relic.id], model="model-a"),
            {relic.id: [0.0, 1.0]},
        )
