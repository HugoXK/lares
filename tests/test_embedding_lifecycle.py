"""#623 P14b-2: a model swap invalidates reads and re-embeds on reindex.

The store keeps one vector row per ``(tenant, memory, model)``. A reader must
only ever compare the query vector against rows from the same model, and a
maintenance/reindex pass must treat "no vector for the active model" as
missing rather than "any vector exists".
"""

import contextlib
import io
import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch

from lares import cli
from lares.maintenance import ensure_embedding_index, reindex_embeddings
from lares.repository import InMemoryRepository, SqliteRepository
from lares.service import App


class FixedProvider:
    """A provider with a known name and a known vector for every text."""

    def __init__(self, name, vector):
        self.name = name
        self.vector = [float(value) for value in vector]

    def embed(self, texts):
        return [list(self.vector) for _ in texts]


def make_app(provider):
    app = App(embedding_provider=provider)
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the ledger."],
        }
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    return app, character, conversation


class ModelSwapTests(unittest.TestCase):
    def _seeded(self, provider):
        app, character, conversation = make_app(provider)
        app.post_message(conversation["id"], {"text": "I prefer tea over coffee."})
        memories = app.repo.list_memories(character["id"], "main")
        self.assertTrue(memories)
        return app, [memory.id for memory in memories]

    def test_reads_only_return_the_active_model(self):
        app, ids = self._seeded(FixedProvider("model-a", [1.0, 0.0]))
        self.assertEqual(set(app._stored_embeddings(ids)), set(ids))

        app.embedding_provider = FixedProvider("model-b", [0.0, 1.0])
        # The old row is not an answer for the new query space.
        self.assertEqual(app._stored_embeddings(ids), {})
        self.assertEqual(len(app.repo.get_embeddings(ids, model="model-a")), len(ids))

    def test_maintenance_reembeds_for_the_new_model(self):
        app, ids = self._seeded(FixedProvider("model-a", [1.0, 0.0]))
        app.embedding_provider = FixedProvider("model-b", [0.0, 1.0])

        report = app.run_maintenance(consolidate=False)
        self.assertGreaterEqual(report["embeddings_backfilled"], len(ids))
        new = app.repo.get_embeddings(ids, model="model-b")
        self.assertEqual(set(new), set(ids))
        self.assertTrue(all(vector == [0.0, 1.0] for vector in new.values()))
        # The old space stays for rollback; it is simply never read.
        self.assertEqual(len(app.repo.get_embeddings(ids, model="model-a")), len(ids))

        again = app.run_maintenance(consolidate=False)
        self.assertEqual(again["embeddings_backfilled"], 0)

    def test_reindex_is_batched_and_idempotent(self):
        app, ids = self._seeded(FixedProvider("model-a", [1.0, 0.0]))
        app.embedding_provider = FixedProvider("model-b", [0.0, 1.0])

        report = reindex_embeddings(app, batch=1)
        self.assertEqual(report["model"], "model-b")
        self.assertEqual(report["reindexed"], len(ids))
        self.assertEqual(
            len(app.repo.get_embeddings(ids, model="model-b")), len(ids)
        )
        again = reindex_embeddings(app, batch=1)
        self.assertEqual(again["reindexed"], 0)
        self.assertEqual(again["already"], len(ids))

    def test_dimension_change_is_a_new_identity_and_reindex_keeps_both(self):
        from lares.embeddings import DeterministicEmbedder

        app, ids = self._seeded(DeterministicEmbedder(256))
        old = app.repo.get_embeddings(ids, model="deterministic-hash-256")
        self.assertEqual(set(old), set(ids))
        self.assertTrue(all(len(vector) == 256 for vector in old.values()))

        app.embedding_provider = DeterministicEmbedder(512)
        report = reindex_embeddings(app)
        self.assertEqual(report["model"], "deterministic-hash-512")
        new = app.repo.get_embeddings(ids, model="deterministic-hash-512")
        self.assertEqual(set(new), set(ids))
        self.assertTrue(all(len(vector) == 512 for vector in new.values()))
        self.assertEqual(
            set(app.repo.get_embeddings(ids, model="deterministic-hash-256")),
            set(ids),
        )

    def test_reindex_dry_run_writes_nothing(self):
        app, ids = self._seeded(FixedProvider("model-a", [1.0, 0.0]))
        app.embedding_provider = FixedProvider("model-b", [0.0, 1.0])

        report = reindex_embeddings(app, dry_run=True)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["already"], 0)
        self.assertEqual(report["reindexed"], 0)
        self.assertEqual(app.repo.get_embeddings(ids, model="model-b"), {})


class ReindexCliTests(unittest.TestCase):
    def test_dry_run_on_an_empty_database_reports_the_active_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            buffer = io.StringIO()
            with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
                buffer
            ):
                code = cli.main(["db", "reindex", "--dry-run", "--json"])
            self.assertEqual(code, 0)
            report = json.loads(buffer.getvalue())
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["total"], 0)
            self.assertEqual(report["reindexed"], 0)
            self.assertTrue(report["model"])

    def test_a_dry_run_does_not_build_an_index(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            buffer = io.StringIO()
            with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
                buffer
            ):
                code = cli.main(
                    ["db", "reindex", "--index", "--dry-run", "--json"]
                )
            self.assertEqual(code, 0)
            self.assertNotIn("index", json.loads(buffer.getvalue()))

    def test_the_cli_passes_the_tenant_to_a_tenant_index(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            buffer = io.StringIO()
            report = {
                "mode": "json",
                "kind": "hnsw",
                "dimension": 3,
                "tenant_id": "t1",
                "index": None,
                "created": False,
                "rebuilt": False,
                "reason": "exact scan; no ANN index",
            }
            with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
                buffer
            ), patch(
                "lares.maintenance.ensure_embedding_index", return_value=report
            ) as ensure:
                code = cli.main(
                    ["db", "reindex", "--tenant", "t1", "--index", "--json"]
                )
            self.assertEqual(code, 0)
            self.assertEqual(ensure.call_args.kwargs["tenant_id"], "t1")
            self.assertEqual(json.loads(buffer.getvalue())["index"]["tenant_id"], "t1")

    def test_the_cli_passes_no_tenant_for_the_global_index(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            buffer = io.StringIO()
            report = {
                "mode": "json",
                "kind": "hnsw",
                "dimension": 3,
                "tenant_id": None,
                "index": None,
                "created": False,
                "rebuilt": False,
                "reason": "exact scan; no ANN index",
            }
            with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
                buffer
            ), patch(
                "lares.maintenance.ensure_embedding_index", return_value=report
            ) as ensure:
                code = cli.main(["db", "reindex", "--index", "--json"])
            self.assertEqual(code, 0)
            self.assertIsNone(ensure.call_args.kwargs["tenant_id"])

    def test_the_cli_reports_the_exact_scan_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            buffer = io.StringIO()
            with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
                buffer
            ):
                code = cli.main(["db", "reindex", "--index", "--json"])
            self.assertEqual(code, 0)
            index = json.loads(buffer.getvalue())["index"]
            self.assertEqual(index["mode"], "json")
            self.assertFalse(index["created"])
            self.assertIsNone(index["index"])
            self.assertTrue(index["reason"])

    def test_the_cli_passes_the_configured_hnsw_knobs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {
                "LARES_DATABASE_URL": "sqlite:///" + path,
                "LARES_EMBEDDING_HNSW_M": "32",
                "LARES_EMBEDDING_HNSW_EF_CONSTRUCTION": "128",
                "LARES_EMBEDDING_HNSW_EF_SEARCH": "80",
            }
            buffer = io.StringIO()
            helper_report = {
                "mode": "json",
                "kind": "hnsw",
                "dimension": 32,
                "index": None,
                "created": False,
                "rebuilt": False,
                "reason": "exact scan; no ANN index",
            }
            with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
                buffer
            ), patch(
                "lares.maintenance.ensure_embedding_index",
                return_value=helper_report,
            ) as helper:
                code = cli.main(["db", "reindex", "--index", "--json"])
            self.assertEqual(code, 0)
            self.assertIn("index", json.loads(buffer.getvalue()))
            helper.assert_called_once()
            kwargs = helper.call_args.kwargs
            self.assertEqual(kwargs["m"], 32)
            self.assertEqual(kwargs["ef_construction"], 128)
            self.assertEqual(kwargs["ef_search"], 80)


class IndexLifecycleTests(unittest.TestCase):
    def test_both_exact_scan_adapters_report_no_ann(self):
        with tempfile.TemporaryDirectory() as directory:
            sqlite = SqliteRepository(os.path.join(directory, "lares.sqlite3"))
            self.addCleanup(sqlite.close)
            for repo in (InMemoryRepository(), sqlite):
                result = repo.ensure_embedding_index(
                    3, m=32, ef_construction=128, ef_search=80
                )
                self.assertFalse(result["created"])
                self.assertIsNone(result["index"])
                self.assertEqual(result["dimension"], 3)
                self.assertIn("exact scan", result["reason"])
                self.assertEqual(result["mode"], "json")
                self.assertIsNone(result["tenant_id"])
                scoped = repo.ensure_embedding_index(3, tenant_id="t1")
                self.assertEqual(scoped["tenant_id"], "t1")
                self.assertEqual(scoped["mode"], "json")
                self.assertFalse(scoped["created"])

    def test_the_helper_names_the_provider(self):
        app = App(embedding_provider=FixedProvider("model-a", [1.0, 0.0]))
        result = ensure_embedding_index(app, 2)
        self.assertEqual(result["model"], "model-a")
        self.assertFalse(result["created"])
        self.assertIsNone(result["tenant_id"])

    def test_the_helper_forwards_the_tenant_and_refuses_an_empty_one(self):
        app = App(embedding_provider=FixedProvider("model-a", [1.0, 0.0]))
        result = ensure_embedding_index(app, 2, tenant_id="t1")
        self.assertEqual(result["tenant_id"], "t1")
        for tenant in ("", "   "):
            with self.assertRaises(ValueError):
                ensure_embedding_index(app, 2, tenant_id=tenant)

    def test_the_helper_forwards_the_hnsw_knobs(self):
        class CapturingRepo:
            def ensure_embedding_index(self, dimension, **kwargs):
                self.seen = (dimension, kwargs)
                return {"mode": "json", "dimension": int(dimension)}

        repo = CapturingRepo()
        app = types.SimpleNamespace(
            repo=repo,
            embedding_provider=FixedProvider("model-a", [1.0, 0.0]),
        )
        result = ensure_embedding_index(
            app, 2, m=32, ef_construction=128, ef_search=80
        )
        dimension, kwargs = repo.seen
        self.assertEqual(dimension, 2)
        self.assertEqual(kwargs["m"], 32)
        self.assertEqual(kwargs["ef_construction"], 128)
        self.assertEqual(kwargs["ef_search"], 80)
        self.assertEqual(result["model"], "model-a")


if __name__ == "__main__":
    unittest.main()
