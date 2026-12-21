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
import threading
import time
import types
import unittest
from unittest.mock import patch

from lares import cli
from lares.maintenance import (
    EMBEDDING_INDEX_JOB,
    enqueue_embedding_index_build,
    ensure_embedding_index,
    reindex_embeddings,
    request_embedding_index_abort,
    run_embedding_index_build,
)
from lares.postgres import PostgresRepository
from lares.repository import InMemoryRepository, SqliteRepository
from lares.service import App
from lares.worker import Worker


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


class SpyIndexRepository(InMemoryRepository):
    def __init__(self, created=True, abort_during=False, fail=None):
        super().__init__()
        self.created, self.abort_during, self.fail = created, abort_during, fail
        self.ensure_calls, self.drop_calls, self.job_id = 0, [], None

    def ensure_embedding_index(self, dimension, **kwargs):
        self.ensure_calls += 1
        if self.fail:
            raise RuntimeError(self.fail)
        if self.abort_during:
            self.update_job_payload(self.job_id, dict(
                self.get_job(self.job_id)["payload"], abort_requested=True))
        return {"mode": "pgvector" if self.created else "json",
                "dimension": int(dimension), "index": None, "created": self.created}

    def drop_embedding_index(self, index_name, *, concurrent=True):
        self.drop_calls.append((index_name, concurrent))
        return True


class EmbeddingIndexBuildJobTests(unittest.TestCase):
    def test_enqueue_locks_duplicates_and_validates(self):
        app = App(repository=InMemoryRepository())
        first = enqueue_embedding_index_build(app, 256)
        self.assertEqual((first["type"], first["status"], first["max_attempts"]),
                         (EMBEDDING_INDEX_JOB, "pending", 1))
        p = first["payload"]
        self.assertEqual((p["stage"], p["progress"], p["abort_requested"], p["index"]),
                         ("queued", 0, False, "idx_memory_embeddings_hnsw_256"))
        self.assertEqual(enqueue_embedding_index_build(app, 256)["id"], first["id"])
        for kwargs in ({"tenant_id": "t1"}, {"kind": "ivfflat"}):
            self.assertNotEqual(
                enqueue_embedding_index_build(app, 256, **kwargs)["id"], first["id"])
        app.repo.complete_job(first["id"])
        self.assertNotEqual(enqueue_embedding_index_build(app, 256)["id"], first["id"])
        with self.assertRaises(ValueError):
            enqueue_embedding_index_build(app, 0)

    def test_run_stages_done_and_worker(self):
        app = App(repository=InMemoryRepository())
        job = enqueue_embedding_index_build(app, 256)
        result = run_embedding_index_build(app, job)
        self.assertEqual((result["mode"], result["created"]), ("json", False))
        p = app.repo.get_job(job["id"])["payload"]
        self.assertEqual((p["stage"], p["progress"], p["index_report"]["mode"],
                          "started_at" in p, "finished_at" in p), ("done", 100, "json", True, True))
        app.repo.complete_job(job["id"])
        queued = enqueue_embedding_index_build(app, 256)
        self.assertNotEqual(queued["id"], job["id"])
        self.assertIn("embedding.index_build", Worker(app).handlers)
        self.assertEqual(Worker(app).tick()["processed"], 1)
        self.assertEqual(app.repo.get_job(queued["id"])["status"], "done")

    def test_abort_before_run_skips_adapter_and_rejects_other_types(self):
        repo = SpyIndexRepository(created=True)
        app = App(repository=repo)
        job = enqueue_embedding_index_build(app, 256)
        aborted = request_embedding_index_abort(app, job["id"])
        self.assertIs(aborted["payload"]["abort_requested"], True)
        other = repo.enqueue_job({"type": "other", "payload": {}})
        with self.assertRaises(ValueError):
            request_embedding_index_abort(app, other["id"])
        run_embedding_index_build(app, job)
        self.assertEqual((repo.ensure_calls, repo.drop_calls), (0, []))
        p = repo.get_job(job["id"])["payload"]
        self.assertEqual((p["stage"], p["progress"]), ("aborted", 100))

    def test_abort_while_building_drops_only_a_fresh_index(self):
        for created, expected_drop in ((True, 1), (False, 0)):
            with self.subTest(created=created):
                repo = SpyIndexRepository(created=created, abort_during=True)
                app = App(repository=repo)
                job = enqueue_embedding_index_build(app, 256)
                repo.job_id = job["id"]
                run_embedding_index_build(app, job)
                self.assertEqual(len(repo.drop_calls), expected_drop)
                p = repo.get_job(job["id"])["payload"]
                self.assertEqual(p["stage"], "aborted" if created else "done")
                if created:
                    self.assertEqual(repo.drop_calls,
                                     [("idx_memory_embeddings_hnsw_256", True)])
                    self.assertEqual((p["progress"], p["dropped"]), (100, True))

    def test_failure_marks_failed_and_dead_letters(self):
        repo = SpyIndexRepository(fail="boom")
        app = App(repository=repo)
        job = enqueue_embedding_index_build(app, 256)
        with self.assertRaises(RuntimeError):
            run_embedding_index_build(app, job)
        self.assertEqual(Worker(app).tick()["failed"], 1)
        failed = repo.get_job(job["id"])
        self.assertEqual((failed["status"], failed["payload"]["stage"]), ("dead", "failed"))

    def test_concurrent_enqueue_and_abort_race_keep_one_job_and_flag(self):
        app = App(repository=InMemoryRepository())
        ids, barrier = [], threading.Barrier(2)

        def enqueue():
            barrier.wait()
            ids.append(enqueue_embedding_index_build(app, 256)["id"])

        threads = [threading.Thread(target=enqueue) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(set(ids)), 1)

        class RaceRepository(SpyIndexRepository):
            raced = False

            def patch_job_payload(self, job_id, patch):
                if patch.get("stage") == "building" and not self.raced:
                    self.raced = True
                    super().patch_job_payload(job_id, {"abort_requested": True})
                return super().patch_job_payload(job_id, patch)

        race = RaceRepository(created=True)
        race_app = App(repository=race)
        job = enqueue_embedding_index_build(race_app, 256)
        race.job_id = job["id"]
        run_embedding_index_build(race_app, job)
        p = race.get_job(job["id"])["payload"]
        self.assertEqual((p["stage"], p["abort_requested"], len(race.drop_calls)),
                         ("aborted", True, 1))

    def test_build_renews_lease_during_long_ddl(self):
        class SlowRepository(SpyIndexRepository):
            def ensure_embedding_index(self, dimension, **kwargs):
                time.sleep(0.45)
                return super().ensure_embedding_index(dimension, **kwargs)

        repo = SlowRepository(created=True)
        app = App(repository=repo)
        job = enqueue_embedding_index_build(app, 256)
        repo.job_id = job["id"]
        claimed = repo.claim_job(time.time(), 0.3)
        started = time.time()
        run_embedding_index_build(app, claimed, lease=0.3)
        self.assertGreater(repo.get_job(job["id"])["locked_at"], started)
        self.assertEqual(repo.recover_stale_jobs(time.time(), lease=0.3), 0)

    def test_build_renews_lease_during_long_abort_drop(self):
        class SlowDropRepository(SpyIndexRepository):
            def drop_embedding_index(self, index_name, *, concurrent=True):
                time.sleep(0.45)
                return super().drop_embedding_index(index_name, concurrent=concurrent)

        repo = SlowDropRepository(created=True, abort_during=True)
        app = App(repository=repo)
        job = enqueue_embedding_index_build(app, 256)
        repo.job_id = job["id"]
        claimed = repo.claim_job(time.time(), 0.3)
        started = time.time()
        run_embedding_index_build(app, claimed, lease=0.3)
        payload = repo.get_job(job["id"])["payload"]
        self.assertEqual((payload["stage"], len(repo.drop_calls)), ("aborted", 1))
        self.assertGreater(repo.get_job(job["id"])["locked_at"], started)
        self.assertEqual(repo.recover_stale_jobs(time.time(), lease=0.3), 0)


class IndexJobRepositoryTests(unittest.TestCase):
    def test_update_payload_drop_and_postgres_ddl(self):
        self.assertFalse(InMemoryRepository().drop_embedding_index("idx_memory_embeddings_hnsw_3"))
        repo = object.__new__(PostgresRepository)
        repo._embedding_mode, calls = "pgvector", []
        repo._run_ddl = calls.append
        self.assertTrue(repo.drop_embedding_index("idx_memory_embeddings_hnsw_256"))
        self.assertTrue(repo.drop_embedding_index("idx_memory_embeddings_ivfflat_3", concurrent=False))
        self.assertEqual(calls, ["DROP INDEX CONCURRENTLY IF EXISTS idx_memory_embeddings_hnsw_256",
                                 "DROP INDEX IF EXISTS idx_memory_embeddings_ivfflat_3"])
        repo._embedding_mode = "json"
        self.assertFalse(repo.drop_embedding_index("idx_memory_embeddings_hnsw_256"))
        for name in ("memory_embeddings_hnsw_256", "idx_memory_embeddings_HNSW_256",
                     "idx_memory_embeddings_hnsw_256; DROP TABLE jobs", "idx_memory_embeddings_"):
            with self.assertRaises(ValueError):
                repo.drop_embedding_index(name)


class BackgroundIndexJobCliTests(unittest.TestCase):
    def test_background_reindex_show_abort_and_refusals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}

            def run(argv, stream="stdout"):
                out = io.StringIO()
                with patch.dict(os.environ, env, clear=False), \
                        getattr(contextlib, "redirect_" + stream)(out):
                    return cli.main(argv), out.getvalue()

            with patch("lares.maintenance.ensure_embedding_index") as ensure:
                code, out = run(["db", "reindex", "--index", "--background", "--json"])
            self.assertEqual(code, 0)
            ensure.assert_not_called()
            report = json.loads(out)
            index_job = report["index_job"]
            self.assertEqual((index_job["stage"], index_job["index"]),
                             ("queued", "idx_memory_embeddings_hnsw_256"))
            code, out = run(["jobs", "show", index_job["id"], "--json"])
            self.assertEqual(code, 0)
            shown = json.loads(out)
            self.assertEqual((shown["status"], shown["payload"]["stage"]), ("pending", "queued"))
            code, out = run(["jobs", "abort", index_job["id"], "--json"])
            self.assertEqual(code, 0)
            self.assertIs(json.loads(out)["payload"]["abort_requested"], True)
            code, out = run(["db", "reindex", "--background"], "stderr")
            self.assertEqual(code, 2)
            repo = SqliteRepository(path)
            other = repo.enqueue_job({"type": "other.job", "payload": {}})
            repo.close()
            for verb in ("show", "abort"):
                code, out = run(["jobs", verb, other["id"]], "stderr")
                self.assertEqual(code, 2)
                self.assertIn("not an embedding index build", out)


if __name__ == "__main__":
    unittest.main()
