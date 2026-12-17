"""P14c #623: samples must prove ANN recall instead of assuming it."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.embedding_verify import verify_embeddings
from lares.repository import InMemoryRepository, SqliteRepository
from lares.service import App


class FixedProvider:
    def __init__(self, name="model-a", vector=(1.0, 0.0)):
        self.name = name
        self.vector = [float(value) for value in vector]

    def embed(self, texts):
        return [list(self.vector) for _ in texts]


def seeded(count=6):
    app = App(
        embedding_provider=FixedProvider(),
        repository=InMemoryRepository(),
    )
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
    for index in range(count):
        app.post_message(
            conversation["id"],
            {"text": "I prefer tea number %d over coffee." % index},
        )
    return app


class DropBestResult:
    """A proxy whose read path loses the best neighbour, like a bad ANN index.

    Row 0 is the query's own vector, which the report discards anyway; losing
    that one would only prove the proxy was wired up. Dropping row 1 removes
    the best *neighbour*, which is the hit the metric is about (#746).
    """

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def exact_embedding_scan(self, tenant_id, vector, k, *, model):
        rows = self._inner.exact_embedding_scan(
            tenant_id, vector, k, model=model
        )
        return rows[:1] + rows[2:]


class VerifyReportTests(unittest.TestCase):
    def test_exact_mode_reports_full_recall_and_latency(self):
        app = seeded()
        report = verify_embeddings(app, sample=3, k=3)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["index_mode"], "json")
        self.assertEqual(report["model"], "model-a")
        self.assertEqual(report["dim"], 2)
        self.assertEqual(report["k"], 3)
        self.assertLessEqual(report["sampled"], 3)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["top1"], 1.0)
        row = report["tenants"][0]
        self.assertEqual(row["tenant_id"], "default")
        self.assertGreaterEqual(row["p50_ms"], 0.0)
        self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])
        self.assertEqual(row["rows"], report["rows"])

    def test_the_sample_is_deterministic(self):
        app = seeded()
        first = verify_embeddings(app, sample=2, k=2)
        second = verify_embeddings(app, sample=2, k=2)
        self.assertEqual(first["sampled"], second["sampled"])
        self.assertEqual([r["sampled"] for r in first["tenants"]],
                         [r["sampled"] for r in second["tenants"]])
        self.assertEqual(first["recall"], second["recall"])

    def test_a_dropped_top_hit_lowers_recall_and_top1(self):
        app = seeded()
        app.repo = DropBestResult(app.repo)
        report = verify_embeddings(app, sample=1, k=3)
        self.assertEqual(report["sampled"], 1)
        # One of the three expected ids is gone; the best hit moved to rank 2.
        self.assertAlmostEqual(report["recall"], 2 / 3, places=6)
        self.assertEqual(report["top1"], 0.0)

    def test_a_database_without_vectors_is_no_data_not_a_failure(self):
        app = App(
            embedding_provider=FixedProvider(),
            repository=InMemoryRepository(),
        )
        report = verify_embeddings(app, sample=5, k=3)
        self.assertEqual(report["status"], "no_data")
        self.assertIsNone(report["recall"])
        self.assertIsNone(report["top1"])
        self.assertEqual(report["sampled"], 0)
        self.assertEqual(report["tenants"], [])

    def test_bad_bounds_and_a_missing_provider_are_refused(self):
        app = seeded()
        for kwargs in ({"k": 0}, {"sample": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                verify_embeddings(app, **kwargs)
        app.embedding_provider = None
        with self.assertRaises(Exception) as caught:
            verify_embeddings(app)
        self.assertIn("embedding provider", str(caught.exception))

class SoftDeletedRowTests(unittest.TestCase):
    """#746: a row that left the active set keeps its vector, so both halves of
    the comparison must read the same universe or a healthy store looks lossy.

    The exact scan has never filtered on status; the reference half used to
    read only `active` rows, so superseding the lowest-id relic made the
    expected top-k a list of neighbours that the scan's answer never contained.
    """

    TEXTS = tuple(
        "I prefer tea number %d over coffee." % index for index in range(6)
    )

    def _seeded(self, repository):
        app = App(embedding_provider=FixedProvider(), repository=repository)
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
        for text in self.TEXTS:
            app.post_message(conversation["id"], {"text": text})
        return app

    def _deactivate_lowest(self, app, statuses):
        memories = app.repo.list_memories(include_all=True, tenant_id="default")
        memories.sort(key=lambda memory: memory.id)
        for memory, status in zip(memories, statuses):
            memory.status = status
            app.repo.save_memory(memory)
        return [memory.id for memory in memories[: len(statuses)]]

    def _check(self, repository):
        app = self._seeded(repository)
        gone = self._deactivate_lowest(app, ("superseded", "tombstoned"))
        report = verify_embeddings(app, sample=len(self.TEXTS), k=3)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["top1"], 1.0)
        # The soft-deleted rows are still in the store, so they are counted on
        # both sides; pruning them is what would shrink this number.
        self.assertEqual(report["rows"], len(self.TEXTS))
        self.assertTrue(gone)

    def test_the_memory_store_counts_soft_deleted_rows_on_both_sides(self):
        self._check(InMemoryRepository())

    def test_sqlite_counts_soft_deleted_rows_on_both_sides(self):
        repository = SqliteRepository(":memory:")
        self.addCleanup(repository.close)
        self._check(repository)

    def test_a_lone_vector_is_not_counted_as_a_recall_hit(self):
        app = App(
            embedding_provider=FixedProvider(),
            repository=InMemoryRepository(),
        )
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
        app.post_message(conversation["id"], {"text": self.TEXTS[0]})
        report = verify_embeddings(app, sample=5, k=3)
        # One stored vector has no neighbour: there is nothing to recall, and
        # reporting 1.0 would hide a store that only ever returns itself.
        self.assertEqual(report["status"], "no_data")
        self.assertIsNone(report["recall"])


class VerifyCliTests(unittest.TestCase):
    def _run(self, arguments):
        buffer = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            with patch.dict(os.environ, env, clear=False), \
                    contextlib.redirect_stdout(buffer):
                code = cli.main(["embeddings", "verify"] + arguments)
        return code, buffer.getvalue()

    def test_an_empty_database_reports_no_data_and_exits_zero(self):
        code, output = self._run(["--json"])
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(report["status"], "no_data")
        self.assertIsNone(report["recall"])

    def test_invalid_arguments_exit_two(self):
        self.assertEqual(self._run(["--k", "0"])[0], 2)
        self.assertEqual(self._run(["--sample", "-1"])[0], 2)
