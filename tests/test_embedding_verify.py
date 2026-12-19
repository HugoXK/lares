"""P14c #623: samples must prove ANN recall instead of assuming it."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.auth import reset_principal, set_principal
from lares.embedding_verify import (
    audit_embeddings,
    verify_cutover,
    verify_embeddings,
)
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


class AuditEmbeddingsTests(unittest.TestCase):
    """P14g #861: coverage is counted over the active corpus, not the scan."""

    def _active(self, app, tenant="default"):
        memories = app.repo.list_memories(include_all=False, tenant_id=tenant)
        return sorted(memories, key=lambda memory: memory.id)

    def test_coverage_counts_only_vectors_for_the_active_model(self):
        app = seeded(2)
        self.assertEqual(len(self._active(app)), 2)
        app.repo.delete_embeddings([self._active(app)[0].id])
        report = audit_embeddings(app, sample=10, k=3)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["model"], "model-a")
        self.assertEqual(report["index_mode"], "json")
        self.assertEqual(report["relics"], 2)
        self.assertEqual(report["embedded"], 1)
        self.assertEqual(report["coverage"], 0.5)
        row = report["tenants"][0]
        self.assertEqual(row["tenant_id"], "default")
        self.assertEqual(row["model"], "model-a")
        self.assertEqual(row["index_mode"], "json")
        self.assertEqual(row["dim"], 2)
        self.assertEqual(row["relics"], 2)
        self.assertEqual(row["embedded"], 1)
        self.assertEqual(row["coverage"], 0.5)
        self.assertEqual(row["rows"], 1)

    def test_a_fully_embedded_corpus_has_coverage_one(self):
        app = seeded(3)
        report = audit_embeddings(app, sample=10, k=3)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["relics"], 3)
        self.assertEqual(report["embedded"], 3)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["recall"], 1.0)

    def test_recall_and_top1_match_verify_for_the_same_sample(self):
        app = seeded(6)
        audit = audit_embeddings(app, sample=3, k=3)
        verify = verify_embeddings(app, sample=3, k=3)
        self.assertEqual(audit["sampled"], verify["sampled"])
        self.assertEqual(audit["recall"], verify["recall"])
        row = audit["tenants"][0]
        self.assertEqual(row["recall"], verify["tenants"][0]["recall"])
        self.assertEqual(row["top1"], verify["tenants"][0]["top1"])
        self.assertGreaterEqual(row["p50_ms"], 0.0)
        self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])

    def test_a_corpus_without_vectors_is_reported_with_zero_coverage(self):
        app = seeded(2)
        for memory in self._active(app):
            app.repo.delete_embeddings([memory.id])
        report = audit_embeddings(app, sample=10, k=3)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["relics"], 2)
        self.assertEqual(report["embedded"], 0)
        self.assertEqual(report["coverage"], 0.0)
        self.assertIsNone(report["recall"])

    def test_zero_relics_is_no_data_and_coverage_none(self):
        app = App(
            embedding_provider=FixedProvider(),
            repository=InMemoryRepository(),
        )
        report = audit_embeddings(app, sample=5, k=3)
        self.assertEqual(report["status"], "no_data")
        self.assertIsNone(report["coverage"])
        self.assertIsNone(report["recall"])
        self.assertEqual(report["relics"], 0)
        self.assertEqual(report["tenants"], [])
        self.assertEqual(report["model"], "model-a")
        self.assertEqual(report["index_mode"], "json")
        self.assertIsNone(report["dim"])

    def test_a_tenant_filter_restricts_coverage_and_recall(self):
        app = seeded(6)
        token = set_principal({"tenant_id": "t2"})
        try:
            character = app.create_character(
                {
                    "name": "Bram",
                    "description": "A ferryman.",
                    "system_prompt": "You are Bram.",
                    "greeting": "Fare?",
                    "canon": ["Bram keeps the crossing."],
                }
            )
            conversation = app.create_conversation({"character_id": character["id"]})
            for index in range(2):
                app.post_message(
                    conversation["id"],
                    {"text": "I prefer tea number %d over coffee." % index},
                )
        finally:
            reset_principal(token)
        everything = audit_embeddings(app, sample=10, k=3)
        self.assertEqual(
            {row["tenant_id"] for row in everything["tenants"]},
            {"default", "t2"},
        )
        narrowed = audit_embeddings(app, tenant_id="t2", sample=10, k=3)
        self.assertEqual([row["tenant_id"] for row in narrowed["tenants"]], ["t2"])
        self.assertEqual(narrowed["relics"], 2)
        self.assertEqual(narrowed["coverage"], 1.0)
        self.assertEqual(narrowed["recall"], 1.0)
        self.assertEqual(narrowed["embedded"], 2)
        ghost = audit_embeddings(app, tenant_id="ghost", sample=10, k=3)
        self.assertEqual(ghost["status"], "no_data")
        self.assertIsNone(ghost["coverage"])

    def test_soft_deleted_relics_leave_the_coverage_base_but_stay_in_the_scan(self):
        app = seeded(3)
        memories = app.repo.list_memories(include_all=True, tenant_id="default")
        memories.sort(key=lambda memory: memory.id)
        memories[0].status = "superseded"
        app.repo.save_memory(memories[0])
        report = audit_embeddings(app, sample=10, k=3)
        self.assertEqual(report["relics"], 2)
        self.assertEqual(report["embedded"], 2)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["tenants"][0]["rows"], 3)

    def test_bad_bounds_are_refused(self):
        app = seeded()
        for kwargs in ({"k": 0}, {"sample": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                audit_embeddings(app, **kwargs)


class CutoverVerifyTests(unittest.TestCase):
    """P14i #870: a cutover is ready only with full coverage and recall."""

    def test_empty_store_is_no_data(self):
        app = App(embedding_provider=FixedProvider(), repository=InMemoryRepository())
        report = verify_cutover(app, sample=5, k=3)
        self.assertEqual(report["status"], "no_data")
        self.assertEqual(
            (report["model"], report["index_mode"], report["min_recall"]),
            ("model-a", "json", 0.95),
        )
        self.assertEqual((report["tenants"], report["reasons"]), ([], []))

    def test_coverage_and_recall_gate_ready_and_match_the_audit(self):
        app = seeded(2)
        ids = sorted(
            memory.id
            for memory in app.repo.list_memories(
                include_all=False, tenant_id="default"
            )
        )
        app.repo.delete_embeddings([ids[0]])
        report = verify_cutover(app, sample=10, k=3)
        row = report["tenants"][0]
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(
            (row["relics"], row["embedded"], row["coverage"]), (2, 1, 0.5)
        )
        self.assertEqual(row["reasons"], ["coverage 0.5 < 1.0"])
        self.assertEqual(report["reasons"], row["reasons"])

        app = seeded(3)
        audit = audit_embeddings(app, sample=10, k=3)
        report = verify_cutover(app, sample=10, k=3)
        row, audit_row = report["tenants"][0], audit["tenants"][0]
        self.assertEqual((report["status"], row["ready"]), ("ready", True))
        self.assertEqual((row["reasons"], report["reasons"]), ([], []))
        for key in ("relics", "embedded", "coverage", "recall"):
            self.assertEqual(row[key], audit_row[key])

    def test_low_ann_recall_blocks_and_matches_the_audit(self):
        app = seeded()
        app.repo = DropBestResult(app.repo)
        audit = audit_embeddings(app, sample=1, k=3)
        report = verify_cutover(app, sample=1, k=3, min_recall=0.95)
        row, audit_row = report["tenants"][0], audit["tenants"][0]
        self.assertEqual((report["status"], row["ready"]), ("blocked", False))
        for key in ("relics", "embedded", "coverage", "recall", "dim", "model"):
            self.assertEqual(row[key], audit_row[key])
        self.assertEqual(len(row["reasons"]), 1)
        self.assertTrue(row["reasons"][0].startswith("recall "))
        self.assertIn("< 0.95", row["reasons"][0])
        self.assertEqual(report["reasons"], row["reasons"])


class CutoverCliTests(unittest.TestCase):
    def _seed(self, app, tenant=None, count=3):
        token = set_principal({"tenant_id": tenant}) if tenant else None
        try:
            character = app.create_character({
                "name": "Aurelia", "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.", "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            })
            conversation = app.create_conversation({"character_id": character["id"]})
            for index in range(count):
                app.post_message(
                    conversation["id"], {"text": "I prefer tea number %d." % index}
                )
        finally:
            if token is not None:
                reset_principal(token)

    def _run(self, arguments, seed=0, delete_one=False, tenant=None):
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            env = {
                "LARES_DATABASE_URL": "sqlite:///" + os.path.join(directory, "x.sqlite3")
            }
            if seed or tenant:
                from lares.config import Config
                from lares.factory import build_app

                with patch.dict(os.environ, env, clear=False):
                    app = build_app(Config.from_env())
                    try:
                        if seed:
                            self._seed(app, count=seed)
                        if delete_one:
                            ids = sorted(
                                memory.id
                                for memory in app.repo.list_memories(
                                    include_all=False, tenant_id="default"
                                )
                            )
                            app.repo.delete_embeddings([ids[0]])
                        if tenant:
                            self._seed(app, tenant=tenant, count=2)
                    finally:
                        app.repo.close()
            with patch.dict(os.environ, env, clear=False), \
                    contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = cli.main(["embeddings", "cutover"] + arguments)
        return code, out.getvalue(), err.getvalue()

    def test_exit_codes_json_human_and_tenant_filter(self):
        code, output, _ = self._run(["--json"])
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(report["status"], "no_data")
        self.assertEqual(
            (report["model"], report["index_mode"], report["min_recall"]),
            ("deterministic-hash-256", "json", 0.95),
        )
        self.assertEqual((report["tenants"], report["reasons"]), ([], []))
        code, output, _ = self._run(["--json"], seed=3)
        self.assertEqual(code, 0)
        report = json.loads(output)
        row = report["tenants"][0]
        self.assertEqual(report["status"], "ready")
        self.assertEqual(
            (row["tenant_id"], row["coverage"], row["recall"], row["ready"]),
            ("default", 1.0, 1.0, True),
        )
        code, output, error = self._run([], seed=2, delete_one=True)
        self.assertEqual(code, 1)
        self.assertIn("status: blocked", output)
        self.assertIn("0.5000", output)
        self.assertIn("coverage 0.5 < 1.0", error)
        code, output, _ = self._run(
            ["--tenant", "t2", "--json"], seed=2, delete_one=True, tenant="t2"
        )
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(report["status"], "ready")
        self.assertEqual([row["tenant_id"] for row in report["tenants"]], ["t2"])
        self.assertEqual(report["tenants"][0]["coverage"], 1.0)
        self.assertEqual(self._run(["--k", "0"])[0], 2)
        self.assertEqual(self._run(["--sample", "-1"])[0], 2)


class AuditEmbeddingsCliTests(unittest.TestCase):
    def _run(self, arguments, seed=0):
        out = io.StringIO()
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lares.sqlite3")
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            if seed:
                from lares.config import Config
                from lares.factory import build_app

                with patch.dict(os.environ, env, clear=False):
                    app = build_app(Config.from_env())
                    try:
                        character = app.create_character(
                            {
                                "name": "Aurelia",
                                "description": "A quiet archivist.",
                                "system_prompt": "You are Aurelia.",
                                "greeting": "You're back.",
                                "canon": ["Aurelia keeps the ledger."],
                            }
                        )
                        conversation = app.create_conversation(
                            {"character_id": character["id"]}
                        )
                        for index in range(seed):
                            app.post_message(
                                conversation["id"],
                                {"text": "I prefer tea number %d." % index},
                            )
                    finally:
                        app.repo.close()
            with patch.dict(os.environ, env, clear=False), \
                    contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = cli.main(["audit", "embeddings"] + arguments)
        return code, out.getvalue(), err.getvalue()

    def test_an_empty_database_is_no_data_and_exits_zero(self):
        code, output, _ = self._run(["--json"])
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(report["status"], "no_data")
        self.assertIsNone(report["coverage"])
        self.assertIsNone(report["dim"])
        self.assertEqual(report["model"], "deterministic-hash-256")
        self.assertEqual(report["index_mode"], "json")
        self.assertEqual(report["relics"], 0)

    def test_a_seeded_database_reports_coverage_and_recall(self):
        code, output, _ = self._run(["--json"], seed=3)
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["relics"], 3)
        self.assertEqual(report["embedded"], 3)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["recall"], 1.0)
        row = report["tenants"][0]
        self.assertEqual(row["tenant_id"], "default")
        self.assertEqual(row["coverage"], 1.0)

    def test_a_below_threshold_tenant_exits_one_and_is_named(self):
        code, output, err = self._run(
            ["--json", "--min-recall", "1.01"], seed=3
        )
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output)["status"], "ok")
        self.assertIn("default", err)
        self.assertIn("recall", err)

    def test_no_data_never_fails_the_threshold(self):
        code, output, _ = self._run(["--json", "--min-recall", "1.01"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["status"], "no_data")

    def test_invalid_arguments_exit_two(self):
        self.assertEqual(self._run(["--k", "0"])[0], 2)
        self.assertEqual(self._run(["--sample", "-1"])[0], 2)
