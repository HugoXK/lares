import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import test_outbox
from test_experiments import _experiment_payload
from test_outbox import AdapterFailureContract, event
from test_repository import (
    DeliveryContract,
    DeliveryInsertRaceContract,
    PersonaVersionContract,
    RepositoryContract,
    ShareContract,
)

from lares import apikeys
from lares.app import App
from lares.audit import verify_chain
from lares.config import Config
from lares.errors import BadRequest
from lares.factory import build_raw_repository
from lares.migrations import (
    POSTGRES_MIGRATION_STEPS,
    apply_schema_repair,
    migration_checksum_verdict,
    schema_repair_plan,
)
from lares.postgres import (
    PoolTimeout,
    PostgresRepository,
    _ConnectionPool,
    embedding_index_ddl,
    pool_settings,
    upsert_sql,
)
from lares.repository import (
    SCHEMA_VERSION,
    InMemoryRepository,
    PersonaExperimentNotFound,
    PersonaPatchConflict,
    _json_references_user,
)
from lares.store import create_key_record, revoke_key
from lares.tracing import TraceCollector, current_collector, new_trace_id

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")
ROOT = Path(__file__).resolve().parents[1]
TURN = "conv-1:1"


class UpsertSqlTests(unittest.TestCase):
    def test_single_column_conflict(self):
        sql = upsert_sql("characters", ("id", "name"), "id")
        self.assertIn("ON CONFLICT (id)", sql)
        self.assertIn("DO UPDATE SET name = EXCLUDED.name", sql)

    def test_composite_conflict_is_not_double_wrapped(self):
        sql = upsert_sql(
            "blocks",
            ("tenant_id", "user_id", "target_id", "created_at"),
            ("tenant_id", "user_id", "target_id"),
        )
        self.assertIn("ON CONFLICT (tenant_id, user_id, target_id)", sql)
        self.assertNotIn("((", sql)
        self.assertIn("created_at = EXCLUDED.created_at", sql)
        self.assertNotIn("tenant_id = EXCLUDED.tenant_id", sql)

    def test_parenthesized_conflict_string_is_normalized(self):
        sql = upsert_sql("pairs", ("a", "b", "c"), "(a, b)")
        self.assertIn("ON CONFLICT (a, b)", sql)
        self.assertNotIn("((", sql)

    def test_conflict_only_columns_do_nothing(self):
        sql = upsert_sql("pairs", ("a", "b"), ("a", "b"))
        self.assertTrue(sql.endswith("DO NOTHING"))


class EmbeddingIndexPlanTests(unittest.TestCase):
    def test_hnsw_plan_matches_the_read_cast(self):
        name, ddl = embedding_index_ddl(3)
        self.assertEqual(name, "idx_memory_embeddings_hnsw_3")
        self.assertIn("CREATE INDEX CONCURRENTLY IF NOT EXISTS", ddl)
        self.assertIn('("vector"::vector(3)) vector_cosine_ops', ddl)
        self.assertIn("WHERE embedding_dim = 3", ddl)
        self.assertIn("USING hnsw", ddl)
        self.assertIn("WITH (m = 16, ef_construction = 64)", ddl)

    def test_hnsw_plan_honours_the_tuning_knobs(self):
        _, ddl = embedding_index_ddl(
            1536, m=32, ef_construction=128
        )
        self.assertIn("WITH (m = 32, ef_construction = 128)", ddl)

    def test_ivfflat_takes_a_lists_hint(self):
        name, ddl = embedding_index_ddl(768, kind="ivfflat", lists=64)
        self.assertEqual(name, "idx_memory_embeddings_ivfflat_768")
        self.assertIn("USING ivfflat", ddl)
        self.assertIn("WITH (lists = 64)", ddl)
        # The HNSW-only knobs are ignored rather than rendered into IVFFlat.
        _, ignored = embedding_index_ddl(
            768, kind="ivfflat", lists=64, m=0, ef_construction=0
        )
        self.assertEqual(ignored, ddl)

    def test_a_non_concurrent_plan_omits_the_keyword(self):
        _, ddl = embedding_index_ddl(3, concurrent=False)
        self.assertNotIn("CONCURRENTLY", ddl)

    def test_bad_knobs_are_refused(self):
        for call in (
            lambda: embedding_index_ddl(0),
            lambda: embedding_index_ddl(2001),
            lambda: embedding_index_ddl(3, kind="flat"),
            lambda: embedding_index_ddl(3, kind="ivfflat", lists=0),
            lambda: embedding_index_ddl(3, kind="ivfflat", lists=40000),
            lambda: embedding_index_ddl(3, tenant_id=""),
            lambda: embedding_index_ddl(3, tenant_id="   "),
            lambda: embedding_index_ddl(3, m=1),
            lambda: embedding_index_ddl(3, m=101),
            lambda: embedding_index_ddl(3, ef_construction=3),
            lambda: embedding_index_ddl(3, ef_construction=1001),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_a_tenant_plan_is_named_after_the_digest_and_filtered_by_tenant(self):
        digest = hashlib.sha256(b"t1").hexdigest()[:12]
        name, ddl = embedding_index_ddl(1536, tenant_id="t1")
        self.assertEqual(
            name, f"idx_memory_embeddings_hnsw_1536_t{digest}"
        )
        self.assertIn(
            "WHERE tenant_id = 't1' AND embedding_dim = 1536", ddl
        )
        self.assertIn('("vector"::vector(1536)) vector_cosine_ops', ddl)
        self.assertIn("USING hnsw", ddl)

    def test_a_tenant_quote_cannot_break_the_predicate(self):
        name, ddl = embedding_index_ddl(3, tenant_id="t'1")
        digest = hashlib.sha256(b"t'1").hexdigest()[:12]
        self.assertEqual(name, f"idx_memory_embeddings_hnsw_3_t{digest}")
        self.assertIn(
            "WHERE tenant_id = 't''1' AND embedding_dim = 3", ddl
        )
        self.assertNotIn("tenant_id = 't'1'", ddl)

    def test_a_tenant_ivfflat_plan_keeps_the_lists_hint(self):
        name, ddl = embedding_index_ddl(
            768, tenant_id="t1", kind="ivfflat", lists=64
        )
        self.assertIn("USING ivfflat", ddl)
        self.assertIn("WITH (lists = 64)", ddl)
        self.assertIn("tenant_id = 't1'", ddl)
        self.assertTrue(name.startswith("idx_memory_embeddings_ivfflat_768_t"))

    def test_the_global_plan_stays_as_it_was(self):
        name, ddl = embedding_index_ddl(3)
        self.assertEqual(name, "idx_memory_embeddings_hnsw_3")
        self.assertNotIn("tenant_id", ddl)
        self.assertTrue(ddl.endswith("WHERE embedding_dim = 3"))


ERASED_TABLES = (
    "memory_embeddings",
    "events",
    "messages",
    "conversations",
    "memories",
    "relationships",
    "transactions",
    "moderation_logs",
    "subscriptions",
    "proactive_events",
)


class _FaultyCursor:
    """Cursor proxy that raises on one DELETE and delegates everything else."""

    def __init__(self, real, fail_on):
        self._real = real
        self._fail_on = fail_on

    def execute(self, sql, *args, **kwargs):
        if isinstance(sql, str) and self._fail_on in sql:
            raise RuntimeError("injected failure at messages delete")
        return self._real.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._real.close()
        return False


class _FaultyConnection:
    """Connection proxy handing out faulty cursors while keeping transactions."""

    def __init__(self, real, fail_on):
        self._real = real
        self._fail_on = fail_on

    def cursor(self, *args, **kwargs):
        return _FaultyCursor(self._real.cursor(*args, **kwargs), self._fail_on)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _PausingCursor:
    """Cursor proxy that pauses before one exact statement."""

    def __init__(self, real, target, entered, release):
        self._real = real
        self._target = target
        self._entered = entered
        self._release = release

    def execute(self, sql, *args, **kwargs):
        if isinstance(sql, str) and sql == self._target:
            self._entered.set()
            if not self._release.wait(10):
                raise RuntimeError("paused statement was never released")
        return self._real.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._real.close()
        return False


class _PausingConnection:
    """Connection proxy handing out pausing cursors while keeping transactions."""

    def __init__(self, real, target, entered, release):
        self._real = real
        self._target = target
        self._entered = entered
        self._release = release

    def cursor(self, *args, **kwargs):
        return _PausingCursor(
            self._real.cursor(*args, **kwargs),
            self._target,
            self._entered,
            self._release,
        )

    def __getattr__(self, name):
        return getattr(self._real, name)


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresRepositoryTests(
    RepositoryContract, DeliveryContract, DeliveryInsertRaceContract,
    PersonaVersionContract, ShareContract, unittest.TestCase
):
    def make_repo(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        repository.reset()
        return repository

    def test_a_paused_transition_serialises_with_dsar_erase(self):
        repo, entered, release, applied = self.make_repo(), threading.Event(), threading.Event(), []
        self.addCleanup(repo.close)
        repo.save_relationship({"character_id": "c_dsar", "user_id": "u_dsar", "trust": 0.5, "intimacy": 0.2, "updated_at": 1.0})
        # Built before the transition starts: a later constructor would run
        # migration DDL that queues behind the paused transaction instead.
        second, erased, waiting, passed = PostgresRepository(DSN), {}, threading.Event(), threading.Event()
        original = repo.save_relationship
        def pause(row):
            entered.set()
            self.assertTrue(release.wait(10), "transition was never released")
            original(row)
        repo.save_relationship = pause
        worker = threading.Thread(target=lambda: applied.append(repo.apply_transition(
            "c_dsar", "u_dsar", "vulnerability", 1, now=1000.0)[0].applied))
        worker.start()
        self.assertTrue(entered.wait(10), "transition never started")
        def erase():
            lock = second._lock_subject
            second._lock_subject = lambda user: (waiting.set(), lock(user), passed.set())
            try:
                erased.update(second.hard_delete_user_data("u_dsar"))
            finally:
                second.close()
        eraser = threading.Thread(target=erase)
        eraser.start()
        self.assertTrue(waiting.wait(10), "DSAR never reached the subject lock")
        self.assertFalse(passed.wait(1.0), "DSAR erase passed the subject lock while the transition was paused")
        self.assertTrue(eraser.is_alive(), "DSAR erase interleaved with transition")
        release.set()
        worker.join(10)
        eraser.join(10)
        self.assertEqual((applied, repo.get_relationship("c_dsar", "u_dsar"),
                          repo.list_relationship_events("c_dsar", "u_dsar"),
                          erased.get("relationships")), ([True], None, [], 2))

    def test_concurrent_patch_apply_keeps_one_reviewed_result(self):
        first = self.repo
        second = PostgresRepository(DSN)
        self.addCleanup(second.close)
        character_id = "chr_patch_race_postgres"
        base = first.save_persona_version(
            character_id=character_id, spec={"voice": "dry"})
        warm = first.preview_persona_patch(
            character_id, base["id"], {"voice": "warm"})
        cold = first.preview_persona_patch(
            character_id, base["id"], {"voice": "cold"})

        # Pause each connection after it has checked the current base and
        # before it inserts. Without a per-character lock both pass the check,
        # then both insert different 1.0.1 rows. With the lock, only the winner
        # reaches the barrier; its 2s timeout lets it commit and the other
        # re-checks the now-moved base.
        gate = threading.Barrier(2)

        def pause_after_preview(repo):
            original = repo._patch_preview

            def wrapped(*args, **kwargs):
                preview = original(*args, **kwargs)
                try:
                    gate.wait(timeout=2.0)
                except threading.BrokenBarrierError:
                    pass
                return preview

            repo._patch_preview = wrapped

        pause_after_preview(first)
        pause_after_preview(second)
        results, errors = [], []
        start = threading.Barrier(2)

        def worker(repo, patch, reviewed_hash):
            try:
                start.wait(timeout=5)
                results.append(repo.apply_persona_patch(
                    character_id, base["id"], patch,
                    reviewed_hash=reviewed_hash))
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=worker,
                             args=(first, {"voice": "warm"},
                                   warm["reviewed_hash"])),
            threading.Thread(target=worker,
                             args=(second, {"voice": "cold"},
                                   cold["reviewed_hash"])),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)

        self.assertEqual(len(results), 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], PersonaPatchConflict)
        rows = first.list_persona_versions(character_id)
        self.assertEqual([row["semver"] for row in rows], ["1.0.0", "1.0.1"])
        self.assertEqual(rows[0]["spec"], {"voice": "dry"})
        self.assertEqual(rows[1]["id"], results[0]["id"])

    def test_index_mode_reports_json_or_pgvector(self):
        # #461: the mode is reported by the adapter's own probe, so this runs
        # on a plain server (json) and on a pgvector server (pgvector) without
        # either being a silent skip.
        mode = self.repo.embedding_index_mode()
        self.assertIn(mode, ("json", "pgvector"))

    def test_ensure_embedding_index_reports_the_mode(self):
        # The plan is exercised on both servers: a plain Postgres must say it
        # has no ANN, and a pgvector server must create (or find) the same
        # partial index the reader casts to.
        result = self.repo.ensure_embedding_index(3)
        self.assertIsNone(result["tenant_id"])
        if self.repo.embedding_index_mode() == "pgvector":
            self.assertEqual(result["mode"], "pgvector")
            self.assertEqual(result["index"], "idx_memory_embeddings_hnsw_3")
            self.assertEqual(result["dimension"], 3)
            again = self.repo.ensure_embedding_index(3)
            self.assertFalse(again["created"])
            self.assertEqual(again["reason"], "index already present")
        else:
            self.assertEqual(result["mode"], "json")
            self.assertFalse(result["created"])
            self.assertIn("not installed", result["reason"])

    def test_a_tenant_index_is_created_alone_and_leaves_the_global_one(self):
        # #860: a large tenant may build its own partial index. The global
        # index must survive that build, and the tenant index must be the one
        # pg_indexes reports, with the tenant filter in its definition.
        global_result = self.repo.ensure_embedding_index(3)
        result = self.repo.ensure_embedding_index(3, tenant_id="t1")
        self.assertEqual(result["tenant_id"], "t1")
        self.assertEqual(result["dimension"], 3)
        if self.repo.embedding_index_mode() == "pgvector":
            digest = hashlib.sha256(b"t1").hexdigest()[:12]
            expected = f"idx_memory_embeddings_hnsw_3_t{digest}"
            self.assertEqual(result["mode"], "pgvector")
            self.assertEqual(result["index"], expected)
            self.assertTrue(result["created"] or result["rebuilt"])
            row = self.repo._fetchone(
                "SELECT pg_indexes.indexdef AS definition, "
                "i.indisvalid AS valid "
                "FROM pg_indexes "
                "JOIN pg_class c ON c.relname = pg_indexes.indexname "
                "JOIN pg_index i ON i.indexrelid = c.oid "
                "WHERE pg_indexes.indexname = ?",
                (expected,),
            )
            self.assertIsNotNone(row)
            self.assertTrue(row["valid"])
            self.assertIn("tenant_id = 't1'", row["definition"])
            self.assertIn("embedding_dim = 3", row["definition"])
            self.assertEqual(row["definition"].count("tenant_id"), 1)
            # The build did not drop the global index, and the tenant index is
            # not what the global check would find.
            global_row = self.repo._fetchone(
                "SELECT i.indisvalid AS valid FROM pg_index i "
                "JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE c.relname = ?",
                ("idx_memory_embeddings_hnsw_3",),
            )
            self.assertIsNotNone(global_row)
            self.assertTrue(global_row["valid"])
            self.assertEqual(global_result["tenant_id"], None)
            again = self.repo.ensure_embedding_index(3, tenant_id="t1")
            self.assertFalse(again["created"])
            self.assertEqual(again["index"], expected)
        else:
            self.assertEqual(result["mode"], "json")
            self.assertFalse(result["created"])
            self.assertIsNone(result["index"])
            self.assertIn("not installed", result["reason"])

    def test_pgvector_orders_by_cosine_distance(self):
        # The ordering must equal the exact scan built from the same fixture,
        # whichever path answers: on a plain server the JSON path is compared,
        # on a pgvector server ``<=>`` is. The expected order is recomputed
        # here, so neither path can pass by agreeing with itself.
        fixture = {
            "mem_pg_a": [1.0, 0.0, 0.0],
            "mem_pg_b": [0.0, 1.0, 0.0],
            "mem_pg_c": [0.8, 0.6, 0.0],
            "mem_pg_d": [-1.0, 0.0, 0.0],
            "mem_pg_e": [0.2, -0.9, 0.1],
            "mem_pg_f": [0.0, 0.0, 1.0],
        }
        self._seed_vectors("chr_pg_scan", fixture)
        query = [0.9, 0.4, 0.1]
        expected = []
        for memory_id, vector in fixture.items():
            dot = sum(a * b for a, b in zip(query, vector))
            norm = (sum(a * a for a in query) ** 0.5) * (
                sum(b * b for b in vector) ** 0.5
            )
            expected.append((memory_id, dot / norm))
        expected.sort(key=lambda item: (-item[1], item[0]))

        ranked = self.repo.exact_embedding_scan("default", query, 6, model="model-a")
        self.assertEqual([row["memory_id"] for row in ranked], [m for m, _ in expected])
        for row, (_, score) in zip(ranked, expected):
            self.assertAlmostEqual(row["score"], score, places=6)

    def test_schema_version(self):
        # PostgresRepository inherits schema_version() but keeps its own
        # migration list; its v8 step creates the outbox (#3).
        self.assertEqual(self.repo.schema_version(), SCHEMA_VERSION)

    def test_a_takeover_loser_is_told_in_flight(self):
        # #235 review F2: the conditional UPDATE losing a race must not fall
        # through to replaying a row that is still in flight (status 0).
        digest = hashlib.sha256(b"{}").hexdigest()
        started = self.repo.begin_idempotency(
            "race-pg",
            "POST",
            "/v1/billing/coins",
            digest,
            ttl=3600,
            lease=0.05,
            owner="A",
        )
        self.assertEqual(started["outcome"], "owner")
        time.sleep(0.1)

        winner = self.repo._take_over_idempotency("race-pg", "B", time.time() + 60)
        self.assertEqual(winner["outcome"], "owner")
        loser = self.repo._take_over_idempotency("race-pg", "C", time.time() + 60)

        self.assertEqual(loser["outcome"], "in_flight")
        self.assertGreater(loser["retry_after"], 0)
        self.assertEqual(self.repo.get_idempotency("race-pg")["state"], "in_flight")

    def test_db_check_reports_postgres_without_sqlite_vocabulary(self):
        # #213 B1: the CLI probe `getattr(repository, "schema_status")` found
        # the SQLite method through inheritance and crashed on sqlite_master.
        # No test built a Postgres repository through the CLI before this one.
        import contextlib
        import io
        from unittest import mock

        from lares import cli

        buffer = io.StringIO()
        with mock.patch.dict(
            os.environ, {"LARES_DATABASE_URL": DSN}, clear=False
        ), contextlib.redirect_stdout(buffer):
            code = cli.main(["db", "check"])

        output = buffer.getvalue()
        self.assertEqual(code, 0, output)
        self.assertIn(f"'schema_version': {SCHEMA_VERSION}", output)
        self.assertIn(f"'latest_version': {SCHEMA_VERSION}", output)
        self.assertIn("'pending_steps': 0", output)
        self.assertIn("'outbox_tables': ['outbox', 'outbox_consumers']", output)
        self.assertIn("'stats':", output)
        self.assertNotIn("sqlite_master", output)

    def faulty_connection(self, real, fail_on):
        return _FaultyConnection(real, fail_on)

    def install_faulty_connection(self, repo, fail_on):
        # A pool has no single attribute to swap: change how new connections
        # are made and drop the idle ones, so nothing predates the injection.
        pool = repo._connections
        make = pool._connect
        pool.recycle(lambda: self.faulty_connection(make(), fail_on))
        return lambda: pool.recycle(make)

    def install_pausing_connection(self, repo, target, entered, release):
        pool = repo._connections
        make = pool._connect
        pool.recycle(
            lambda: _PausingConnection(make(), target, entered, release)
        )
        return lambda: pool.recycle(make)

    def count_rows(self, table):
        row = self.repo._fetchone(f"SELECT COUNT(*) AS n FROM {table}")
        return int((row or {})["n"])

    # ------------------------------------------------------------------ DSAR
    def _table_counts(self):
        counts = {}
        for table in ERASED_TABLES:
            row = self.repo._fetchone(f"SELECT COUNT(*) AS n FROM {table}")
            counts[table] = int((row or {}).get("n") or 0)
        return counts

    def _seed_dsar_user(self, user_id):
        from lares.app import App

        app = App(repository=self.repo)
        character = app.create_character(
            {
                "name": "Aurelia", "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.", "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": user_id}
        )
        app.post_message(conversation["id"], {"text": "I prefer tea over coffee."})
        app.buy_coins({"user_id": user_id, "amount": 4.99})
        app.report(
            {
                "content_type": "message",
                "content_id": "m1",
                "reporter_id": user_id,
                "reason": "spam",
            }
        )
        return conversation

    @staticmethod
    def _marker(user_id):
        return {
            "type": "dsar.erased", "payload": {"user_id": user_id},
            "session_id": None, "created_at": 1.0,
        }

    def test_hard_delete_writes_marker_in_the_same_transaction(self):
        self._seed_dsar_user("u1")

        erased = self.repo.hard_delete_user_data("u1", marker=self._marker("u1"))

        counts = self._table_counts()
        for table in ERASED_TABLES:
            if table == "events":
                self.assertEqual(counts[table], 1, table)
            else:
                self.assertEqual(counts[table], 0, table)

        events = self.repo.list_events(limit=10)
        self.assertEqual([event["type"] for event in events], ["dsar.erased"])
        self.assertEqual(events[0]["payload"]["user_id"], "u1")
        self.assertEqual(events[0]["payload"]["erased"], erased)

    def test_hard_delete_rolls_back_when_a_delete_fails(self):
        self._seed_dsar_user("u1")
        before = self._table_counts()

        restore = self.install_faulty_connection(self.repo, "DELETE FROM messages")
        try:
            with self.assertRaises(RuntimeError):
                self.repo.hard_delete_user_data("u1", marker=self._marker("u1"))
        finally:
            restore()

        self.assertEqual(self._table_counts(), before)
        self.assertFalse(
            any(
                event["type"] == "dsar.erased"
                for event in self.repo.list_events(limit=10)
            )
        )

    def test_trace_committed_inside_erase_window_leaves_no_orphan(self):
        from lares.postgres import PostgresRepository

        conversation_id = "conv_603_race"
        self.repo.save_conversation(
            {
                "id": conversation_id,
                "character_id": "lar_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "default",
            }
        )
        # Build the writer before the erase pauses: a constructor runs
        # migration DDL that would queue behind the paused transaction.
        writer = PostgresRepository(DSN)
        self.addCleanup(writer.close)
        entered, release = threading.Event(), threading.Event()
        restore = self.install_pausing_connection(
            self.repo,
            "DELETE FROM conversations WHERE user_id = %s",
            entered,
            release,
        )
        errors = []

        def run_erase():
            try:
                self.repo.hard_delete_user_data("u1")
            except BaseException as error:  # pragma: no cover - failure path
                errors.append(error)

        eraser = threading.Thread(target=run_erase)
        eraser.start()
        self.assertTrue(entered.wait(10), "erase never reached conversation delete")
        trace = {
            "turn_id": conversation_id + ":1",
            "tenant_id": "default",
            "user_id": "u1",
            "conversation_id": conversation_id,
            "turn": 1,
            "trace_id": "e" * 32,
            "spans": [
                {
                    "name": "chat.turn",
                    "span_id": "f" * 16,
                    "attributes": {"tool.argument_preview": "inside erase window"},
                }
            ],
            "prompt_hash": "hash",
            "prompt_preview": "inside erase window",
            "status": "ok",
            "created_at": 1.0,
            "updated_at": 1.0,
        }
        committed = None
        visible_during_window = None
        try:
            committed = writer.merge_turn_trace_if_conversation_exists(trace)
            visible_during_window = [
                row["turn_id"] for row in writer.list_turn_traces(user_id="u1")
            ]
        finally:
            release.set()
            eraser.join(10)
            restore()

        self.assertFalse(eraser.is_alive(), "erase did not finish after release")
        self.assertEqual(errors, [])
        self.assertIsNotNone(committed)
        self.assertEqual(visible_during_window, [conversation_id + ":1"])
        self.assertEqual(writer.list_turn_traces(user_id="u1"), [])
        row = writer._fetchone(
            "SELECT COUNT(*) AS n FROM turn_traces WHERE conversation_id = %s",
            (conversation_id,),
        )
        self.assertEqual(int(row["n"]), 0)
        app = App(repository=writer)
        status, export = app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn("inside erase window", json.dumps(export))

    @staticmethod
    def _decoded(payload):
        return json.loads(payload) if isinstance(payload, str) else payload

    def test_hard_delete_erases_subject_outbox_rows(self):
        # The expected count is derived, never hard-coded: a traced turn now
        # writes one pointer-only `webhook.deliver` row per `_append_event`
        # call, and erase must sweep those pointers with the fixtures. A new
        # pointer or a new fixture would otherwise silently break the count.
        traced = []
        original = App._append_event

        def record(service, event_type, payload, **kwargs):
            collector = current_collector()
            if (
                collector is not None
                and getattr(collector, "enabled", False)
                and getattr(collector, "user_id", None)
            ):
                traced.append(event_type)
            return original(service, event_type, payload, **kwargs)

        with mock.patch.object(App, "_append_event", record):
            conversation = self._seed_dsar_user("u1")

        message_id = self.repo._fetchone(
            "SELECT id FROM messages WHERE conversation_id = %s LIMIT 1",
            (conversation["id"],),
        )["id"]
        fixtures = {
            "obx-u1": {"user_id": "u1"},
            "obx-u1-conv": {"user_id": "u2", "causation_id": message_id},
            "obx-u2": {"user_id": "u2"},
            "obx-u2-mention": {"user_id": "u2", "note": "u1 said hello"},
        }
        for event_id, payload in fixtures.items():
            self.repo.append_outbox_event(
                {
                    "id": event_id,
                    "type": "message.user",
                    "occurred_at": 1.0,
                    "payload": payload,
                }
            )
            self.repo.record_outbox_offset("probe", event_id)

        outbox = self.repo._fetchall(
            "SELECT id, type, payload, trace_id FROM outbox ORDER BY id"
        )
        pointers = [row for row in outbox if row["type"] == "webhook.deliver"]
        self.assertEqual(len(pointers), len(traced))
        self.assertTrue(pointers)
        trace = self.repo.get_turn_trace(conversation["id"] + ":1")
        self.assertIsNotNone(trace)
        for row in pointers:
            payload = self._decoded(row["payload"])
            self.assertEqual(set(payload), {"event_id", "user_id"})
            self.assertEqual(payload["user_id"], "u1")
            self.assertIsNotNone(self.repo.get_event(payload["event_id"]))
            self.assertEqual(row["trace_id"], trace["trace_id"])

        conversation_ids = [conversation["id"]]
        message_ids = [
            row["id"]
            for row in self.repo._fetchall(
                "SELECT id FROM messages WHERE conversation_id = %s",
                (conversation["id"],),
            )
        ]
        owned_ids = conversation_ids + message_ids
        expected = {
            row["id"]
            for row in outbox
            if _json_references_user(self._decoded(row["payload"]), "u1", owned_ids)
        }
        # The two fixtures plus every pointer the traced turn wrote.
        self.assertEqual(
            expected, {"obx-u1", "obx-u1-conv"} | {row["id"] for row in pointers}
        )

        erased = self.repo.hard_delete_user_data("u1", marker=self._marker("u1"))

        self.assertEqual(erased["outbox"], len(expected))
        remaining = {row["id"] for row in self.repo.list_outbox_events(limit=50)}
        self.assertEqual(remaining, {"obx-u2", "obx-u2-mention"})
        for event_id in expected:
            self.assertFalse(self.repo.outbox_offset_recorded("probe", event_id))
        for event_id in ("obx-u2", "obx-u2-mention"):
            self.assertTrue(self.repo.outbox_offset_recorded("probe", event_id))
        marker = self.repo.list_events(limit=10)[0]
        self.assertEqual(marker["payload"]["erased"]["outbox"], erased["outbox"])

    def test_reset_takes_subject_lock_so_erase_cannot_orphan_reset_event(self):
        from lares.postgres import PostgresRepository

        resetter = PostgresRepository(DSN)
        eraser = PostgresRepository(DSN)
        self.addCleanup(resetter.close)
        self.addCleanup(eraser.close)
        self.repo.save_relationship(
            {"character_id": "c_race", "user_id": "u_race", "trust": 0.7,
             "intimacy": 0.4, "tension": 0.3, "updated_at": 1000.0})

        paused = threading.Event()
        release = threading.Event()
        original_insert = resetter._insert_relationship_event

        def paused_insert(event):
            paused.set()
            if not release.wait(10):
                raise RuntimeError("reset pause timed out")
            return original_insert(event)

        resetter._insert_relationship_event = paused_insert
        reset_result = []
        reset_errors = []

        def run_reset():
            try:
                reset_result.append(resetter.reset_relationship(
                    "c_race", "u_race", confirmed=True, actor="operator",
                    reason="race reset", now=2000.0))
            except BaseException as error:  # pragma: no cover - failure path
                reset_errors.append(error)

        reset_thread = threading.Thread(target=run_reset)
        reset_thread.start()
        self.assertTrue(paused.wait(10), "reset never reached event insert")

        erase_entered = threading.Event()
        original_lock = eraser._lock_subject

        def lock_subject(user_id):
            erase_entered.set()
            return original_lock(user_id)

        eraser._lock_subject = lock_subject
        erase_errors = []

        def run_erase():
            try:
                eraser.hard_delete_user_data("u_race")
            except BaseException as error:  # pragma: no cover - failure path
                erase_errors.append(error)

        erase_thread = threading.Thread(target=run_erase)
        erase_thread.start()
        self.assertTrue(erase_entered.wait(10), "erase never started")
        time.sleep(0.2)
        release.set()
        reset_thread.join(10)
        erase_thread.join(10)

        self.assertFalse(reset_thread.is_alive())
        self.assertFalse(erase_thread.is_alive())
        self.assertEqual(reset_errors, [])
        self.assertEqual(erase_errors, [])
        self.assertEqual(len(reset_result), 1)
        self.assertIsNotNone(reset_result[0])
        self.assertIsNone(self.repo.get_relationship("c_race", "u_race"))
        self.assertEqual(
            self.repo.list_relationship_events("c_race", "u_race"), [])

    def test_prune_jobs_deletes_only_the_finished_rows(self):
        # #47: the retention sweep calls prune_jobs on every adapter, and the
        # inherited SQLite body reads ``_connection``, which this pool has not.
        self.repo.enqueue_job({"type": "noop", "status": "done"})
        self.repo.enqueue_job({"type": "noop", "status": "pending"})
        self.assertEqual(self.repo.prune_jobs(1e12), 1)
        # The second sweep finds the pending row still out of scope.
        self.assertEqual(self.repo.prune_jobs(1e12), 0)


def _postgres_repo():
    from lares.postgres import PostgresRepository

    repository = PostgresRepository(DSN)
    repository.reset()
    return repository


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresOutboxContract(
    test_outbox.EnvelopeTests, test_outbox.LeaseTests, test_outbox.FencingTests,
    AdapterFailureContract, unittest.TestCase,
):
    """The InMemory/SQLite outbox cases, widened by swapping the repo factory.

    No assertion is copied: every case above runs against Postgres through the
    same code path, with ``make_repo`` pointing at a reset Postgres repository.
    """

    make_repo = staticmethod(_postgres_repo)
    make_memory = staticmethod(InMemoryRepository)

    def test_append_rolls_back_with_the_caller_transaction(self):
        repo = _postgres_repo()
        try:
            with self.assertRaises(RuntimeError):
                with repo.transaction():
                    repo.append_outbox_event(event())
                    raise RuntimeError("caller failed")
            self.assertEqual(repo.list_outbox_events(limit=5), [])
        finally:
            repo.close()


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresClaimConcurrencyTests(unittest.TestCase):
    """The claim's only new semantic: ``FOR UPDATE SKIP LOCKED`` never waits."""

    ROWS = 40

    def _seed(self):
        repository = _postgres_repo()
        for index in range(self.ROWS):
            repository.append_outbox_event(
                {
                    "id": f"obx-{index:02d}",
                    "type": "outbox.test",
                    "occurred_at": 100.0 + index,
                    "payload": {"user_id": "u1", "seq": index},
                }
            )
        return repository

    def test_claim_skips_rows_locked_by_another_connection(self):
        import psycopg
        from psycopg.rows import dict_row

        repository = self._seed()
        self.addCleanup(repository.close)
        holder = psycopg.connect(DSN, row_factory=dict_row)
        self.addCleanup(holder.close)
        try:
            held = [
                row["id"]
                for row in holder.execute(
                    "SELECT id FROM outbox ORDER BY id LIMIT 10 FOR UPDATE"
                ).fetchall()
            ]
            self.assertEqual(len(held), 10)
            repository._execute("SET lock_timeout = '1500ms'")
            self.addCleanup(repository._execute, "SET lock_timeout = 0")

            claimed = repository.claim_outbox_events(
                "c1", limit=25, now=500.0, lease_seconds=60.0
            )

            claimed_ids = [row["id"] for row in claimed]
            self.assertEqual(len(claimed_ids), 25)
            self.assertEqual(set(claimed_ids) & set(held), set())
            self.assertTrue(all(row["attempts"] == 1 for row in claimed))
        finally:
            holder.rollback()

    def test_two_claimers_never_hold_the_same_row(self):
        from lares.postgres import PostgresRepository

        self._seed().close()
        repositories = [PostgresRepository(DSN), PostgresRepository(DSN)]
        for repository in repositories:
            self.addCleanup(repository.close)
        barrier = threading.Barrier(2)
        claimed = [[], []]

        def claim(slot):
            barrier.wait()
            claimed[slot].extend(
                repositories[slot].claim_outbox_events(
                    f"c{slot}", limit=25, now=500.0, lease_seconds=60.0
                )
            )

        threads = [
            threading.Thread(target=claim, args=(slot,)) for slot in (0, 1)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        first = {row["id"] for row in claimed[0]}
        second = {row["id"] for row in claimed[1]}
        self.assertEqual(first & second, set())
        self.assertEqual(len(first | second), self.ROWS)
        for rows in claimed:
            self.assertTrue(all(row["attempts"] == 1 for row in rows))


class PoolSettingsTests(unittest.TestCase):
    """The three knobs are validated once, and a bad value is refused (#57)."""

    def test_defaults_are_five_session_connections_with_a_five_second_wait(self):
        settings = pool_settings({})
        self.assertEqual(settings.size, 5)
        self.assertEqual(settings.timeout, 5.0)
        self.assertEqual(settings.mode, "session")
        self.assertIn("mode=session", settings.describe())

    def test_each_knob_is_read_from_its_environment_variable(self):
        settings = pool_settings(
            {
                "LARES_PG_POOL_SIZE": "9",
                "LARES_PG_POOL_TIMEOUT": "0.25",
                "LARES_PG_POOL_MODE": "TRANSACTION",
            }
        )
        self.assertEqual((settings.size, settings.timeout, settings.mode), (9, 0.25, "transaction"))

    def test_a_bad_size_is_refused_not_defaulted(self):
        for raw in ("0", "-2", "many"):
            with self.subTest(raw=raw):
                with self.assertRaises(BadRequest) as caught:
                    pool_settings({"LARES_PG_POOL_SIZE": raw})
                self.assertIn("LARES_PG_POOL_SIZE", str(caught.exception))

    def test_a_bad_timeout_is_refused(self):
        for raw in ("0", "-1", "soon"):
            with self.subTest(raw=raw):
                with self.assertRaises(BadRequest):
                    pool_settings({"LARES_PG_POOL_TIMEOUT": raw})

    def test_an_unknown_mode_is_refused_so_it_cannot_silently_fall_back(self):
        with self.assertRaises(BadRequest) as caught:
            pool_settings({"LARES_PG_POOL_MODE": "statement"})
        message = str(caught.exception)
        self.assertIn("LARES_PG_POOL_MODE", message)
        self.assertIn("session", message)
        self.assertIn("transaction", message)


class FakeConnection:
    """Enough of a psycopg connection for the pool: close, cursor, transaction."""

    def __init__(self):
        self.closed = False
        self.transactions = 0

    def close(self):
        self.closed = True

    @contextmanager
    def transaction(self):
        self.transactions += 1
        yield self

    @contextmanager
    def cursor(self):
        yield self

    def execute(self, *_args, **_kwargs):
        return None

    def commit(self):
        return None


class ConnectionPoolTests(unittest.TestCase):
    def pool(self, size=2, timeout=0.05, connect=None):
        created = []

        def factory():
            connection = FakeConnection()
            created.append(connection)
            return connection

        return _ConnectionPool(connect or factory, size, timeout), created

    def test_a_released_connection_is_reused_instead_of_opened_again(self):
        pool, created = self.pool(size=1)
        first = pool.acquire()
        pool.release(first)
        second = pool.acquire()
        self.assertIs(first, second)
        self.assertEqual(len(created), 1)

    def test_exhaustion_raises_pool_timeout_naming_the_size_and_wait(self):
        pool, _ = self.pool(size=1, timeout=0.02)
        pool.acquire()
        with self.assertRaises(PoolTimeout) as caught:
            pool.acquire()
        self.assertEqual(caught.exception.size, 1)
        self.assertIn("all 1 connections are in use", str(caught.exception))
        self.assertIn("LARES_PG_POOL_SIZE", str(caught.exception))

    def test_a_concurrent_waiter_gets_the_connection_when_it_is_released(self):
        pool, _ = self.pool(size=1, timeout=1.0)
        held = pool.acquire()
        handed = []

        def wait():
            connection = pool.acquire()
            handed.append(connection)
            pool.release(connection)

        thread = threading.Thread(target=wait)
        thread.start()
        time.sleep(0.05)
        pool.release(held)
        thread.join(2.0)
        self.assertEqual(handed, [held])

    def test_stats_report_what_is_in_use(self):
        pool, _ = self.pool(size=3)
        connection = pool.acquire()
        self.assertEqual(pool.stats()["in_use"], 1)
        self.assertEqual(pool.stats()["created"], 1)
        pool.release(connection)
        self.assertEqual(pool.stats()["in_use"], 0)

    def test_closing_the_pool_closes_idle_connections_and_refuses_new_ones(self):
        pool, created = self.pool(size=2)
        connection = pool.acquire()
        pool.release(connection)
        pool.close()
        self.assertTrue(created[0].closed)
        with self.assertRaises(RuntimeError):
            pool.acquire()


class LeaseTests(unittest.TestCase):
    """A transaction pins one connection, so a pool of size one cannot deadlock."""

    def repository(self, pool):
        repository = object.__new__(PostgresRepository)
        repository._lock = threading.RLock()
        repository._local = threading.local()
        repository._connections = pool
        repository._transaction_depth = 0
        return repository

    def pool(self):
        from lares.postgres import _ConnectionPool as Pool

        return Pool(FakeConnection, 1, 0.05)

    def test_nested_leases_inside_a_transaction_reuse_the_pinned_connection(self):
        repository = self.repository(self.pool())
        with repository._transaction_scope() as connection:
            with repository._lease() as inner:
                self.assertIs(inner, connection)
        self.assertEqual(repository._connections.stats()["in_use"], 0)

    def test_the_pin_is_released_when_the_block_raises(self):
        repository = self.repository(self.pool())
        with self.assertRaises(ValueError):
            with repository._transaction_scope():
                raise ValueError("boom")
        self.assertEqual(repository._connections.stats()["in_use"], 0)
        self.assertIsNone(getattr(repository._local, "connection", None))

    def test_a_second_transaction_after_the_first_still_gets_a_connection(self):
        repository = self.repository(self.pool())
        for _ in range(3):
            with repository._transaction_scope():
                pass
        self.assertEqual(repository._connections.stats()["in_use"], 0)


class _RecordingConnection(FakeConnection):
    """Fake connection that records each statement and returns fixed rows."""

    def __init__(self, rows=None):
        super().__init__()
        self.statements = []
        self.rows = list(rows or [])

    def execute(self, sql, params=None):
        self.statements.append((sql, params))

    def fetchall(self):
        return list(self.rows)


class EmbeddingReadPathTests(unittest.TestCase):
    def repository(self, mode, ef_search=40):
        connection = _RecordingConnection()
        repository = object.__new__(PostgresRepository)
        repository._lock = threading.RLock()
        repository._local = threading.local()
        repository._connections = _ConnectionPool(lambda: connection, 1, 0.05)
        repository._transaction_depth = 0
        repository._embedding_mode = mode
        repository._embedding_hnsw_ef_search = ef_search
        self.addCleanup(repository.close)
        return repository, connection

    def test_pgvector_scan_sets_ef_search_in_the_query_transaction(self):
        repository, connection = self.repository("pgvector", ef_search=77)
        repository.exact_embedding_scan(
            "tenant-a", [1.0, 0.0], 5, model="embed-1", ef_search=None
        )
        self.assertEqual(connection.transactions, 1)
        self.assertEqual(
            connection.statements[0][0], "SET LOCAL hnsw.ef_search = 77"
        )
        scan_sql, scan_params = connection.statements[1]
        self.assertIn("<=>", scan_sql)
        self.assertIn("ORDER BY distance ASC", scan_sql)
        self.assertEqual(scan_params[-1], 5)

    def test_pgvector_scan_honours_an_explicit_ef_search(self):
        repository, connection = self.repository("pgvector", ef_search=77)
        repository.exact_embedding_scan(
            "tenant-a", [1.0, 0.0], 5, model="embed-1", ef_search=25
        )
        self.assertEqual(connection.transactions, 1)
        self.assertEqual(
            connection.statements[0][0], "SET LOCAL hnsw.ef_search = 25"
        )

    def test_pgvector_scan_refuses_a_non_positive_ef_search(self):
        repository, connection = self.repository("pgvector", ef_search=77)
        for value in (0, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                repository.exact_embedding_scan(
                    "tenant-a", [1.0, 0.0], 5, model="embed-1", ef_search=value
                )
        self.assertEqual(connection.transactions, 0)
        self.assertEqual(connection.statements, [])

    def test_json_mode_scan_emits_no_hnsw_setting(self):
        repository, connection = self.repository("json", ef_search=77)
        self.assertEqual(
            repository.exact_embedding_scan(
                "tenant-a", [1.0, 0.0], 5, model="embed-1", ef_search=99
            ),
            [],
        )
        self.assertEqual(connection.transactions, 0)
        self.assertFalse(
            any("hnsw.ef_search" in sql for sql, _ in connection.statements)
        )

    def test_the_factory_passes_the_configured_query_knob(self):
        sentinel = object()
        with mock.patch(
            "lares.postgres.PostgresRepository", return_value=sentinel
        ) as adapter:
            built = build_raw_repository(
                Config(
                    database_url="postgresql://example/lares",
                    embedding_hnsw_ef_search=77,
                )
            )
        self.assertIs(built, sentinel)
        adapter.assert_called_once_with(
            "postgresql://example/lares",
            at_rest=None,
            embedding_hnsw_ef_search=77,
        )


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresAuditReplicaTests(unittest.TestCase):
    """``seq`` is global, so two replicas appending for two tenants must not collide.

    This is the probe from the #47 review, kept as a test: with a per-tenant
    advisory lock the two threads read the same ``MAX(seq)`` and the second
    insert dies on ``audit_ledger_pkey``. One instance cannot show it, because
    ``transaction()`` already serialises its own threads.
    """

    PER_TENANT = 20

    def test_two_replicas_do_not_collide_on_the_global_seq(self):
        from lares.postgres import PostgresRepository

        replicas = [PostgresRepository(DSN), PostgresRepository(DSN)]
        self.addCleanup(replicas[0].close)
        self.addCleanup(replicas[1].close)
        replicas[0].reset()
        self.addCleanup(replicas[0].reset)
        barrier = threading.Barrier(2)
        errors = []

        def append(repository, tenant):
            try:
                barrier.wait(timeout=30)
                for number in range(self.PER_TENANT):
                    repository.append_audit(
                        {
                            "tenant_id": tenant,
                            "event_type": "auth.failure",
                            "actor": "api",
                            "payload": {"n": number},
                        }
                    )
            except BaseException as error:  # pragma: no cover - failure path
                errors.append((tenant, type(error).__name__, str(error)))

        threads = [
            threading.Thread(target=append, args=(replicas[0], "alpha")),
            threading.Thread(target=append, args=(replicas[1], "beta")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=180)
        self.assertEqual(errors, [])
        rows = replicas[0].iter_audit()
        self.assertEqual(len(rows), 2 * self.PER_TENANT)
        self.assertEqual(len({row["seq"] for row in rows}), 2 * self.PER_TENANT)
        self.assertTrue(verify_chain(rows)["ok"], verify_chain(rows))
        for tenant in ("alpha", "beta"):
            export = replicas[0].iter_audit(tenant_id=tenant)
            self.assertEqual(len(export), self.PER_TENANT)
            report = verify_chain(export, allow_gaps=True)
            self.assertTrue(report["ok"], report)


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresApiKeyAuthTests(unittest.TestCase):
    """`api_keys` create/verify/revoke against Postgres (#7 DoD gap).

    The SQLite tests prove the logic; this proves the same rows survive the
    adapter's placeholders, JSON scope column and transaction boundaries. No
    DSN means a skip, and the `postgres integration` job is what actually runs
    it.
    """

    def setUp(self):
        repository = PostgresRepository(DSN)
        repository.reset()
        self.addCleanup(repository.close)
        self.repo = repository
        self.app = App(repository=repository)
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "personality": "Warm.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )

    def mint(self, **overrides):
        plaintext, minted = apikeys.mint_key("default", "pg", ("memory:read",))
        record = create_key_record(
            self.repo,
            tenant_id=minted["tenant_id"],
            key_prefix=minted["key_prefix"],
            key_hash=minted["key_hash"],
            scopes=minted["scopes"],
            key_id=minted["id"],
            now=minted["created_at"],
            **overrides,
        )
        return plaintext, record

    def memories(self, token):
        return self.app.dispatch(
            "GET",
            "/v1/characters/%s/memories" % self.character["id"],
            headers={"Authorization": "Bearer " + token},
        )

    def test_a_key_minted_in_postgres_authenticates_and_stamps_use(self):
        token, record = self.mint()
        status, payload = self.memories(token)
        self.assertEqual(status, 200, payload)
        row = self.repo._fetchone(
            "SELECT last_used_at FROM api_keys WHERE id = ?", (record["id"],)
        )
        self.assertIsNotNone(row["last_used_at"])

    def test_a_revoked_key_in_postgres_is_key_revoked(self):
        token, record = self.mint()
        self.assertEqual(self.memories(token)[0], 200)
        self.assertTrue(revoke_key(self.repo, tenant_id="default", key_id=record["id"]))
        status, payload = self.memories(token)
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "key_revoked")
        self.assertIn("revoked", payload["error"]["message"].lower())

    def test_an_expired_key_in_postgres_is_key_expired(self):
        token, _record = self.mint(expires_at=time.time() - 60)
        status, payload = self.memories(token)
        self.assertEqual(status, 401, payload)
        self.assertEqual(payload["error"]["code"], "key_expired")
        self.assertIn("expired", payload["error"]["message"].lower())


@unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresRepairContractTests(unittest.TestCase):
    """The same repair contract on the Postgres adapter."""

    def test_reopen_adopts_the_pre_ladder_outbox_step(self):
        # P01b-3 (#3): a database built by the flat baseline has the outbox
        # tables but no v8 row. Re-opening records v8 once its post-check
        # proves both tables exist; the checksum is the step's own text.
        repository = PostgresRepository(DSN)
        self.addCleanup(repository.close)
        repository._execute("DELETE FROM schema_migrations WHERE version = 8")
        repository.close()
        repository = PostgresRepository(DSN)
        self.addCleanup(repository.close)
        rows = {row["version"]: row["checksum"] for row in repository.recorded_migrations()}
        self.assertIn(8, rows)
        self.assertEqual(
            migration_checksum_verdict(8, rows[8], POSTGRES_MIGRATION_STEPS), "ok"
        )

    def test_missing_row_repair(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        self.addCleanup(repository.close)
        version = 5
        original = repository.recorded_migrations()
        self.assertTrue(original)
        try:
            # Postgres hashes its own SQL text, so the expected digest must come
            # from ``POSTGRES_MIGRATION_STEPS``: with the SQLite ladder the plan
            # reports stale checksums for versions ``db migrate`` had just called
            # ``ok`` (#8).
            plan = schema_repair_plan(repository, POSTGRES_MIGRATION_STEPS)
            self.assertEqual(plan["drift"], [])
            self.assertFalse(plan["unrepairable"])

            repository._execute(
                "DELETE FROM schema_migrations WHERE version = %s", (version,)
            )
            plan = schema_repair_plan(repository, POSTGRES_MIGRATION_STEPS)
            finding = [item for item in plan["drift"] if item["version"] == version][0]
            self.assertEqual(finding["kind"], "missing_row")
            self.assertTrue(finding["repairable"])
            result = apply_schema_repair(
                repository, plan, steps_map=POSTGRES_MIGRATION_STEPS
            )
            self.assertEqual(result["after"]["drift"], [])
        finally:
            repository._execute(
                "DELETE FROM schema_migrations WHERE version = %s", (version,)
            )
            for row in original:
                repository.record_migration_row(
                    row["version"], "", row["checksum"] or "", 0.0
                )


if __name__ == "__main__":
    unittest.main()


class _TraceDropCounter:
    """Collects counter calls so a test can see *why* a trace was dropped."""

    def __init__(self):
        self.records = []

    def inc(self, name, labels=None, **kwargs):
        self.records.append((name, dict(labels or {})))


class SubjectLockSqlTests(unittest.TestCase):
    """#664: the Postgres subject lock is transaction-scoped and keyed by user."""

    class _Recorder:
        def __init__(self):
            self.calls = []

        def _fetchone(self, sql, params=()):
            self.calls.append((sql, tuple(params)))
            return None

    def test_the_lock_is_transaction_scoped_and_hashes_the_subject(self):
        recorder = self._Recorder()
        PostgresRepository._lock_subject(recorder, "u1")
        self.assertEqual(len(recorder.calls), 1)
        sql, params = recorder.calls[0]
        self.assertIn("pg_advisory_xact_lock", sql)
        self.assertIn("hashtext", sql)
        self.assertEqual(params, ("u1",))

    def test_no_lock_is_taken_without_a_subject(self):
        recorder = self._Recorder()
        PostgresRepository._lock_subject(recorder, None)
        self.assertEqual(recorder.calls, [])


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresEraseWindowTests(unittest.TestCase):
    """#664: the erase predicate travels with the trace insert, not a prior read."""

    TEXT = "The erased tool argument."

    def setUp(self):
        repository = PostgresRepository(DSN)
        repository.reset()
        self.addCleanup(repository.close)
        self.repository = repository
        self.app = App(repository=repository)
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )

    def test_erase_between_guard_and_write_does_not_store_trace(self):
        repository = self.repository
        app = self.app
        metrics = _TraceDropCounter()

        original = repository._user_erased_since
        self.addCleanup(setattr, repository, "_user_erased_since", original)
        fired = {"done": False}

        def stale_guard(user_id, created_at):
            answer = original(user_id, created_at)
            if not fired["done"]:
                fired["done"] = True
                status, _ = app.dispatch("POST", "/v1/dsar/u1/erase", {})
                self.assertEqual(status, 200)
            return answer

        repository._user_erased_since = stale_guard

        trace = TraceCollector(
            repository,
            turn_id="mcp:" + new_trace_id(),
            trace_id=new_trace_id(),
            tenant_id="default",
            user_id="u1",
            conversation_id=None,
            turn=0,
            metrics=metrics,
            clock=app.now,
            root_name="mcp.request",
        )
        with trace.span("tool.call", {"tool.argument_preview": self.TEXT}):
            pass

        record = trace.finish()

        self.assertTrue(fired["done"])
        # Refused by the sink, not swallowed as ``write_failed``.
        self.assertIn(
            ("lares_trace_dropped_total", {"reason": "user_erased"}),
            metrics.records,
        )
        self.assertIsNone(record)
        self.assertEqual(repository.list_turn_traces(user_id="u1"), [])

        status, export = app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn(self.TEXT, json.dumps(export))

    def test_v41_removes_orphan_traces_and_adds_the_cascade_foreign_key(self):
        from lares.postgres import PostgresRepository

        repository = self.repository
        repository.save_conversation(
            {
                "id": "conv_v41_live",
                "character_id": "lar_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "default",
            }
        )
        repository._execute(
            "ALTER TABLE turn_traces "
            "DROP CONSTRAINT IF EXISTS turn_traces_conversation_fk"
        )
        repository._execute("DELETE FROM schema_migrations WHERE version >= 41")
        columns = (
            "turn_id, tenant_id, user_id, conversation_id, turn, trace_id, "
            "spans_json, prompt_hash, prompt_preview, status, created_at, "
            "updated_at"
        )
        for turn_id, conversation_id, trace_id in (
            ("live:1", "conv_v41_live", "a" * 32),
            ("orphan:1", "conv_v41_missing", "b" * 32),
        ):
            repository._execute(
                "INSERT INTO turn_traces (" + columns + ") "
                "VALUES (?, 'default', 'u1', ?, 1, ?, '[]', 'hash', "
                "'user: hi', 'ok', 1.0, 1.0)",
                (turn_id, conversation_id, trace_id),
            )

        upgraded = PostgresRepository(DSN)
        self.addCleanup(upgraded.close)
        rows = upgraded._fetchall(
            "SELECT turn_id FROM turn_traces ORDER BY turn_id"
        )
        self.assertEqual([row["turn_id"] for row in rows], ["live:1"])
        constraint = upgraded._fetchone(
            "SELECT c.confdeltype FROM pg_constraint c "
            "JOIN pg_class t ON t.oid = c.conrelid "
            "WHERE c.conname = 'turn_traces_conversation_fk' "
            "AND t.relname = 'turn_traces'"
        )
        self.assertIsNotNone(constraint)
        self.assertEqual(constraint["confdeltype"], "c")
        recorded = upgraded._fetchone(
            "SELECT version FROM schema_migrations WHERE version = 41"
        )
        self.assertEqual(int(recorded["version"]), 41)


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresPersonaExperimentRaceTests(unittest.TestCase):
    """#822: concurrent identical defines must create and audit exactly once."""

    def test_concurrent_identical_create_records_one_decision(self):
        first = PostgresRepository(DSN)
        second = PostgresRepository(DSN)
        self.addCleanup(second.close)
        self.addCleanup(first.close)
        first.reset()
        self.addCleanup(first.reset)
        apps = [
            App(token="operator", auth_secret="secret", repository=repository)
            for repository in (first, second)
        ]
        admin = {"Authorization": "Bearer operator"}
        status, character = apps[0].dispatch(
            "POST", "/v1/characters", {"name": "Aurelia"}, admin
        )
        self.assertEqual(status, 201)
        path = f"/v1/characters/{character['id']}/experiments"
        body = _experiment_payload(first, character["id"])

        gate = threading.Barrier(2)

        def pause_after_missing(repository):
            original = repository.get_persona_experiment

            def wrapped(character_id, name):
                try:
                    return original(character_id, name)
                except PersonaExperimentNotFound:
                    try:
                        gate.wait(timeout=2.0)
                    except threading.BrokenBarrierError:
                        pass
                    raise

            repository.get_persona_experiment = wrapped

        for repository in (first, second):
            pause_after_missing(repository)

        responses = [None, None]
        errors = []
        start = threading.Barrier(2)

        def define(slot):
            try:
                start.wait(timeout=5)
                responses[slot] = apps[slot].dispatch(
                    "POST", path, body, admin
                )
            except BaseException as error:  # pragma: no cover - failure path
                errors.append((slot, type(error).__name__, str(error)))

        threads = [
            threading.Thread(target=define, args=(slot,)) for slot in (0, 1)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)

        self.assertEqual(errors, [])
        self.assertEqual([status for status, _ in responses], [201, 201])
        self.assertEqual(responses[0][1]["id"], responses[1][1]["id"])
        rows = first.list_persona_experiments(character["id"])
        self.assertEqual(len(rows), 1)
        decisions = [
            entry["payload"]
            for entry in first.list_events(event_type="decision.recorded")
            if entry["payload"].get("action") == "persona_experiment_created"
        ]
        self.assertEqual(len(decisions), 1)

POSTGRES_REPLAY_WORKER = r"""
import json
import sys

from lares.postgres import PostgresRepository
from lares.server import StreamReplay

dsn, raw = sys.argv[1], sys.argv[2]
config = json.loads(raw)
repo = PostgresRepository(dsn)
kwargs = {}
for key in ("max_frames", "max_turns", "ttl"):
    if key in config:
        kwargs[key] = config[key]
if "clock" in config:
    now = float(config["clock"])
    kwargs["clock"] = lambda: now
replay = StreamReplay(store=repo, **kwargs)

def seed(turn, tenant="default"):
    replay.open(tenant, turn)
    replay.append(tenant, turn, "meta", {"turn": 1})
    replay.append(tenant, turn, "chunk", {"text": "hello"})
    replay.append(tenant, turn, "done", {})

try:
    command = config["command"]
    if command == "seed":
        seed(config["turn"], config.get("tenant", "default"))
        result = {"ok": True}
    elif command == "resume":
        result = replay.resume(
            config["tenant"], config["turn"], int(config.get("after_seq", 0))
        )
    elif command == "open":
        replay.open(config["tenant"], config["turn"])
        replay.append(config["tenant"], config["turn"], "meta", {})
        result = {"ok": True}
    elif command == "drop":
        result = {
            "removed": replay.drop(config["tenant"], config["conversation"]),
        }
    else:
        raise SystemExit("unknown command: " + command)
finally:
    repo.close()
print(json.dumps(result))
"""


@unittest.skipUnless(
    DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres integration tests"
)
class PostgresTwoProcessReplayTests(unittest.TestCase):
    """The shared replay contract across two OS processes and a real Postgres.

    P07c-1 shipped its shared-window tests against ``SqliteRepository`` only.
    The card's Done-when asks for two server processes against one Postgres:
    each worker below is a separate interpreter with its own empty in-process
    window, so a resume that succeeds has come from the shared rows.
    """

    def setUp(self):
        from lares.postgres import PostgresRepository

        repo = PostgresRepository(DSN)
        try:
            repo.reset()
        finally:
            repo.close()

    def run_worker(self, **config):
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                POSTGRES_REPLAY_WORKER,
                DSN,
                json.dumps(config),
            ],
            cwd=str(ROOT),
            env=dict(os.environ, PYTHONPATH=str(ROOT)),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout.strip().splitlines()[-1])

    def seed(self, **overrides):
        config = {"command": "seed", "tenant": "default", "turn": TURN}
        config.update(overrides)
        return self.run_worker(**config)

    def resume(self, **overrides):
        config = {
            "command": "resume",
            "tenant": "default",
            "turn": TURN,
            "after_seq": 0,
        }
        config.update(overrides)
        return self.run_worker(**config)

    def test_a_second_process_replays_the_same_frames(self):
        self.seed()
        window = self.resume()
        self.assertEqual(window["status"], "frames")
        self.assertEqual(window["last_seq"], 3)
        self.assertEqual(
            [(seq, event) for seq, event, _ in window["frames"]],
            [(1, "meta"), (2, "chunk"), (3, "done")],
        )
        self.assertEqual(window["frames"][1][2], {"text": "hello"})
        self.assertEqual(
            "".join(frame[2].get("text", "") for frame in window["frames"]),
            "hello",
        )

    def test_a_second_process_mid_stream_resume_skips_delivered_prefix(self):
        self.seed()
        window = self.resume(after_seq=1)
        self.assertEqual(
            [(seq, event) for seq, event, _ in window["frames"]],
            [(2, "chunk"), (3, "done")],
        )

    def test_a_second_process_reports_a_trimmed_head_as_evicted(self):
        self.seed(max_frames=2)
        self.assertEqual(
            self.resume(max_frames=2),
            {"status": "evicted", "last_seq": 3},
        )

    def test_a_second_process_does_not_invent_unknown_turn_or_tenant(self):
        self.seed()
        self.assertEqual(self.resume(turn="ghost:1")["status"], "unknown")
        self.assertEqual(self.resume(tenant="t2")["status"], "unknown")

    def test_a_second_process_sees_ttl_expiry_as_unknown(self):
        self.seed(ttl=10, clock=1000.0)
        self.run_worker(
            command="open",
            tenant="default",
            turn="conv-2:1",
            ttl=10,
            clock=1100.0,
        )
        self.assertEqual(self.resume()["status"], "unknown")

    def test_a_second_process_drop_removes_shared_rows(self):
        self.seed()
        self.run_worker(
            command="drop", tenant="default", conversation="conv-1"
        )
        self.assertEqual(self.resume()["status"], "unknown")

