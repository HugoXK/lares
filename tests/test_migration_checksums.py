"""#224: every applied step records a checksum, and drift is loud but non-fatal."""

import contextlib
import io
import os
import sqlite3
import tempfile
import unittest
import uuid
from unittest import mock

from lares import cli
from lares.repository import (
    MIGRATION_STEPS,
    SCHEMA_VERSION,
    SqliteRepository,
    migration_checksum,
)

DSN = os.getenv("LARES_TEST_POSTGRES_DSN")


class ChecksumMigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")

    def test_fresh_database_records_and_verifies_every_step(self):
        repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        columns = [
            row[1]
            for row in repo._connection.execute(
                "PRAGMA table_info(schema_migrations)"
            )
        ]
        self.assertIn("checksum", columns)
        rows = repo._fetchall(
            "SELECT version, checksum FROM schema_migrations ORDER BY version"
        )
        self.assertEqual(
            [int(row["version"]) for row in rows],
            list(range(1, SCHEMA_VERSION + 1)),
        )
        self.assertEqual({len(row["checksum"]) for row in rows}, {64})
        self.assertEqual(
            [row["checksum"] for row in rows],
            [
                migration_checksum(MIGRATION_STEPS[n])
                for n in range(1, SCHEMA_VERSION + 1)
            ],
        )
        # #242 F2: that comparison is constant-vs-constant, so it stays green
        # while a real database drifts. Pin at least one literal digest: it can
        # only change by editing the frozen v1 SQL, which is a schema change
        # and must be a new version, never a quiet edit.
        self.assertEqual(
            rows[0]["checksum"],
            "43252364a9baae208c51894bd76c536120d9f483b365c37e78b004e89f11b56f",
        )
        # v11 (#38): the same F2 argument on the newest step. A literal digest
        # can only move by editing the frozen v11 DDL, which is a schema change
        # and must be a new version, never a quiet edit.
        self.assertEqual(
            rows[10]["checksum"],
            "eb4b14031207bf20fb951f14132e4a9040e24ac2f3bb9351a2e1aa6e48fd8baa",
        )
        # v13 (P05a-2, #7): same pin on ``api_keys``. The table's columns and
        # index are part of the auth path, so a drifted DDL must be a new step.
        self.assertEqual(
            rows[12]["checksum"],
            "0f566af2e853be92f9e0da08a2d2167a5a5f8d27c9a687c67b83a055f8f7e542",
        )
        # v14 (#53): webhook endpoints and deliveries, pinned for the same
        # reason: a drifted delivery table must be a new version.
        self.assertEqual(
            rows[13]["checksum"],
            "c80f28143aeaa70fffa71ce6ce1757a8c262ec0cfbf274cc101530b27e3d4cb5",
        )
        # v15 (#12/#11/#14): the memory timeline, write log and episodes step.
        self.assertEqual(
            rows[14]["checksum"],
            "56754ebc64e2233804efbe356f48e10909dea949024ab5f9de2294604feadedb",
        )
        # v16 (#58): job priority, dead-letter columns and their indexes.
        self.assertEqual(
            rows[15]["checksum"],
            "d2754794fd813b4390276df830b59db995009a9596aa8703ded0141a9640a37c",
        )
        # v21 (#3): the outbox tenant indexes. The newest version and the row
        # count move together; a step added without moving this pin fails here
        # first.
        self.assertEqual(
            rows[20]["checksum"],
            "66d714440f096f580e394f5fdbde77e6c486519303adc66593e194094ae50923",
        )
        self.assertEqual(
            rows[23]["checksum"],
            "d158cf962646cf3ad1949327e8c6c80c0707f9319d2619cd4a4f1847b1dd4cc5",
        )
        # v25 (#623): the tenant/model keyed embeddings rebuild.
        self.assertEqual(
            rows[24]["checksum"],
            "470b2c7387a167b437842b81558f411cf4b1a9d4b556b66e8b9c6a01b52d0570",
        )
        # v28 (#40/#710): the proactive inbox. The newest step is pinned by its
        # own literal so appending it cannot hide behind the independent
        # registry-only digest map.
        self.assertEqual(
            rows[27]["checksum"],
            "dc37bc77afe9752490f8f90a79d9e281a9856295279af1b87ca9e15810710ea6",
        )
        # v29 (#55): pending memory-tool approvals.
        self.assertEqual(
            rows[28]["checksum"],
            "6494fc54ab8f8ad5fc0a25c1b51da79619e02ba50027bdff9d5dd4bed753e93f",
        )
        # v30 (#34): the proactive decision/outcome ledger.
        self.assertEqual(rows[29]["checksum"], "ade4944eecdaf50f8a942979516344f18d373521ef831d3749cab11044296879")
        # v31 (#28): persona version history and the conversation pin.
        self.assertEqual(
            rows[30]["checksum"],
            "edaac9fa5ff697dda3b0669c9ea29fc714fcea5db4e7c5ee46d8032f803053aa",
        )
        # v32 (#30): the world, its facts, and the per-character knowledge edge.
        self.assertEqual(
            rows[31]["checksum"],
            "6146b277bec84904f21f888cd0beffd0096a202189eaf392eb94ed94aa363e9f",
        )
        # v33 (#29): relationship dimensions and the append-only event log.
        self.assertEqual(
            rows[32]["checksum"],
            "adeb44bfdca5b480ad7abe82852d3e79ea3f7964ce01828caa67a1ec7f3f8869",
        )
        self.assertEqual(len(rows), SCHEMA_VERSION)
        # v34 (#56): the replayable turn record. Pinned by its own literal so
        # appending it cannot hide behind the independent registry digest map.
        self.assertEqual(
            rows[33]["checksum"],
            "554247024aee9555e3f65e2f83b62dd2c3b6f2ccc22abc959deb0eb27b5d5cb2",
        )
        self.assertEqual(len(rows), SCHEMA_VERSION)
        # v35 (#47): the audit ledger chain, pinned by its own literal so
        # appending it cannot hide behind the registry digest map.
        self.assertEqual(
            rows[34]["checksum"],
            "a8eb0f651c8268599189964aa60788ab99e71804389e4f92d1084319852793e1",
        )
        self.assertEqual(len(rows), SCHEMA_VERSION)
        # v36 (#27): the voice exemplar bank.
        self.assertEqual(
            rows[35]["checksum"],
            "fc5f8ff8db0e49e9c853467e9a99dfa07941acea49e4a210b8b52012b24b5040",
        )
        self.assertEqual(len(rows), SCHEMA_VERSION)
        self.assertEqual(SCHEMA_VERSION, 42)
        # v37 (#46): the media quarantine store, pinned by its own literal so
        # appending it cannot hide behind the registry digest map.
        self.assertEqual(
            rows[36]["checksum"],
            "e164dacf38d93617bd853bef783d1d836fe86ec918b64ce60c9368ef2442bc1a",
        )
        # v38 (#46): the append-only media review chain.
        self.assertEqual(
            rows[37]["checksum"],
            "4308ede79826c53ded9ac3c28241eb0a72a01736885e3a5dc08f06d0f01e2265",
        )
        # v39 (#28): persona experiment definitions and exposure ledger.
        self.assertEqual(rows[38]["checksum"], "71518b957d1e2697b948c600c9978ef625ad4150fdad84ac69c13534751b73ab")
        # v40 (#33): the scene cast join table.
        self.assertEqual(rows[39]["checksum"], "367c87ba8624a40bf889a4d2d61ab926a0518fe22bd34aa6b64fdad468d1ef9a")
        # v41 (#603): the turn_traces conversation FK rebuild.
        self.assertEqual(rows[40]["checksum"], "c48ab26b1d3c3b34c2aae83f216531358e709a6a110589747dd3a1420b4c56e7")
        # v42 (#882): the FTS5 lexical index and its write-path triggers.
        self.assertEqual(rows[41]["checksum"], "247f8034e6ebf31f5f7fc408b47b649fe3dc7f4e85d4ae242a21fb1951f99d0f")


    def test_helper_hashes_the_executed_text_in_order(self):
        first = ("CREATE TABLE a (id INT);", "CREATE TABLE b (id INT);")
        self.assertEqual(
            migration_checksum(first),
            migration_checksum("\n".join(first)),
        )
        self.assertNotEqual(
            migration_checksum(("SELECT 1", "SELECT 2")),
            migration_checksum(("SELECT 2", "SELECT 1")),
        )
        self.assertNotEqual(
            migration_checksum((MIGRATION_STEPS[2][0],)),
            migration_checksum(MIGRATION_STEPS[2]),
        )

    def test_drift_is_loud_but_non_fatal(self):
        SqliteRepository(self.path).close()
        connection = sqlite3.connect(self.path)
        connection.execute(
            "UPDATE schema_migrations SET checksum = ? WHERE version = 1",
            ("0" * 64,),
        )
        connection.commit()
        connection.close()

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        lines = errors.getvalue().splitlines()
        self.assertEqual(len(lines), 1, errors.getvalue())
        self.assertEqual(
            lines[0],
            "schema drift: version 1 recorded {} expected {}".format(
                "0" * 64, migration_checksum(MIGRATION_STEPS[1])
            ),
        )
        verdicts = {
            row["version"]: row["checksum"]
            for row in repo.schema_status()["migrations"]
        }
        self.assertEqual(verdicts.pop(1), "drift")
        self.assertEqual(set(verdicts.values()), {"ok"})

        buffer = io.StringIO()
        with mock.patch.dict(
            os.environ,
            {"LARES_DATABASE_URL": "sqlite:///" + self.path},
            clear=False,
        ), contextlib.redirect_stdout(buffer):
            self.assertEqual(cli.main(["db", "check"]), 0)
        report = buffer.getvalue()
        self.assertIn(f"'schema_version': {SCHEMA_VERSION}", report)
        self.assertIn(f"'latest_version': {SCHEMA_VERSION}", report)
        self.assertIn("'pending_steps': 0", report)
        self.assertIn("'outbox_tables': ['outbox', 'outbox_consumers']", report)
        self.assertIn("'checksum': 'drift'", report)

    def test_legacy_null_rows_are_unverified_and_quiet(self):
        repo = SqliteRepository(self.path)
        repo._connection.execute("UPDATE schema_migrations SET checksum = NULL")
        repo._connection.commit()
        repo.close()

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        self.assertEqual(errors.getvalue(), "")
        self.assertEqual(
            [row["checksum"] for row in repo.schema_status()["migrations"]],
            ["unverified"] * SCHEMA_VERSION,
        )

    def test_existing_checksum_column_is_not_re_added(self):
        # A database whose column already exists skips the guarded ALTER; the
        # reopen must not record or report anything, and every row stays ``ok``.
        SqliteRepository(self.path).close()
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        self.assertEqual(errors.getvalue(), "")
        columns = [
            row[1]
            for row in repo._connection.execute(
                "PRAGMA table_info(schema_migrations)"
            )
        ]
        self.assertEqual(columns.count("checksum"), 1)
        verdicts = [row["checksum"] for row in repo.schema_status()["migrations"]]
        self.assertEqual(verdicts, ["ok"] * SCHEMA_VERSION)

    def test_empty_checksum_is_drift_not_unverified(self):
        SqliteRepository(self.path).close()
        connection = sqlite3.connect(self.path)
        connection.execute("UPDATE schema_migrations SET checksum = '' WHERE version = 3")
        connection.commit()
        connection.close()

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            repo = SqliteRepository(self.path)
        self.addCleanup(repo.close)

        expected = migration_checksum(MIGRATION_STEPS[3])
        self.assertEqual(
            errors.getvalue().splitlines(),
            ["schema drift: version 3 recorded  expected " + expected],
        )
        verdicts = [row["checksum"] for row in repo.schema_status()["migrations"]]
        self.assertEqual(verdicts[2], "drift")


@unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresChecksumTests(unittest.TestCase):
    def _fresh_database(self):
        """A brand-new, empty database: a seeded one would hide F1 (#224)."""
        from psycopg import connect
        from psycopg.conninfo import conninfo_to_dict, make_conninfo

        params = conninfo_to_dict(DSN)
        params["dbname"] = "lares_" + uuid.uuid4().hex[:12]
        with connect(DSN, autocommit=True) as admin:
            admin.execute(f"CREATE DATABASE {params['dbname']}")
        self.addCleanup(self._drop_database, params["dbname"])
        return make_conninfo(**params)

    @staticmethod
    def _drop_database(name):
        from psycopg import connect

        with connect(DSN, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")

    def test_fresh_open_creates_the_v5_v6_indexes_and_digests(self):
        from lares.postgres import POSTGRES_MIGRATION_STEPS, PostgresRepository

        repo = PostgresRepository(self._fresh_database())
        self.addCleanup(repo.close)

        indexes = {
            row["indexname"]
            for row in repo._fetchall(
                "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
            )
        }
        self.assertLessEqual({"idx_jobs_claim", "idx_webhook_tenant"}, indexes)
        rows = repo._fetchall("SELECT version, checksum FROM schema_migrations")
        recorded = {int(row["version"]): row["checksum"] for row in rows}
        for version in (5, 6):
            self.assertEqual(
                recorded[version],
                migration_checksum(POSTGRES_MIGRATION_STEPS[version]),
            )
        self.assertEqual(
            {row["checksum"] for row in repo.schema_status()["migrations"]},
            {"ok"},
        )
        # #242 F2: same pinning argument on the Postgres side.
        self.assertEqual(
            recorded[5],
            "60c45caf7d5a43c1a5aa64537c57a9484a14f89ce20c644529bdefeff57f8bd3",
        )
        # #38 v11: a genuinely fresh database must create the new table, its
        # primary-key index and the pinned digest. Without these three lines a
        # future refactor of the fresh path could drop v11 and stay green.
        self.assertEqual(
            repo._fetchall("SELECT to_regclass('proactive_prefs')::text AS name")[0][
                "name"
            ],
            "proactive_prefs",
        )
        self.assertIn("proactive_prefs_pkey", indexes)
        self.assertEqual(
            recorded[11],
            "39d3e95ecfd9c243dd4a6fd0f68e03e837855b64ec22ec3709dd4281707e9e64",
        )
        # #290 v13: scoped api keys. Same argument as v11 — the fresh path has
        # to create the table, its tenant index, its primary key, the prefix
        # UNIQUE constraint and the pinned digest, or a future refactor could
        # silently drop the step and stay green.
        self.assertEqual(
            repo._fetchall("SELECT to_regclass('api_keys')::text AS name")[0][
                "name"
            ],
            "api_keys",
        )
        self.assertIn("idx_api_keys_tenant", indexes)
        self.assertIn("api_keys_pkey", indexes)
        constraints = {
            row["conname"]: row["contype"]
            for row in repo._fetchall(
                "SELECT conname, contype FROM pg_constraint "
                "WHERE conrelid = 'api_keys'::regclass"
            )
        }
        self.assertEqual(constraints.get("api_keys_key_prefix_key"), "u")
        self.assertEqual(
            recorded[13],
            "6796d19b22dfe0226f1c97e9505326aa84923fa4323f96c18cc5ce69402fba2b",
        )
        self.assertEqual(
            recorded[14],
            "88f6df264b1c61b9f1e7dc7d44ffcdcdb9b2570e891c3b2da3c51f0c0ae48395",
        )
        self.assertEqual(
            recorded[15],
            "9eceda4e9ac8cf62321dd41fbcc7f4af6669c5c4955777f043f5a36eda5f299d",
        )

    def test_reopen_restores_the_v5_v6_indexes_after_a_drop(self):
        """#242 F1: a dropped index comes back on the next open, quietly."""

        from lares.postgres import PostgresRepository

        wanted = {"idx_jobs_claim", "idx_webhook_tenant"}

        def indexes(repository):
            return {
                row["indexname"]
                for row in repository._fetchall(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = current_schema()"
                )
            } & wanted

        dsn = self._fresh_database()
        repo = PostgresRepository(dsn)
        self.addCleanup(repo.close)
        self.assertEqual(indexes(repo), wanted)

        for statement in ("DROP INDEX idx_jobs_claim", "DROP INDEX idx_webhook_tenant"):
            repo._execute(statement)
        self.assertEqual(indexes(repo), set())

        repo.close()
        reopened = PostgresRepository(dsn)
        self.addCleanup(reopened.close)

        self.assertEqual(indexes(reopened), wanted)
        # F1 acceptance 2: the re-asserted DDL lives outside the hashed steps,
        # so no recorded digest moves and no drift line is produced.
        self.assertEqual(
            {row["checksum"] for row in reopened.schema_status()["migrations"]},
            {"ok"},
        )
