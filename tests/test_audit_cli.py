"""#47: ``lares audit verify`` and ``lares audit export``."""

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from lares import cli
from lares.audit import GENESIS, load_bundle, verify_export
from lares.repository import SqliteRepository


class AuditCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.path = os.path.join(self.dir, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repository = SqliteRepository(self.path)
        try:
            for number in range(5):
                repository.append_audit(
                    {
                        "tenant_id": "t1",
                        "event_type": "auth.failure",
                        "actor": "api",
                        "payload": {"n": number},
                        "created_at": 100.0 + number,
                    }
                )
        finally:
            repository.close()

    def _run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["audit", *argv])
        return code, out.getvalue(), err.getvalue()

    def _tamper(self, sql, params=()):
        connection = sqlite3.connect(self.path)
        try:
            connection.execute(sql, params)
            connection.commit()
        finally:
            connection.close()

    def test_verify_reports_a_clean_chain(self):
        code, out, err = self._run("verify", "--json")
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertEqual(report["count"], 5)
        self.assertEqual((report["first_seq"], report["last_seq"]), (1, 5))
        self.assertIsNone(report["first_divergence"])

        code, out, _ = self._run("verify")
        self.assertEqual(code, 0)
        self.assertIn("audit chain OK: 5 rows", out)

    def test_a_deleted_row_is_reported_at_the_next_seq(self):
        self._tamper("DELETE FROM audit_ledger WHERE seq = 3")
        code, out, err = self._run("verify", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        divergence = json.loads(out)["first_divergence"]
        self.assertEqual(divergence["reason"], "gap")
        self.assertEqual(divergence["seq"], 4)

    def test_an_edited_row_is_a_hash_mismatch_at_that_seq(self):
        self._tamper(
            "UPDATE audit_ledger SET payload_json = ? WHERE seq = 2",
            ('{"n":"forged"}',),
        )
        code, out, err = self._run("verify")
        self.assertEqual(code, 1)
        self.assertIn("BROKEN at seq 2: hash_mismatch", err)
        self.assertEqual(out, "")

    def test_verify_anchors_a_mid_chain_range(self):
        code, out, _ = self._run("verify", "--from", "3", "--json")
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertEqual(report["first_seq"], 3)

    def test_export_writes_a_bundle_and_manifest_that_reverify(self):
        out = os.path.join(self.dir, "bundle.jsonl")
        code, stdout, err = self._run("export", "--out", out, "--json")
        self.assertEqual(code, 0, err)
        written = json.loads(stdout)
        self.assertEqual(written["bundle"], out)
        self.assertEqual(written["count"], 5)
        self.assertEqual(
            written["manifest"], out + ".manifest.json"
        )

        for path in (out, out + ".manifest.json"):
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600, path)
        with open(out, encoding="utf-8") as handle:
            rows = load_bundle(handle.read())
        with open(out + ".manifest.json", encoding="utf-8") as handle:
            header = json.load(handle)
        self.assertEqual(rows[0]["prev_hash"], GENESIS)
        report = verify_export(rows, header)
        self.assertTrue(report["ok"], report)

    def test_a_mid_chain_export_reverifies_from_the_file_alone(self):
        out = os.path.join(self.dir, "partial.jsonl")
        code, _, err = self._run("export", "--from", "3", "--out", out)
        self.assertEqual(code, 0, err)
        with open(out, encoding="utf-8") as handle:
            rows = load_bundle(handle.read())
        with open(out + ".manifest.json", encoding="utf-8") as handle:
            header = json.load(handle)
        self.assertEqual(header["first_seq"], 3)
        self.assertEqual(header["count"], 3)
        self.assertTrue(verify_export(rows, header)["ok"])
        # Without the manifest's anchor the first row is an orphan, which is
        # exactly why the header travels with the file.
        from lares.audit import verify_chain

        self.assertFalse(verify_chain(rows)["ok"])

    def test_an_export_that_does_not_verify_is_removed(self):
        out = os.path.join(self.dir, "broken.jsonl")
        with mock.patch(
            "lares.audit.manifest", return_value={
                "first_seq": 1, "last_seq": 5, "last_hash": "f" * 64,
                "count": 5, "generated_at": 1.0,
            }
        ):
            code, _, err = self._run("export", "--out", out)
        self.assertEqual(code, 1)
        self.assertIn("does not verify", err)
        self.assertFalse(os.path.exists(out))
        self.assertFalse(os.path.exists(out + ".manifest.json"))

    def test_an_empty_range_is_refused_and_writes_nothing(self):
        out = os.path.join(self.dir, "empty.jsonl")
        code, _, err = self._run("export", "--from", "9", "--out", out)
        self.assertEqual(code, 1)
        self.assertIn("no audit rows", err)
        self.assertFalse(os.path.exists(out))

    def test_a_deleted_requested_first_row_is_a_gap_for_verify_and_export(self):
        self._tamper("DELETE FROM audit_ledger WHERE seq = 3")
        code, out, err = self._run("verify", "--from", "3", "--json")
        self.assertEqual(code, 1)
        report = json.loads(out)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_seq"], 4)
        self.assertEqual(report["first_divergence"]["reason"], "gap")
        self.assertEqual(report["first_divergence"]["seq"], 3)

        out_path = os.path.join(self.dir, "missing-start.jsonl")
        code, _, err = self._run("export", "--from", "3", "--out", out_path)
        self.assertEqual(code, 1)
        self.assertIn("BROKEN at seq 3: gap", err)
        self.assertFalse(os.path.exists(out_path))
        self.assertFalse(os.path.exists(out_path + ".manifest.json"))

    def test_an_empty_verify_range_is_a_gap_at_the_requested_start(self):
        code, out, err = self._run("verify", "--from", "9", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        report = json.loads(out)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")
        self.assertEqual(report["first_divergence"]["seq"], 9)

    def test_bad_ranges_and_a_missing_action_are_usage_errors(self):
        self.assertEqual(self._run("verify", "--from", "0")[0], 2)
        self.assertEqual(self._run("verify", "--from", "4", "--to", "2")[0], 2)
        self.assertEqual(self._run()[0], 2)
        out = os.path.join(self.dir, "missing", "bundle.jsonl")
        self.assertEqual(self._run("export", "--out", out)[0], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
