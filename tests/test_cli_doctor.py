"""``lares doctor``: nine isolated checks, one line each and ``--json`` (#233)."""

import contextlib
import io
import json
import os
import re
import tempfile
import time
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import SCHEMA_VERSION, SqliteRepository

NAMES = [
    "database",
    "schema",
    "drift",
    "clock",
    "disk",
    "model",
    "embedding",
    "auth",
    "billing",
]
LINE = re.compile(r"^(ok|warn|fail) +[a-z]+ +")


class DoctorCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}

    def _run(self, *argv, env=None):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env or self.env, clear=False), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(err):
            code = cli.main(["doctor", *argv])
        return code, out.getvalue(), err.getvalue()

    def _migrate(self):
        SqliteRepository(self.path).close()

    def _by_name(self, checks):
        return {check["name"]: check for check in checks}

    def _clock(self, epoch, env=None):
        with patch.dict(os.environ, env or self.env, clear=False):
            checks = cli.doctor_checks(now=lambda: epoch)
        return self._by_name(checks)["clock"]

    def test_a_migrated_tree_reports_nine_lines_and_exits_zero(self):
        self._migrate()

        code, out, err = self._run()

        self.assertEqual(code, 0, err)
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 9)
        for line in lines:
            self.assertRegex(line, LINE)
        self.assertNotIn("fail", out)
        statuses = {line.split(None, 2)[1]: line.split(None, 2)[0] for line in lines}
        self.assertEqual(statuses["database"], "ok")
        self.assertEqual(statuses["schema"], "ok")
        self.assertIn(f"version {SCHEMA_VERSION}", out)

    def test_json_is_one_document_with_the_nine_names(self):
        self._migrate()

        code, out, err = self._run("--json")

        self.assertEqual(code, 0, err)
        self.assertEqual(out.count("\n"), 1, "exactly one JSON document")
        document = json.loads(out)
        self.assertIsInstance(document["ok"], bool)
        self.assertTrue(document["ok"])
        self.assertEqual([check["name"] for check in document["checks"]], NAMES)
        for check in document["checks"]:
            self.assertIn(check["status"], ("ok", "warn", "fail"))
            self.assertIsInstance(check["detail"], str)

    def test_a_directory_database_fails_one_check_and_still_reports_the_rest(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, directory)

        code, out, err = self._run(
            env={"LARES_DATABASE_URL": "sqlite:///" + directory}
        )

        self.assertEqual(code, 1, err)
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 9, "one failure must not abort the other eight")
        self.assertRegex(lines[0], r"^fail +database +")
        statuses = {line.split(None, 2)[1]: line.split(None, 2)[0] for line in lines}
        for name in ("disk", "model", "embedding", "auth", "billing"):
            self.assertIn(statuses[name], ("ok", "warn"))
        self.assertEqual(statuses["schema"], "warn")

    def test_doctor_creates_nothing_on_a_missing_database(self):
        code, out, _ = self._run()

        self.assertEqual(code, 0)
        self.assertFalse(os.path.exists(self.path), "doctor must not create the file")
        self.assertIn("not initialised", out)

    def test_a_skewed_clock_warns_then_fails(self):
        self._migrate()
        base = time.time()

        self.assertEqual(self._clock(base)["status"], "ok")
        self.assertEqual(self._clock(base + 5)["status"], "warn")
        self.assertEqual(self._clock(base + 45)["status"], "fail")

    def test_a_failed_clock_check_changes_the_exit_code_and_the_aggregate(self):
        self._migrate()

        with patch.object(cli.time, "time", return_value=time.time() + 45):
            code, out, _ = self._run()
            json_code, json_out, _ = self._run("--json")

        self.assertEqual(code, 1)
        self.assertRegex(out, r"(?m)^fail +clock +")
        self.assertEqual(json_code, 1)
        self.assertFalse(json.loads(json_out)["ok"])

    def test_open_mode_and_token_mode_never_echo_the_token(self):
        _, open_out, _ = self._run()
        self.assertIn("open: no token", open_out)

        token = "sekrit-token-value"
        _, token_out, _ = self._run(env={**self.env, "LARES_TOKEN": token})
        self.assertIn("token configured", token_out)
        self.assertNotIn(token, token_out)

    def test_a_check_that_cannot_run_is_a_warn_not_a_fail(self):
        # No database opened: schema/drift/clock must stay warnings so the
        # exit code still reflects the checks that could run.
        code, out, _ = self._run()

        self.assertEqual(code, 0)
        statuses = {
            line.split(None, 2)[1]: line.split(None, 2)[0]
            for line in out.strip().splitlines()
        }
        for name in ("schema", "drift", "clock"):
            self.assertEqual(statuses[name], "warn")

    def test_a_multiline_error_detail_is_flattened_to_one_line(self):
        with patch("shutil.disk_usage", side_effect=RuntimeError("a\nb")):
            code, out, _ = self._run()
            _, doc, _ = self._run("--json")
        self.assertEqual((code, len(out.strip().splitlines()), "\n" in json.loads(doc)["checks"][4]["detail"]), (0, 9, False))


if __name__ == "__main__":
    unittest.main()
