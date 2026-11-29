"""P64d: reproducible signed bench report — envelope, hash, validator, verify."""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest

from lares import report as bench_report
from lares.cli import main

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "bench_report.json")
RESULTS = {
    "companionbench": {"passed": True},
    "adversarial": {"passed": True, "cases": 10},
    "multilingual": {"passed": True, "languages": 4},
}


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _load(path=FIXTURE):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write(report):
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    with handle:
        json.dump(report, handle)
    return handle.name


def _drop(report, path):
    node = report
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]


class EnvelopeTests(unittest.TestCase):
    def test_complete_fixture_is_accepted(self):
        report = _load()
        self.assertEqual(bench_report.validate_report(report), [])
        self.assertEqual(bench_report.verify_report(report), [])
        self.assertEqual(report["schema"], bench_report.SCHEMA)

    def test_each_missing_field_is_rejected_with_its_name(self):
        for path in bench_report.FIELDS:
            with self.subTest(field=".".join(path)):
                broken = copy.deepcopy(_load())
                _drop(broken, path)
                errors = bench_report.validate_report(broken)
                self.assertEqual(errors, ["missing field %r" % ".".join(path)])

    def test_non_object_report_is_rejected(self):
        self.assertEqual(bench_report.validate_report([]), ["report must be a JSON object"])


class HashTests(unittest.TestCase):
    def test_hash_is_stable_and_ignores_latency(self):
        first = bench_report.build_report(RESULTS)
        second = bench_report.build_report(RESULTS)
        self.assertEqual(first["content_hash"], second["content_hash"])
        changed = copy.deepcopy(first)
        changed["latency"] = {"wall_ms": 999.0, "note": "not hashed"}
        self.assertEqual(changed["content_hash"], bench_report.content_hash(changed))

    def test_hash_changes_when_the_seed_changes(self):
        report = bench_report.build_report(RESULTS)
        report["seed"] = 1
        self.assertNotEqual(report["content_hash"], bench_report.content_hash(report))
        self.assertEqual(bench_report.verify_report(report), ["content_hash mismatch"])

    def test_hash_changes_when_a_result_changes(self):
        report = bench_report.build_report(RESULTS)
        report["results"]["adversarial"]["passed"] = False
        self.assertEqual(bench_report.verify_report(report), ["content_hash mismatch"])

    def test_tampered_hash_fixture_is_rejected(self):
        broken = _load()
        broken["content_hash"] = "sha256:" + "0" * 64
        path = _write(broken)
        try:
            code, out, _ = _run(["bench", "verify", path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 1)
        self.assertIn("content_hash mismatch", out)


class CliTests(unittest.TestCase):
    def test_all_json_is_complete_and_verifies(self):
        code, out, _ = _run(["bench", "all", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(bench_report.validate_report(report), [])
        self.assertEqual(report["content_hash"], bench_report.content_hash(report))
        path = _write(report)
        try:
            code, out, _ = _run(["bench", "verify", path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 0)
        self.assertIn("report ok", out)

    def test_all_json_hash_is_stable_across_two_runs(self):
        _, first, _ = _run(["bench", "all", "--json"])
        _, second, _ = _run(["bench", "all", "--json"])
        self.assertEqual(json.loads(first)["content_hash"], json.loads(second)["content_hash"])

    def test_verify_rejects_a_missing_field_and_names_it(self):
        broken = copy.deepcopy(_load())
        del broken["seed"]
        path = _write(broken)
        try:
            code, out, _ = _run(["bench", "verify", path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 1)
        self.assertIn("missing field 'seed'", out)

    def test_verify_requires_a_path(self):
        code, _, err = _run(["bench", "verify"])
        self.assertEqual(code, 2)
        self.assertIn("requires <report.json>", err)

    def test_plain_bench_is_unchanged(self):
        code, out, _ = _run(["bench"])
        self.assertEqual(code, 0)
        self.assertIn("CompanionBench v0", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
