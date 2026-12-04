"""P00c: the eval registry — a read-only catalogue of the gated suites.

These tests pin the three things that could drift silently: the eight-key
contract, the fixture hash (raw sha256 of the file bytes), and the threshold
values (copied, never normalised) plus the provenance the last run came from.
The registry must never run a suite or write a file, so the read-only tests hash
the inputs before and after a read.
"""

import contextlib
import hashlib
import io
import json
import os
import unittest

from lares import eval_registry
from lares.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = {
    "suite",
    "version",
    "fixture_hash",
    "metric",
    "threshold",
    "last_run_at",
    "last_value",
    "commit",
}


def _read(*parts):
    with open(os.path.join(ROOT, *parts), "r", encoding="utf-8") as handle:
        return json.load(handle)


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class ShapeTests(unittest.TestCase):
    def test_every_entry_has_exactly_the_eight_keys_and_typed_scalars(self):
        entries = eval_registry.build_registry()
        self.assertTrue(entries)
        for entry in entries:
            self.assertEqual(set(entry), KEYS, entry.get("suite"))
            self.assertIsInstance(entry["threshold"], float, entry["suite"])
            self.assertIsInstance(entry["last_value"], float, entry["suite"])
            self.assertIsInstance(entry["fixture_hash"], str, entry["suite"])
            self.assertIsInstance(entry["commit"], str, entry["suite"])

    def test_entries_are_sorted_and_unique_and_cover_the_gated_set(self):
        # The gate's suite set is `benchmarks/thresholds.json`; a gated suite
        # that is unlisted would make the catalogue silently incomplete.
        suites = [entry["suite"] for entry in eval_registry.build_registry()]
        self.assertEqual(suites, sorted(suites))
        self.assertEqual(len(suites), len(set(suites)))
        self.assertEqual(sorted(suites), sorted(_read("benchmarks", "thresholds.json")))


class FixtureHashTests(unittest.TestCase):
    def test_fixture_hash_is_the_sha256_of_the_fixture_bytes(self):
        for entry in eval_registry.build_registry():
            relative = eval_registry.fixture_path(entry["suite"])
            with open(os.path.join(ROOT, relative), "rb") as handle:
                self.assertEqual(entry["fixture_hash"], hashlib.sha256(handle.read()).hexdigest())

    def test_every_registered_suite_names_an_existing_fixture(self):
        for suite, relative in eval_registry.SUITE_FIXTURES.items():
            self.assertTrue(os.path.isfile(os.path.join(ROOT, relative)), suite)
        with self.assertRaises(eval_registry.EvalRegistryError):
            eval_registry.fixture_path("nope")


class ThresholdTests(unittest.TestCase):
    def test_thresholds_match_the_gate_file_value_for_value_without_a_rewrite(self):
        path = os.path.join(ROOT, "benchmarks", "thresholds.json")
        with open(path, "rb") as handle:
            before = handle.read()
        by_suite = {entry["suite"]: entry for entry in eval_registry.build_registry()}
        for suite, value in json.loads(before).items():
            self.assertEqual(by_suite[suite]["threshold"], value, suite)
        with open(path, "rb") as handle:
            self.assertEqual(before, handle.read())


class RecordedRunTests(unittest.TestCase):
    def test_last_value_is_the_gate_score_of_the_pinned_baseline(self):
        from lares.report import category_scores

        scores = category_scores(_read("benchmarks", "pinned-baseline.json"))
        for entry in eval_registry.build_registry():
            self.assertEqual(entry["last_value"], scores[entry["suite"]], entry["suite"])

    def test_provenance_is_quoted_and_the_registry_is_deterministic(self):
        baseline = _read("benchmarks", "pinned-baseline.json")
        with open(os.path.join(ROOT, "benchmarks", "README.md"), encoding="utf-8") as handle:
            commit, date = eval_registry.pinned_provenance(handle.read())
        for entry in eval_registry.build_registry():
            self.assertEqual(entry["version"], baseline["schema"], entry["suite"])
            self.assertEqual(entry["commit"], commit, entry["suite"])
            self.assertEqual(entry["last_run_at"], date, entry["suite"])
        self.assertEqual(eval_registry.build_registry(), eval_registry.build_registry())

    def test_a_baseline_missing_a_gated_suite_is_refused(self):
        with self.assertRaises(eval_registry.EvalRegistryError):
            eval_registry.build_registry(baseline={"schema": "s", "results": {}})

    def test_a_missing_provenance_line_is_refused_instead_of_guessed(self):
        with self.assertRaises(eval_registry.EvalRegistryError):
            eval_registry.pinned_provenance("# no provenance here")


class CliTests(unittest.TestCase):
    def test_json_output_is_the_registry_and_human_output_names_every_suite(self):
        code, out, err = _run(["eval", "registry", "--json"])
        self.assertEqual((code, err), (0, ""))
        payload = json.loads(out)
        self.assertEqual(payload, eval_registry.build_registry())
        for entry in payload:
            self.assertEqual(set(entry), KEYS)
        code, out, _ = _run(["eval", "registry"])
        self.assertEqual(code, 0)
        self.assertIn("threshold", out)
        for entry in eval_registry.build_registry():
            self.assertIn(entry["suite"], out)


class ReadOnlyTests(unittest.TestCase):
    def test_a_read_changes_no_input_byte_and_leaves_no_new_file(self):
        inputs = [
            "benchmarks/thresholds.json",
            "benchmarks/pinned-baseline.json",
            "benchmarks/README.md",
        ] + list(eval_registry.SUITE_FIXTURES.values())

        def snapshot():
            digests = {}
            for relative in inputs:
                with open(os.path.join(ROOT, relative), "rb") as handle:
                    digests[relative] = hashlib.sha256(handle.read()).hexdigest()
            return digests, sorted(os.listdir(os.path.join(ROOT, "benchmarks")))

        before = snapshot()
        eval_registry.build_registry()
        self.assertEqual(before, snapshot())


if __name__ == "__main__":
    unittest.main()
