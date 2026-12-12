"""#623 P14b-3a: retrieval is measured against human labels, not the clock."""

import json
import os
import tempfile
import unittest

from lares.recallbench import (
    DEFAULT_LABELS,
    compare,
    load_labels,
    measure,
    read_baseline,
    run_recall,
    write_baseline,
)


class RecallGateTests(unittest.TestCase):
    def test_bad_labels_are_refused(self):
        one = [{"id": "a", "kind": "fact", "text": "a"}]
        cases = {
            "unknown memories": (one, ["b"]),
            "duplicate memory id": (one + [{"id": "a", "kind": "fact", "text": "b"}], ["a"]),
        }
        for message, (memories, expected) in cases.items():
            payload = {
                "k": 2,
                "memories": memories,
                "queries": [{"id": "q", "text": "a", "expected": expected}],
            }
            with tempfile.TemporaryDirectory() as directory, self.subTest(message):
                path = os.path.join(directory, "labels.json")
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle)
                with self.assertRaises(ValueError) as context:
                    load_labels(path)
                self.assertIn(message, str(context.exception))

    def test_measurement_is_deterministic_and_prices_the_scan(self):
        labels = load_labels(DEFAULT_LABELS)
        first = measure(labels, repeats=1)
        second = measure(labels, repeats=1)
        self.assertEqual(first["recall"], second["recall"])
        self.assertEqual(
            [(row["id"], row["top"]) for row in first["results"]],
            [(row["id"], row["top"]) for row in second["results"]],
        )
        self.assertEqual((first["queries"], first["memories"]), (10, 16))
        self.assertGreater(first["p95_ms"], 0.0)
        self.assertEqual(first["candidates_scored_total"], 160)
        self.assertEqual(first["embedding_calls_total"], 10)
        for row in first["results"]:
            self.assertEqual(
                row["missing"], sorted(set(row["expected"]) - set(row["top"]))
            )

    def test_compare_names_each_regression(self):
        base = {
            "fixture_sha256": "sha256:abc",
            "recall": 0.9,
            "p95_ms": 1.0,
            "candidates_scored_total": 160,
        }
        self.assertEqual(compare(dict(base), base, {}), [])
        self.assertIn(
            "recall dropped",
            compare(dict(base, recall=0.84), base, {"max_recall_drop": 0.02})[0],
        )
        self.assertIn("p95 latency", compare(dict(base, p95_ms=500.0), base, {})[0])
        self.assertIn(
            "candidates scored",
            compare(dict(base, candidates_scored_total=200), base, {})[0],
        )
        self.assertIn(
            "fixture changed", compare(dict(base, fixture_sha256="x"), base, {})[0]
        )

    def test_a_written_baseline_gates_and_catches_a_regression(self):
        report = measure(load_labels(DEFAULT_LABELS), repeats=1)
        report["fixture"] = DEFAULT_LABELS
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "baseline.json")
            write_baseline(report, path)
            self.assertEqual(
                read_baseline(path)["fixture_sha256"], report["fixture_sha256"]
            )
            passed = run_recall(DEFAULT_LABELS, path, repeats=1)
            self.assertTrue(passed["passed"], passed["failures"])
            with open(path, "r", encoding="utf-8") as handle:
                baseline = json.load(handle)
            baseline["candidates_scored_total"] = 1
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(baseline, handle)
            failed = run_recall(DEFAULT_LABELS, path, repeats=1)
        self.assertIn("candidates scored", failed["failures"][0])
