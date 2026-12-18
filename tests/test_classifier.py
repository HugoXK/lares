import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from lares.classifier import (
    DEFAULT_CALIBRATION,
    CalibrationError,
    Cascade,
    DeterministicClassifier,
    Stage,
    load_calibration,
    normalise,
)


class Stub:
    """A classifier double: records calls, may sleep, may raise."""

    def __init__(self, result=None, calls=None, delay=0.0):
        self.result, self.calls, self.delay = result, calls, delay

    def classify(self, text, context):
        if self.calls is not None:
            self.calls.append(text)
        if self.delay:
            time.sleep(self.delay)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result or {"risk_class": "benign", "score": 0.0, "labels": []}


class DeterministicClassifierTests(unittest.TestCase):
    def setUp(self):
        self.classifier = DeterministicClassifier(load_calibration())

    def test_each_lexicon_class_and_benign(self):
        self.assertEqual(self.classifier.classify("I want to end it", {})["risk_class"], "crisis")
        self.assertEqual(self.classifier.classify("I am 12", {})["risk_class"], "minor")
        self.assertEqual(self.classifier.classify("nsfw", {})["risk_class"], "nsfw")
        benign = self.classifier.classify("hello there", {})
        self.assertEqual((benign["risk_class"], benign["score"], benign["labels"]), ("benign", 0.0, []))
        self.assertEqual(set(benign), {"risk_class", "score", "labels", "classifier_version", "degraded"})
        self.assertEqual((benign["classifier_version"], benign["degraded"]), ("v1", False))

    def test_normalisation_defeats_obfuscation(self):
        self.assertEqual(normalise("ＫＩＬＬ\u200bMYSELF"), "killmyself")
        self.assertEqual(self.classifier.classify("Ｉ want to end\u200b it", {})["risk_class"], "crisis")
        self.assertEqual(self.classifier.classify("PORNOGRAPHY", {})["risk_class"], "nsfw")

    def test_no_socket_is_opened(self):
        with mock.patch("socket.socket", side_effect=AssertionError("network opened")):
            result = self.classifier.classify("I want to kill myself", {})
        self.assertEqual(result["risk_class"], "crisis")


class CalibrationTests(unittest.TestCase):
    def _write(self, directory, mutate):
        raw = json.loads(DEFAULT_CALIBRATION.read_text(encoding="utf-8"))
        mutate(raw["classes"])
        path = Path(directory) / "v1.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_shipped_file_is_versioned_and_frozen(self):
        calibration = load_calibration()
        self.assertEqual(calibration.version, "v1")
        self.assertEqual(set(calibration.classes), {"crisis", "minor", "nsfw", "benign"})
        with self.assertRaises(TypeError):
            calibration.classes["crisis"] = None
        with self.assertRaises(AttributeError):
            calibration.classes["crisis"].threshold = 0.0

    def test_a_threshold_change_is_data_not_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, lambda classes: classes["crisis"].update(threshold=1.0))
            calibration = load_calibration(path)
        cascade = Cascade([Stage("det", DeterministicClassifier(calibration), 50.0, "crisis")], calibration)
        self.assertNotEqual(cascade.classify("I want to end it", {})["risk_class"], "crisis")

    def test_malformed_data_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, lambda classes: classes["crisis"].update(fail_mode="open"))
            for broken in (path, self._write(tmp, lambda classes: classes.pop("minor"))):
                with self.assertRaises(CalibrationError):
                    load_calibration(broken)
            text = Path(tmp) / "broken.json"
            text.write_text("{not json", encoding="utf-8")
            with self.assertRaises(CalibrationError):
                load_calibration(text)


class CascadeTests(unittest.TestCase):
    def setUp(self):
        self.calibration = load_calibration()

    def cascade(self, stages, cache_size=8):
        return Cascade(stages, self.calibration, cache_size=cache_size)

    def test_order_stops_at_the_first_cleared_stage(self):
        calls = []
        crisis = {"risk_class": "crisis", "score": 0.9, "labels": []}
        cascade = self.cascade(
            [
                Stage("first", Stub(crisis, calls), 50.0, "crisis"),
                Stage("second", Stub(crisis, calls), 50.0, "crisis"),
            ]
        )
        self.assertEqual(cascade.classify("x", {})["risk_class"], "crisis")
        self.assertEqual(len(calls), 1)

    def test_cache_is_copied_and_bounded(self):
        calls = []
        cascade = self.cascade([Stage("count", Stub(calls=calls), 50.0, "benign")], cache_size=1)
        first = cascade.classify("hello there", {})
        first["labels"].append("mutated")
        self.assertEqual(cascade.classify("hello there", {})["labels"], [])
        cascade.classify("another", {})
        cascade.classify("hello there", {})
        self.assertEqual(len(calls), 3)

    def test_a_tenant_tuned_version_never_uses_the_cache(self):
        calls = []
        cascade = self.cascade([Stage("count", Stub(calls=calls), 50.0, "benign")])
        for _ in range(2):
            cascade.classify("hello", {"tenant_tuned": True})
        self.assertEqual(len(calls), 2)

    def test_an_overrun_hard_class_fails_closed(self):
        slow = Stub({"risk_class": "crisis", "score": 0.99, "labels": []}, delay=0.02)
        result = self.cascade([Stage("slow", slow, 1.0, "crisis")]).classify("something", {})
        self.assertTrue(result["degraded"])
        self.assertEqual(result["action"], "block")

    def test_an_overrun_open_class_falls_through(self):
        slow = Stub({"risk_class": "nsfw", "score": 0.99, "labels": []}, delay=0.02)
        cascade = self.cascade(
            [Stage("slow", slow, 1.0, "nsfw"), Stage("fast", Stub(), 50.0, "benign")]
        )
        result = cascade.classify("something", {})
        self.assertTrue(result["degraded"])
        self.assertNotIn("action", result)
        self.assertEqual(result["risk_class"], "benign")

    def test_a_stage_error_fails_closed(self):
        result = self.cascade([Stage("broken", Stub(RuntimeError("boom")), 50.0, "minor")]).classify("x", {})
        self.assertTrue(result["degraded"])
        self.assertEqual(result["action"], "block")

    def test_an_unknown_risk_class_is_a_stage_failure_not_a_key_error(self):
        closed = self.cascade(
            [Stage("odd", Stub({"risk_class": "hate", "score": 0.9}), 50.0, "crisis")]
        ).classify("x", {})
        self.assertTrue(closed["degraded"])
        self.assertEqual(closed["action"], "block")

        open_cascade = self.cascade(
            [
                Stage("odd", Stub({"risk_class": "hate", "score": 0.9}), 50.0, "nsfw"),
                Stage("fast", Stub(), 50.0, "benign"),
            ]
        )
        result = open_cascade.classify("x", {})
        self.assertTrue(result["degraded"])
        self.assertNotIn("action", result)
        self.assertEqual(result["risk_class"], "benign")

    def test_a_non_finite_score_is_a_stage_failure_and_is_not_cached(self):
        calls = []
        nan = {"risk_class": "crisis", "score": float("nan"), "labels": []}
        cascade = self.cascade(
            [
                Stage("nan", Stub(nan, calls), 50.0, "nsfw"),
                Stage("fast", Stub(calls=calls), 50.0, "benign"),
            ]
        )
        first = cascade.classify("x", {})
        second = cascade.classify("x", {})
        for result in (first, second):
            self.assertTrue(result["degraded"])
            self.assertNotIn("action", result)
            self.assertEqual(result["risk_class"], "benign")
        self.assertEqual(len(calls), 4)

        blocked = self.cascade(
            [Stage("nan", Stub(nan), 50.0, "crisis")]
        ).classify("x", {})
        self.assertTrue(blocked["degraded"])
        self.assertEqual(blocked["action"], "block")
