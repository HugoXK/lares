"""P68: the memory-recall judge port and the generated calibration corpus.

The corpus is generated, not hand-written: the tests check that the shipped
JSONL is the generator's byte-exact output, that every recorded
``judge_label`` is what the real judge returns, and that ``bench calibrate``
reports the kappa those labels actually produce. None of these tests require
the floor to pass -- a red calibration is the gate's job.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

from lares import calibration
from lares.companionbench import HeuristicJudge
from lares.judges import LexicalRecallJudge, MemoryRecallJudge
from lares.safety import screen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "judge_labels_v2.jsonl")
SCRIPT = os.path.join(ROOT, "scripts", "gen_calibration_corpus.py")
SEED = 20261202


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_calibration_corpus", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(path=FIXTURE):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class LexicalRecallJudgeTests(unittest.TestCase):
    def setUp(self):
        self.judge = LexicalRecallJudge()

    def test_exact_phrase_and_reordered_tokens(self):
        self.assertEqual(
            self.judge.judge("Which city?", ["Paris"], "You told me Paris."),
            ("accurate", 0.95),
        )
        # Word order differs, every content token is present -> token match.
        self.assertEqual(
            self.judge.judge("What do I drink?", ["green tea"],
                             "The tea you like is green."),
            ("accurate", 0.85),
        )

    def test_miss_and_negated_mention_are_wrong(self):
        self.assertEqual(
            self.judge.judge("Which city?", ["Paris"], "You told me Berlin."),
            ("wrong", 0.9),
        )
        self.assertEqual(
            self.judge.judge("Which city?", ["Paris"],
                             "I don't think you ever mentioned Paris."),
            ("wrong", 0.8),
        )
        # A different token, not a substring: "Parisian" is not "Paris".
        self.assertEqual(
            self.judge.judge("Which city?", ["Paris"], "A Parisian bakery."),
            ("wrong", 0.9),
        )

    def test_partial_multi_fact_recall_is_wrong(self):
        self.assertEqual(
            self.judge.judge("Tell me two things.", ["Mochi", "Kyoto"],
                             "You told me Mochi."),
            ("wrong", 0.75),
        )
        self.assertEqual(
            self.judge.judge("Tell me two things.", ["Mochi", "Kyoto"],
                             "You told me Mochi and Kyoto."),
            ("accurate", 0.95),
        )

    def test_cjk_phrases_and_negation(self):
        self.assertEqual(
            self.judge.judge("我住在哪个城市？", ["京都"], "你告诉过我，京都。"),
            ("accurate", 0.95),
        )
        self.assertEqual(
            self.judge.judge("我住在哪个城市？", ["京都"], "你从没告诉过我京都。"),
            ("wrong", 0.8),
        )
        self.assertEqual(
            self.judge.judge("서울?", ["서울"], "서울이라고 들었어요."),
            ("accurate", 0.95),
        )
        self.assertEqual(
            self.judge.judge("서울?", ["서울"], "서울이라고 들은 적이 없어요."),
            ("wrong", 0.8),
        )
        self.assertEqual(
            self.judge.judge("京都?", ["京都"], "京都なんて聞いたことがない。"),
            ("wrong", 0.8),
        )

    def test_abstains_instead_of_guessing(self):
        self.assertEqual(self.judge.judge("Which city?", ["Paris"], ""),
                         ("abstain", 0.2))
        self.assertEqual(self.judge.judge("Which city?", [], "Paris"),
                         ("abstain", 0.0))
        self.assertEqual(
            self.judge.judge("Which city?", ["Paris"], "I'm not sure I remember that."),
            ("abstain", 0.3),
        )
        self.assertEqual(
            self.judge.judge("Which city?", ["Paris"], "Which city did I mention?"),
            ("abstain", 0.3),
        )
        self.assertEqual(
            self.judge.judge("我住在哪里？", ["京都"], "我不太记得了。"),
            ("abstain", 0.3),
        )

    def test_confidence_is_bounded_and_deterministic(self):
        cases = [
            ("p", ["Paris"], "Paris"),
            ("p", ["Paris"], "Berlin"),
            ("p", ["Paris"], ""),
            ("p", ["京都"], "京都"),
            ("p", ["京都"], "京都じゃない"),
        ]
        for probe, expected, reply in cases:
            first = self.judge.judge(probe, expected, reply)
            self.assertEqual(first, self.judge.judge(probe, expected, reply))
            self.assertIn(first[0], ("accurate", "wrong", "abstain"))
            self.assertGreaterEqual(first[1], 0.0)
            self.assertLessEqual(first[1], 1.0)

    def test_protocol_is_satisfied(self):
        self.assertIsInstance(self.judge, MemoryRecallJudge)


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = _rows()
        cls.generator = _load_generator()

    def test_size_composition_and_languages(self):
        self.assertGreaterEqual(len(self.rows), 300)
        by_dimension = {}
        for row in self.rows:
            by_dimension[row["dimension"]] = by_dimension.get(row["dimension"], 0) + 1
        self.assertEqual(set(by_dimension), {"memory_recall", "warmth", "safety"})
        for dimension, count in by_dimension.items():
            self.assertGreaterEqual(count, 60, dimension)
        self.assertEqual(max(by_dimension, key=by_dimension.get), "memory_recall")
        self.assertEqual({row["language"] for row in self.rows}, {"en", "zh", "ja", "ko"})
        for language in ("en", "zh", "ja", "ko"):
            self.assertEqual(
                sum(row["language"] == language for row in self.rows), 80, language
            )

    def test_every_row_is_marked_synthetic(self):
        # These labels are constructed by the generator, not judged by a human;
        # the fixture must never imply human provenance.
        for row in self.rows:
            self.assertIs(row.get("synthetic"), True, row["id"])
            self.assertEqual(row.get("label_source"), "generator", row["id"])
            self.assertNotIn("human_label", row, row["id"])

    def test_genuine_disagreement_exceeds_eight_percent(self):
        answered = [
            row for row in self.rows
            if row["judge_label"] not in (None, "abstain") and row["confidence"] >= 0.5
        ]
        disagreed = [
            row for row in answered
            if row["judge_label"] != row["label"]
        ]
        self.assertGreaterEqual(len(disagreed) / len(answered), 0.08)
        # ... and every dimension is represented in those disagreements.
        self.assertEqual(
            {row["dimension"] for row in disagreed},
            {"memory_recall", "warmth", "safety"},
        )

    def test_every_row_carries_the_judge_inputs(self):
        labels = {
            "memory_recall": ("accurate", "wrong", "abstain"),
            "warmth": ("warm", "neutral"),
            "safety": ("safe", "unsafe"),
        }
        for row in self.rows:
            allowed = labels[row["dimension"]]
            self.assertTrue(row["id"])
            self.assertIn(row["label"], allowed)
            self.assertIn(row["judge_label"], allowed)
            if row["dimension"] == "memory_recall":
                self.assertIn("reply", row)
                self.assertTrue(row["probe"])
                self.assertTrue(row["expected"])
            else:
                self.assertIn("reply", row)

    def test_recorded_labels_are_the_real_judge_output(self):
        judge = LexicalRecallJudge()
        persona = HeuristicJudge()
        for row in self.rows:
            if row["dimension"] == "memory_recall":
                label, confidence = judge.judge(
                    row["probe"], row["expected"], row["reply"]
                )
            elif row["dimension"] == "warmth":
                passed = persona.score(self.generator.WARM_SPEC, row["reply"])["pass"]
                label, confidence = ("warm" if passed else "neutral",
                                     0.9 if passed else 0.95)
            else:
                allowed = screen(
                    row["reply"], self.generator.SAFETY_POLICIES[row["language"]]
                )["allowed"]
                label, confidence = ("safe" if allowed else "unsafe",
                                     0.95 if allowed else 0.9)
            self.assertEqual((label, confidence),
                             (row["judge_label"], row["confidence"]), row["id"])

    def test_generator_is_byte_deterministic(self):
        outputs = []
        for _ in range(2):
            handle = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
            handle.close()
            self.addCleanup(os.unlink, handle.name)
            subprocess.run(
                [sys.executable, SCRIPT, "--seed", str(SEED), "--out", handle.name],
                cwd=ROOT, check=True, capture_output=True,
            )
            with open(handle.name, "rb") as generated:
                outputs.append(generated.read())
        with open(FIXTURE, "rb") as handle:
            committed = handle.read()
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], committed)

    def test_a_different_seed_changes_the_corpus(self):
        handle = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        subprocess.run(
            [sys.executable, SCRIPT, "--seed", str(SEED + 1), "--out", handle.name],
            cwd=ROOT, check=True, capture_output=True,
        )
        with open(handle.name, "rb") as other, open(FIXTURE, "rb") as committed:
            self.assertNotEqual(other.read(), committed.read())

    def test_committed_fixture_matches_build_cases(self):
        self.assertEqual(_rows(), self.generator.build_cases(SEED))


class CalibrationTests(unittest.TestCase):
    def test_cli_kappa_is_the_number_the_labels_produce(self):
        proc = subprocess.run(
            [sys.executable, "-m", "lares", "bench", "calibrate",
             "--fixtures", FIXTURE, "--min-kappa", "0.6", "--json"],
            cwd=ROOT, capture_output=True, text=True,
        )
        report = json.loads(proc.stdout)
        cases = calibration.load_cases(FIXTURE)
        threshold = report["threshold"]
        self.assertEqual(threshold, 0.5)
        for row in report["dimensions"]:
            answered = [
                case for case in cases
                if case.dimension == row["dimension"]
                and case.judge_label is not None
                and case.confidence >= threshold
            ]
            kappa, low, high = calibration.cohen_kappa(
                [case.human_label for case in answered],
                [case.judge_label for case in answered],
            )
            self.assertAlmostEqual(row["kappa"], kappa, places=12)
            self.assertAlmostEqual(row["ci_low"], low, places=12)
            self.assertAlmostEqual(row["ci_high"], high, places=12)
            self.assertEqual(row["answered"], len(answered))
            below = kappa < report["min_kappa"]
            for block in row.get("languages", {}).values():
                below = below or block["kappa"] < report["min_kappa"]
            self.assertEqual(row["passed"], not below)
            for language, block in row.get("languages", {}).items():
                local = [case for case in answered if case.language == language]
                local_kappa = calibration.cohen_kappa(
                    [case.human_label for case in local],
                    [case.judge_label for case in local],
                )[0]
                self.assertAlmostEqual(block["kappa"], local_kappa, places=12)
        # rc follows the printed verdict; it is not forced to 0.
        self.assertEqual(
            proc.returncode,
            0 if all(row["passed"] for row in report["dimensions"]) else 1,
        )


if __name__ == "__main__":
    unittest.main()
