"""Admission must refuse an envelope that measured nothing (#155)."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from lares.cli import main
from lares.report import build_report, category_scores, content_hash, verify_report


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def _write(report):
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    with handle:
        json.dump(report, handle)
    return handle.name


class AdmissionShapeTests(unittest.TestCase):
    def test_entry_with_zero_measurements_is_rejected(self):
        errors = verify_report(build_report({}))
        self.assertTrue(
            any("results" in error for error in errors),
            "a report entry with results={} has no measurements, got %r" % (errors,))

    def test_results_must_be_a_mapping(self):
        report = build_report({})
        report["results"] = []
        report["content_hash"] = content_hash(report)
        self.assertTrue(verify_report(report), "results as a list must be rejected")

    def test_malformed_cases_must_not_score_full_marks(self):
        report = build_report({"adversarial": {"passed": True, "cases": "notalist"}})
        self.assertEqual(
            category_scores(report).get("adversarial"), 0.0,
            "a non-list cases field cannot be read as a perfect score")

    def test_present_but_empty_cases_score_zero(self):
        report = build_report({"adversarial": {"passed": True, "cases": []}})
        self.assertEqual(category_scores(report).get("adversarial"), 0.0)

    def test_present_cases_of_junk_entries_score_zero(self):
        report = build_report({"adversarial": {"passed": True, "cases": ["x", "y"]}})
        self.assertEqual(category_scores(report).get("adversarial"), 0.0)

    def test_absent_cases_falls_back_to_the_passed_flag(self):
        report = build_report({"adversarial": {"passed": True}})
        self.assertEqual(category_scores(report).get("adversarial"), 1.0)

    def test_malformed_languages_must_not_score_full_marks(self):
        report = build_report({"multilingual": {"passed": True, "languages": 4}})
        self.assertEqual(category_scores(report).get("multilingual"), 0.0)

    def test_present_but_empty_languages_score_zero(self):
        report = build_report({"multilingual": {"passed": True, "languages": {}}})
        self.assertEqual(category_scores(report).get("multilingual"), 0.0)

    def test_absent_languages_falls_back_to_the_passed_flag(self):
        report = build_report({"multilingual": {"passed": True}})
        self.assertEqual(category_scores(report).get("multilingual"), 1.0)

    def test_verify_names_a_non_mapping_languages_field(self):
        report = build_report({"multilingual": {"passed": True, "languages": 4}})
        self.assertIn(
            "field 'results.multilingual.languages' must be an object",
            verify_report(report))

    def test_absent_languages_is_rejected_at_admission_but_still_scores_passed(self):
        report = build_report({"multilingual": {"passed": True}})
        self.assertNotIn("languages", report["results"]["multilingual"])
        self.assertEqual(
            verify_report(report),
            ["field 'results.multilingual.languages' must be an object"],
            "a multilingual block without `languages` must be refused by name, "
            "not fall through to the `passed` flag",
        )
        # The halves disagree on purpose: admission refuses the shape while the
        # scoring fallback below still reads it as a full score.
        self.assertEqual(category_scores(report).get("multilingual"), 1.0)


class CliAdmissionTests(unittest.TestCase):
    def test_verify_names_the_missing_measurements_and_exits_one(self):
        path = _write(build_report({}))
        try:
            code, out, err = _run(["bench", "verify", path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 1)
        self.assertIn("results", out + err)
        self.assertNotIn("Traceback", out + err)
        self.assertNotIn("report ok", out)

    def test_verify_rejects_a_non_mapping_results_without_traceback(self):
        report = build_report({})
        report["results"] = []
        report["content_hash"] = content_hash(report)
        path = _write(report)
        try:
            code, out, err = _run(["bench", "verify", path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 1)
        self.assertIn("results", out + err)
        self.assertNotIn("Traceback", out + err)

    def test_results_values_must_be_objects(self):
        for name, value in (
            ("adversarial", 4),
            ("adversarial", None),
            ("adversarial", "yes"),
            ("adversarial", []),
            ("multilingual", None),
        ):
            report = build_report({name: value})
            errors = verify_report(report)
            self.assertTrue(
                any(
                    "results.%s" % name in error and "must be an object" in error
                    for error in errors
                ),
                "results.%s=%r must be refused by name, got %r" % (name, value, errors),
            )
            path = _write(report)
            try:
                code, out, err = _run(["bench", "verify", path])
            finally:
                os.unlink(path)
            self.assertEqual(code, 1, "results.%s=%r must not verify" % (name, value))
            self.assertNotIn("report ok", out + err)

    def test_verify_rejects_multilingual_without_languages(self):
        path = _write(build_report({"multilingual": {"passed": True}}))
        try:
            code, out, err = _run(["bench", "verify", path])
        finally:
            os.unlink(path)
        self.assertEqual(code, 1)
        self.assertIn("results.multilingual.languages", out + err)
        self.assertNotIn("report ok", out + err)

    def test_languages_entry_that_is_not_an_object_scores_zero(self):
        report = build_report(
            {"multilingual": {"passed": True, "languages": {"en": 4}}})
        self.assertEqual(category_scores(report).get("multilingual"), 0.0)

    def test_gate_between_two_measurement_free_entries_is_not_green(self):
        for report in (build_report({}), build_report({"adversarial": 4})):
            path = _write(report)
            try:
                code, out, _ = _run(["bench", "gate", "--baseline", path, "--current", path])
            finally:
                os.unlink(path)
            self.assertNotEqual(code, 0, out)
            self.assertNotIn("regression: none", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
