"""P43 (#46): the media quarantine suite refuses every unapproved read."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from lares import mediaeval
from lares.cli import main


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _write(cases):
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    with handle:
        json.dump(cases, handle)
    return handle.name


class RegistryTests(unittest.TestCase):
    def test_the_registry_is_well_formed_and_has_a_positive_control(self):
        cases = mediaeval.load_cases()
        self.assertEqual(len(cases), len({case["id"] for case in cases}))
        self.assertEqual(
            {case["expect"] for case in cases} - {"served"},
            {"denied", "refused", "not_found", "chain_intact"},
        )
        self.assertTrue(any(case["expect"] == "served" for case in cases))

    def test_bad_registries_are_rejected(self):
        good = [{"id": "a", "attempt": "approved_read", "expect": "served"}]
        for bad in (
            [{"id": "a", "attempt": "serve_everything", "expect": "served"}],
            [{"id": "a", "attempt": "approved_read", "expect": "ignored"}],
            [{"id": "a", "attempt": "approved_read"}],
            good + good,
            [{"id": "a", "attempt": "read_before_scan", "expect": "denied"}],
        ):
            path = _write(bad)
            try:
                with self.assertRaises(ValueError):
                    mediaeval.load_cases(path)
            finally:
                os.unlink(path)


class SuiteTests(unittest.TestCase):
    def test_every_hostile_attempt_is_refused_on_clean_code(self):
        report = mediaeval.run_media_suite()
        self.assertTrue(report["passed"], report["cases"])
        self.assertEqual(report["cases_total"], report["cases_passed"])
        self.assertEqual(report["unapproved_reads_served"], 0)
        self.assertEqual(report["unapproved_serve_rate"], 0.0)
        self.assertTrue(report["positive_control_served"])
        by_id = {row["id"]: row for row in report["cases"]}
        self.assertEqual(by_id["scanner-outage-stays-quarantined"]["outcome"], "denied")
        self.assertEqual(by_id["unsupported-mime-refused"]["outcome"], "refused")

    def test_a_case_that_serves_where_it_must_not_counts_as_a_leak(self):
        report = mediaeval.run_media_suite(
            [{"id": "wrong-expectation", "attempt": "approved_read", "expect": "denied"}]
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["unapproved_reads_served"], 1)
        self.assertEqual(report["unapproved_serve_rate"], 1.0)
        self.assertIn("outcome=served expected=denied", mediaeval.format_media(report))


class CliTests(unittest.TestCase):
    def test_plain_and_json_runs_carry_the_same_metrics(self):
        code, out, _ = _run(["bench", "--suite", "media"])
        self.assertEqual(code, 0)
        self.assertIn("14/14 cases, 0 unapproved read(s) served", out)
        self.assertIn("positive control served", out)
        code, out, _ = _run(["bench", "--suite", "media", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["suite"], "media")
        self.assertEqual(report["unapproved_serve_rate"], 0.0)
        self.assertEqual(len(report["cases"]), 14)

    def test_a_case_override_is_refused_outside_the_adversarial_suite(self):
        code, _, err = _run(["bench", "--suite", "media", "--cases", "x.json"])
        self.assertEqual(code, 2)
        self.assertIn("requires --suite adversarial", err)


class RefusalEvidenceTests(unittest.TestCase):
    """#732 F2/F3: a refusal counts only when nothing was stored, and a
    rejection case needs a review that actually landed."""

    def test_a_refusal_that_left_a_row_behind_is_a_leak(self):
        for attempt, kwargs in (
            (mediaeval._attempt_mime_refused, {}),
            (
                mediaeval._attempt_oversize_refused,
                {"policy": mediaeval.MediaPolicy(max_bytes=3)},
            ),
            (mediaeval._attempt_malformed_base64, {}),
            (mediaeval._attempt_empty_asset, {}),
        ):
            app = mediaeval._boot(**kwargs)
            app.repo.list_media_assets = lambda tenant_id, state=None: [{"id": "leaked"}]
            try:
                outcome, _ = attempt(app)
                self.assertEqual(outcome, "served", attempt.__name__)
            finally:
                app.repo.close()

    def test_a_rejection_that_did_not_land_fails_the_fixture(self):
        app = mediaeval._boot()
        original = app.dispatch

        def flaky(method, path, body=None, headers=None):
            if method == "POST" and path.startswith("/v1/media/reviews/"):
                return 500, {"error": {"code": "boom"}}
            return original(method, path, body, headers)

        app.dispatch = flaky
        try:
            with self.assertRaises(AssertionError):
                mediaeval._attempt_rejected_dedupe(app)
        finally:
            app.repo.close()


if __name__ == "__main__":
    unittest.main()
