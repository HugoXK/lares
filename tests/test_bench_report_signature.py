"""P64j: signed bench reports — HMAC admission over the canonical payload."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import report as bench_report
from lares.cli import main

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "bench_report.json")
KEY = "test-signing-key"
PASSING = {
    "companionbench": {"passed": True},
    "adversarial": {"passed": True, "cases": [{"id": "a", "passed": True}]},
    "multilingual": {"passed": True, "languages": {"en": {"passed": True}}},
    "long-horizon": {"passed": True},
}
PREFIX = "hmac-sha256:"


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _load():
    with open(FIXTURE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write(payload):
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    )
    with handle:
        json.dump(payload, handle)
    return handle.name


def _env(key):
    return mock.patch.dict(os.environ, {"LARES_BENCH_SIGNING_KEY": key})


def _sample():
    return bench_report.build_report({"companionbench": {"passed": True}})


class SigningTests(unittest.TestCase):
    def test_round_trip_and_wrong_key(self):
        report = _sample()
        signed = bench_report.sign_report(report, KEY)
        self.assertEqual(bench_report.verify_signature(signed, KEY), [])
        self.assertEqual(
            bench_report.verify_signature(signed, "another-key"), ["signature mismatch"]
        )
        self.assertEqual(bench_report.verify_report(signed, KEY), [])
        self.assertEqual(bench_report.verify_report(report, KEY), ["missing signature"])
        self.assertEqual(bench_report.verify_report(report), [])
        self.assertEqual(report["content_hash"], signed["content_hash"])

    def test_signing_does_not_change_the_content_hash(self):
        report = _sample()
        signed = bench_report.sign_report(report, KEY)
        self.assertEqual(bench_report.content_hash(signed), report["content_hash"])
        self.assertEqual(bench_report.content_hash(signed), bench_report.content_hash(report))

    def test_build_report_signs_only_when_a_key_is_given(self):
        unsigned = _sample()
        signed = bench_report.build_report({"companionbench": {"passed": True}}, key=KEY)
        self.assertNotIn(bench_report.SIGNATURE_FIELD, unsigned)
        self.assertTrue(signed[bench_report.SIGNATURE_FIELD].startswith(PREFIX))
        self.assertEqual(len(signed[bench_report.SIGNATURE_FIELD]), len(PREFIX) + 64)
        self.assertEqual(unsigned["content_hash"], signed["content_hash"])
        self.assertEqual(bench_report.verify_signature(signed, KEY), [])

    def test_malformed_signature_is_a_named_reject(self):
        signed = bench_report.sign_report(_sample(), KEY)
        for bad in ("", "hmac-sha256:not-hex", "sha256:" + "0" * 64, 5, ["x"]):
            broken = dict(signed)
            broken["signature"] = bad
            errors = bench_report.verify_signature(broken, KEY)
            self.assertEqual(len(errors), 1, bad)
            self.assertIn("'signature'", errors[0], bad)
            self.assertIn("hmac-sha256:<hex>", errors[0], bad)

    def test_missing_signature_is_its_own_reason(self):
        errors = bench_report.verify_signature(_sample(), KEY)
        self.assertEqual(errors, ["missing signature"])

    def test_key_is_never_written_into_the_report(self):
        document = json.dumps(
            bench_report.build_report({"companionbench": {"passed": True}}, key=KEY)
        )
        self.assertNotIn(KEY, document)
        self.assertIn(PREFIX, document)


class CliSigningTests(unittest.TestCase):
    def test_bench_all_signs_from_the_environment(self):
        with _env(KEY):
            code, out, err = _run(["bench", "all", "--json"])
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertTrue(report["signature"].startswith(PREFIX))
        self.assertNotIn(KEY, out)
        path = _write(report)
        with _env(KEY):
            code, out, err = _run(["bench", "verify", path])
        self.assertEqual(code, 0, out + err)
        self.assertIn("report ok", out)

    def test_verify_with_a_different_key_fails(self):
        path = _write(bench_report.build_report({"companionbench": {"passed": True}}, key=KEY))
        with _env("another-key"):
            code, out, err = _run(["bench", "verify", path])
        self.assertEqual(code, 1)
        self.assertIn("signature mismatch", out + err)
        code, out, err = _run(["bench", "verify", path])
        self.assertEqual(code, 0, out + err)

    def test_key_set_rejects_an_unsigned_report(self):
        path = _write(_load())
        with _env(KEY):
            code, out, err = _run(["bench", "verify", path])
        self.assertEqual(code, 1)
        self.assertIn("missing signature", out + err)

    def test_payload_tamper_reports_the_hash_first(self):
        report = bench_report.build_report({"companionbench": {"passed": True}}, key=KEY)
        report["results"]["companionbench"]["passed"] = False
        path = _write(report)
        with _env(KEY):
            code, out, err = _run(["bench", "verify", path])
        self.assertEqual(code, 1)
        self.assertIn("content_hash mismatch", out + err)

    def test_gate_still_accepts_an_unsigned_baseline_without_a_key(self):
        baseline = _write(bench_report.build_report(json.loads(json.dumps(PASSING))))
        current = _write(bench_report.build_report(json.loads(json.dumps(PASSING))))
        code, out, err = _run(["bench", "gate", "--baseline", baseline, "--current", current])
        self.assertEqual(code, 0, out + err)

    def test_gate_requires_a_signature_once_a_key_is_set(self):
        unsigned = _write(bench_report.build_report(json.loads(json.dumps(PASSING))))
        with _env(KEY):
            code, out, err = _run(
                ["bench", "gate", "--baseline", unsigned, "--current", unsigned]
            )
        self.assertEqual(code, 1)
        self.assertIn("missing signature", out + err)



LEADERBOARD_FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "leaderboard_entries.json"
)


def _load_leaderboard():
    with open(LEADERBOARD_FIXTURE, "r", encoding="utf-8") as handle:
        return json.load(handle)


class LeaderboardSigningTests(unittest.TestCase):
    """Security review of #219: the leaderboard path must honour the same key."""

    def test_key_set_rejects_an_unsigned_leaderboard(self):
        code, out, err = _run(["bench", "leaderboard", LEADERBOARD_FIXTURE])
        self.assertEqual(code, 0, out + err)
        with _env(KEY):
            code, out, err = _run(["bench", "leaderboard", LEADERBOARD_FIXTURE])
        self.assertEqual(code, 1)
        self.assertIn("missing signature", out + err)
        self.assertNotIn("CompanionBench leaderboard", out)

    def test_signed_leaderboard_ranks_exactly_as_without_a_key(self):
        entries = _load_leaderboard()
        signed = [bench_report.sign_report(entry, KEY) for entry in entries]
        path = _write(signed)
        self.addCleanup(os.unlink, path)
        code, keyless_out, keyless_err = _run(["bench", "leaderboard", LEADERBOARD_FIXTURE])
        self.assertEqual(code, 0, keyless_err)
        with _env(KEY):
            code, out, err = _run(["bench", "leaderboard", path])
        self.assertEqual(code, 0, out + err)
        self.assertEqual(out, keyless_out)

    def test_foreign_key_leaderboard_is_rejected_by_name(self):
        entries = _load_leaderboard()
        signed = [bench_report.sign_report(entry, "another-key") for entry in entries]
        path = _write(signed)
        self.addCleanup(os.unlink, path)
        with _env(KEY):
            code, out, err = _run(["bench", "leaderboard", path])
        self.assertEqual(code, 1)
        self.assertIn("signature mismatch", out + err)
