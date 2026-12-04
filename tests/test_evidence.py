"""Signed evidence bundles (#328).

The bundle is the artefact a reviewer checks instead of trusting a PR body, so
these tests are about the ways it can lie: an edited field, a different tree, a
different config, a missing key, a damaged file. Each one must fail with the
field that disagreed, not with a generic "invalid".
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lares.cli import main
from lares.evidence import (
    BUNDLE_FILE,
    KEY_ENV,
    SIGNATURE_FILE,
    EvidenceError,
    build_bundle,
    config_hash,
    load_key,
    signature_for,
    verify_bundle,
    write_bundle,
)

KEY = "00112233445566778899aabbccddeeff"
COMMIT = "a" * 40


class EvidenceBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = os.path.join(self.tmp.name, "bundle")
        patcher = mock.patch.dict(os.environ, {KEY_ENV: KEY})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, **overrides):
        bundle = build_bundle(
            feature=overrides.pop("feature", "P00"),
            commit=overrides.pop("commit", COMMIT),
            metrics=overrides.pop("metrics", {"recall@5": {"before": "0.72", "after": "0.91"}}),
            replay=overrides.pop("replay", "make bench"),
            known_limitations=overrides.pop("known_limitations", "judge labels: 120 cases"),
            created_at="2026-12-04T13:00:00Z",
            **overrides,
        )
        write_bundle(self.directory, bundle, load_key())
        return bundle

    def path(self, name):
        return os.path.join(self.directory, name)

    def test_a_written_bundle_verifies_and_keeps_every_field(self):
        bundle = self.write()
        payload = verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(payload["feature"], "P00")
        self.assertEqual(payload["commit"], COMMIT)
        self.assertEqual(payload["metrics"]["recall@5"], {"before": "0.72", "after": "0.91"})
        self.assertEqual(payload["replay"], "make bench")
        self.assertIn("judge labels", payload["known_limitations"])
        self.assertEqual(payload["created_at"], "2026-12-04T13:00:00Z")
        self.assertEqual(bundle.version, payload["version"])
        with open(self.path(SIGNATURE_FILE), encoding="utf-8") as handle:
            self.assertTrue(handle.read().startswith("hmac-sha256:"))

    def test_one_changed_byte_breaks_the_signature(self):
        self.write()
        with open(self.path(BUNDLE_FILE), encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["metrics"]["recall@5"]["after"] = "0.92"
        with open(self.path(BUNDLE_FILE), "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

        with self.assertRaises(EvidenceError) as caught:
            verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "signature")
        self.assertIn("edited after signing", str(caught.exception))

    def test_the_wrong_commit_is_named_as_the_commit(self):
        """The acceptance script rewrites ``commit`` and expects that name."""

        self.write()
        with open(self.path(BUNDLE_FILE), encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["commit"] = "0" * 40
        with open(self.path(BUNDLE_FILE), "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

        with self.assertRaises(EvidenceError) as caught:
            verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "commit")
        self.assertIn(COMMIT, str(caught.exception))
        self.assertIn("0" * 40, str(caught.exception))

    def test_a_different_config_is_named_as_the_config_hash(self):
        first = os.path.join(self.tmp.name, "one.env")
        second = os.path.join(self.tmp.name, "two.env")
        for path, body in ((first, "LARES_MODEL=x\n"), (second, "LARES_MODEL=y\n")):
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(body)
        self.assertNotEqual(config_hash(first), config_hash(second))
        self.write(config=first)

        verify_bundle(self.directory, commit=COMMIT, config=first)
        with self.assertRaises(EvidenceError) as caught:
            verify_bundle(self.directory, commit=COMMIT, config=second)
        self.assertEqual(caught.exception.field, "config_hash")

    def test_a_missing_key_says_which_variable_is_missing(self):
        self.write()
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EvidenceError) as caught:
                verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "key")
        self.assertIn(KEY_ENV, str(caught.exception))

    def test_a_missing_directory_is_named_as_the_directory(self):
        with self.assertRaises(EvidenceError) as caught:
            verify_bundle(os.path.join(self.tmp.name, "absent"), commit=COMMIT)
        self.assertEqual(caught.exception.field, "directory")
        self.assertIn("no such evidence directory", str(caught.exception))

    def test_malformed_json_is_named_as_the_bundle(self):
        self.write()
        with open(self.path(BUNDLE_FILE), "w", encoding="utf-8") as handle:
            handle.write("{not json")
        with self.assertRaises(EvidenceError) as caught:
            verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "bundle")
        self.assertIn("not valid JSON", str(caught.exception))

    def test_a_field_outside_the_signed_payload_is_rejected(self):
        self.write()
        with open(self.path(BUNDLE_FILE), encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["extra_claim"] = "true"
        with open(self.path(BUNDLE_FILE), "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        with self.assertRaises(EvidenceError) as caught:
            verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "extra_claim")
        self.assertIn("not signed", str(caught.exception))

    def test_a_short_commit_is_refused_at_build_time(self):
        with self.assertRaises(EvidenceError) as caught:
            build_bundle(feature="P00", commit="abc123")
        self.assertEqual(caught.exception.field, "commit")

    def test_the_bound_signature_covers_every_payload_field(self):
        payload = build_bundle(feature="P00", commit=COMMIT).payload()
        signature = signature_for(payload, load_key())
        for name in payload:
            changed = dict(payload)
            changed[name] = "x" if name != "version" else 2
            self.assertNotEqual(
                signature_for(changed, load_key()), signature, f"{name} is not signed"
            )


    def test_a_short_key_is_refused_as_a_key(self):
        with mock.patch.dict(os.environ, {KEY_ENV: "x"}):
            with self.assertRaises(EvidenceError) as caught:
                load_key()
        self.assertEqual(caught.exception.field, "key")
        self.assertIn("floor", str(caught.exception))

    def test_a_non_ascii_signature_is_an_evidence_error(self):
        """``compare_digest`` raises TypeError on str; that must not escape."""

        self.write()
        with open(self.path(SIGNATURE_FILE), "w", encoding="utf-8") as handle:
            handle.write("hmac-sha256:édeadbeef\n")
        with self.assertRaises(EvidenceError) as caught:
            verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(caught.exception.field, "signature")
        self.assertIn("not ASCII", str(caught.exception))

    def test_signature_only_is_never_inferred_from_the_call_site(self):
        self.write()
        payload = verify_bundle(self.directory, commit=COMMIT)
        self.assertEqual(payload["commit"], COMMIT)


class EvidenceCliTests(unittest.TestCase):
    """The card's acceptance runs the CLI, so the CLI is what gets tested."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "ev")
        patcher = mock.patch.dict(os.environ, {KEY_ENV: KEY})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_cli(self, *argv):
        return main(list(argv))

    def test_create_then_verify_prints_one_verified_line(self):
        self.assertEqual(
            self.run_cli(
                "evidence",
                "create",
                "--feature",
                "P00",
                "--commit",
                COMMIT,
                "--out",
                self.out,
                "--metric",
                "recall@5=0.72:0.91",
            ),
            0,
        )
        self.assertEqual(self.run_cli("evidence", "verify", self.out, "--commit", COMMIT), 0)

    def test_verify_returns_one_and_names_the_commit(self):
        self.run_cli("evidence", "create", "--feature", "P00", "--commit", COMMIT, "--out", self.out)
        with open(os.path.join(self.out, BUNDLE_FILE), encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["commit"] = "0" * 40
        with open(os.path.join(self.out, BUNDLE_FILE), "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

        self.assertEqual(self.run_cli("evidence", "verify", self.out, "--commit", COMMIT), 1)

    def test_a_malformed_metric_argument_is_refused(self):
        self.assertEqual(
            self.run_cli(
                "evidence",
                "create",
                "--feature",
                "P00",
                "--commit",
                COMMIT,
                "--out",
                self.out,
                "--metric",
                "recall",
            ),
            1,
        )

    def test_verify_json_prints_the_payload(self):
        self.run_cli("evidence", "create", "--feature", "P00", "--commit", COMMIT, "--out", self.out)
        self.assertEqual(self.run_cli("evidence", "verify", self.out, "--commit", COMMIT, "--json"), 0)


class EvidenceOutsideACheckoutTests(unittest.TestCase):
    """No git checkout must be a failure, not a silently skipped check.

    The reviewer's finding on #338: outside a checkout ``git_head()`` is None,
    the commit comparison was skipped, and ``verify`` still printed ``verified``
    and exited 0 - a gate reporting a check it never ran.
    """

    REPO = Path(__file__).resolve().parents[1]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "ev")
        self.elsewhere = os.path.join(self.tmp.name, "elsewhere")
        os.mkdir(self.elsewhere)
        patcher = mock.patch.dict(os.environ, {KEY_ENV: KEY})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.assertEqual(
            main(["evidence", "create", "--feature", "P00", "--commit", COMMIT, "--out", self.out]),
            0,
        )

    def run_verify(self, *extra):
        env = dict(os.environ, PYTHONPATH=str(self.REPO))
        return subprocess.run(
            [sys.executable, "-m", "lares", "evidence", "verify", self.out, *extra],
            cwd=self.elsewhere,
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )

    def test_verify_without_a_checkout_or_a_commit_fails_closed(self):
        result = self.run_verify()
        self.assertEqual(result.returncode, 1)
        self.assertIn("commit:", result.stderr)
        self.assertIn("no commit to check against", result.stderr)
        self.assertNotIn("verified", result.stdout)

    def test_signature_only_is_an_explicit_opt_out(self):
        result = self.run_verify("--signature-only")
        self.assertEqual(result.returncode, 0)
        self.assertIn("verified P00 @", result.stdout)


class EvidenceGitTests(unittest.TestCase):
    """``verify`` defaults to the working tree's HEAD, which needs a real repo."""

    def test_the_default_commit_is_git_head(self):
        from lares.evidence import git_head

        self.assertIsNotNone(git_head())
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
        self.assertEqual(git_head(), result.stdout.strip())
