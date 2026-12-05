"""The evidence gate's third outcome: skip when this runner has no key (#351).

A PR that closes an ``audit:required`` card cannot be verified on a runner
without ``LARES_EVIDENCE_KEY``; before #351 that runner failed the gate with
``field=key``, which made ``Fixes #n`` unusable and said nothing about the
bundle. The gate now distinguishes three outcomes - pass, fail, and skip - and
these tests hold the line between them: the skip must not swallow a bundle that
is actually wrong, and it must still name what went unverified.
"""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Imported from the library, not from the script under test: the script's
# re-export is new in this PR, and a test that reads it cannot even load against
# the base tree - it errors instead of proving the old behaviour was wrong.
from lares.evidence import KEY_ENV, KEY_FILE_ENV  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_evidence_bundle.py"
KEY = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"


def load_script():
    spec = importlib.util.spec_from_file_location("check_evidence_bundle_skip", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvidenceGateSkipTest(unittest.TestCase):
    def setUp(self):
        self.module = load_script()
        self.tmp = Path(tempfile.mkdtemp(prefix="evidence-skip-"))

    def body(self, *, bundle=True):
        text = "Closes #57\n"
        if bundle:
            text += "Evidence-Bundle: evidence/57\n"
        path = self.tmp / "body.md"
        path.write_text(text, encoding="utf-8")
        return str(path)

    def run_gate(self, *extra, env=None):
        environment = {
            key: value
            for key, value in os.environ.items()
            # The runner's own environment is scrubbed too: CI sets
            # GITHUB_ACTIONS=true, so a test that means "outside Actions" and
            # one that means "inside" must each say so rather than inherit it.
            if key not in (KEY_ENV, KEY_FILE_ENV, "GITHUB_ACTIONS")
        }
        environment.update(env or {})
        out = io.StringIO()
        with mock.patch.dict(os.environ, environment, clear=True):
            with redirect_stdout(out):
                try:
                    code = self.module.main(
                        ["--required", "57", "--commit", "a" * 40, *extra]
                    )
                except SystemExit as exc:
                    # argparse refuses an unknown flag - which is what
                    # `--require-key` is on the base tree. Recorded as a return
                    # code so the base tree fails on an assertion, never on a
                    # structural error that proves nothing about behaviour.
                    code = exc.code if isinstance(exc.code, int) else 2
        return code, out.getvalue()

    def test_no_key_skips_instead_of_failing(self):
        code, out = self.run_gate("--body", self.body())
        self.assertEqual(code, 0, out)
        self.assertIn("evidence gate: skip (key)", out)
        # A skip is not a pass, and the output must not read like one.
        self.assertNotIn("evidence gate: pass", out)

    def test_the_skip_names_what_went_unverified(self):
        code, out = self.run_gate("--body", self.body())
        self.assertEqual(code, 0, out)
        self.assertIn("#57", out)
        self.assertIn("evidence/57", out)
        self.assertIn("not evidence of verification", out)

    def test_a_key_plus_a_missing_bundle_still_fails(self):
        # The whole safety argument: if this ever returns 0, "skip when
        # unkeyed" has become "pass when unkeyed".
        code, out = self.run_gate("--body", self.body(), env={KEY_ENV: KEY})
        self.assertEqual(code, 1, out)
        self.assertIn("evidence gate: fail", out)

    def test_require_key_turns_the_skip_back_into_a_failure(self):
        code, out = self.run_gate("--body", self.body(), "--require-key")
        self.assertEqual(code, 1, out)
        self.assertNotIn("skip", out)
        self.assertIn("key", out)

    def test_in_actions_the_skip_is_an_annotation_not_just_stdout(self):
        # Review finding: the job stayed green with the only trace in the log.
        code, out = self.run_gate("--body", self.body(), env={"GITHUB_ACTIONS": "true"})
        self.assertEqual(code, 0, out)
        self.assertIn("::warning title=evidence gate skipped (key)::", out)

    def test_outside_actions_no_annotation_is_printed(self):
        code, out = self.run_gate("--body", self.body())
        self.assertEqual(code, 0, out)
        self.assertNotIn("::warning", out)

    def test_a_key_file_counts_as_present(self):
        # The file form is the one an operator uses outside CI, so a runner that
        # sets only the path must not be told it has no key.
        self.assertTrue(KEY_FILE_ENV)
        key_file = self.tmp / "key.hex"
        key_file.write_text(KEY + "\n", encoding="utf-8")
        code, out = self.run_gate(
            "--body", self.body(), env={KEY_FILE_ENV: str(key_file)}
        )
        self.assertNotIn("skip", out)
        self.assertEqual(code, 1, out)


if __name__ == "__main__":
    unittest.main()
