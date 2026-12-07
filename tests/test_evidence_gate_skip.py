"""The evidence gate fails closed when this runner has no key (#351).

A PR that closes an ``audit:required`` card cannot be verified on a runner
without ``LARES_EVIDENCE_KEY``, and a green check that verified nothing is worse
than a red one. So the default is ``fail (key)``: the gate only reports ``skip``
when the caller asks for it with ``--allow-skip-key``, which CI never passes.
These tests hold the line between the three outcomes - pass, fail, skip - and
pin that the skip is an explicit, warned-about decision rather than a quieter
pass.
"""

from __future__ import annotations

import importlib.util
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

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
        # ``GITHUB_ACTIONS`` is deliberately mocked, never inherited: on a
        # GitHub runner it is ``true``, and an inherited value would make the
        # annotation assertions pass for the wrong reason (or fail on a laptop).
        environment = {
            key: value
            for key, value in os.environ.items()
            if key
            not in (self.module.KEY_ENV, self.module.KEY_FILE_ENV, "GITHUB_ACTIONS")
        }
        environment.update(env or {})
        out = io.StringIO()
        with mock.patch.dict(os.environ, environment, clear=True):
            with redirect_stdout(out):
                code = self.module.main(
                    ["--required", "57", "--commit", "a" * 40, *extra]
                )
        return code, out.getvalue()

    def test_no_key_fails_closed_by_default(self):
        # The release blocker: a runner without the key used to exit 0 here,
        # so a green evidence check proved that zero bundles were verified.
        code, out = self.run_gate("--body", self.body())
        self.assertEqual(code, 1, out)
        self.assertIn("evidence gate: fail (key)", out)
        self.assertNotIn("evidence gate: skip", out)
        self.assertNotIn("evidence gate: pass", out)

    def test_allow_skip_key_is_the_only_way_to_skip(self):
        code, out = self.run_gate("--body", self.body(), "--allow-skip-key")
        self.assertEqual(code, 0, out)
        self.assertIn("evidence gate: skip (key)", out)
        # A skip is not a pass, and the output must not read like one.
        self.assertNotIn("evidence gate: pass", out)

    def test_the_skip_names_what_went_unverified(self):
        code, out = self.run_gate("--body", self.body(), "--allow-skip-key")
        self.assertEqual(code, 0, out)
        self.assertIn("#57", out)
        self.assertIn("evidence/57", out)
        self.assertIn("not evidence of verification", out)

    def test_the_skip_is_a_warning_annotation_on_actions(self):
        code, out = self.run_gate(
            "--body",
            self.body(),
            "--allow-skip-key",
            env={"GITHUB_ACTIONS": "true"},
        )
        self.assertEqual(code, 0, out)
        self.assertIn(
            "::warning title=evidence gate skipped (key)::", out
        )

    def test_no_annotation_outside_actions(self):
        code, out = self.run_gate("--body", self.body(), "--allow-skip-key")
        self.assertEqual(code, 0, out)
        self.assertNotIn("::warning", out)

    def test_a_key_plus_a_missing_bundle_still_fails(self):
        # The whole safety argument: if this ever returns 0, "skip when
        # unkeyed" has become "pass when unkeyed".
        code, out = self.run_gate("--body", self.body(), env={self.module.KEY_ENV: KEY})
        self.assertEqual(code, 1, out)
        self.assertIn("evidence gate: fail", out)

    def test_require_key_still_fails(self):
        # Kept for callers that passed it before fail-closed became the default.
        code, out = self.run_gate("--body", self.body(), "--require-key")
        self.assertEqual(code, 1, out)
        self.assertNotIn("evidence gate: skip", out)
        self.assertNotIn("::warning", out)
        self.assertIn("evidence gate: fail (key)", out)

    def test_require_key_wins_over_allow_skip(self):
        # Contradictory flags must not produce a green check that says "skip":
        # argparse refuses the pair instead of picking one silently.
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                self.run_gate(
                    "--body", self.body(), "--require-key", "--allow-skip-key"
                )
        self.assertNotEqual(caught.exception.code, 0)

    def test_a_key_file_counts_as_present(self):
        # The file form is the one an operator uses outside CI, so a runner that
        # sets only the path must not be told it has no key.
        self.assertTrue(self.module.KEY_FILE_ENV)
        key_file = self.tmp / "key.hex"
        key_file.write_text(KEY + "\n", encoding="utf-8")
        code, out = self.run_gate(
            "--body", self.body(), env={self.module.KEY_FILE_ENV: str(key_file)}
        )
        self.assertNotIn("skip", out)
        self.assertEqual(code, 1, out)


if __name__ == "__main__":
    unittest.main()
