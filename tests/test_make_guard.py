"""Boundary tests for the Makefile swallow guard (#130)."""

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_make_swallow.py"
_spec = importlib.util.spec_from_file_location("check_make_swallow", SCRIPT)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def recipe(target, body):
    return f"{target}:\n\t{body}\n"


class SwallowGuardTests(unittest.TestCase):
    def test_the_swallow_forms_the_fixes_removed_are_caught(self):
        for body in (
            'ruff check . || echo "ruff not installed; skipping"',
            "ruff check . || :",
            "coverage report --fail-under=80 || exit 0",
            'coverage run -m unittest discover -s tests || echo "skipping"',
        ):
            with self.subTest(body=body):
                for target in ("lint", "coverage"):
                    with self.subTest(target=target):
                        self.assertTrue(
                            guard.swallowed_recipes(recipe(target, body))
                        )

    def test_known_blind_spots_are_not_flagged(self):
        # Documented in CONTRIBUTING.md: this guard only knows the `||` form.
        for body in (
            "ruff check . ; true",
            "cmd ; true",
            "-ruff check .",
        ):
            with self.subTest(body=body):
                self.assertEqual(guard.swallowed_recipes(recipe("lint", body)), [])

    def test_a_comment_mentioning_the_swallow_is_not_a_command(self):
        makefile = (
            "lint:\n"
            "\t# never write `cmd || echo skipped` here\n"
            "\truff check .\n"
        )
        self.assertEqual(guard.swallowed_recipes(makefile), [])

    def test_indented_continuation_comment_is_ignored(self):
        makefile = (
            "coverage:\n"
            "\t\t# `|| exit 0` is banned in this target\n"
            "\tcoverage report --fail-under=80\n"
        )
        self.assertEqual(guard.swallowed_recipes(makefile), [])

    def test_comment_and_real_swallow_together_flag_only_the_command(self):
        makefile = (
            "coverage:\n"
            "\t# `|| echo` is banned\n"
            "\tcoverage report || exit 0\n"
        )
        findings = guard.swallowed_recipes(makefile)
        self.assertEqual(len(findings), 1)
        self.assertIn("coverage:3:", findings[0])

    def test_targets_other_than_the_gating_pair_are_out_of_scope(self):
        self.assertEqual(
            guard.swallowed_recipes(recipe("fmt", "ruff format . || true")), []
        )

    def test_no_recipe_means_no_findings(self):
        makefile = "lint:\ncoverage:\n\tcoverage report\n"
        self.assertEqual(guard.swallowed_recipes(makefile), [])


if __name__ == "__main__":
    unittest.main()
