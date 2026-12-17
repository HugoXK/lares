import ast
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
# Deliberately SDK-specific: this sample drives the official OpenAI client and
# is not one of the copyable stdlib examples.
SDK_SAMPLES = {"examples/openai_compat.py"}


def imported_roots(tree):
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            roots.add(node.module.split(".")[0])
    return roots


class ExampleStdlibTests(unittest.TestCase):
    """The copyable clients stay stdlib-only; the OpenAI sample is SDK-specific."""

    def test_examples_import_only_the_standard_library(self):
        allowed = set(getattr(sys, "stdlib_module_names", ()))
        allowed.update({"examples", "__future__"})
        failures = []
        scanned = []
        for path in sorted(EXAMPLES.glob("**/*.py")):
            relative = path.relative_to(ROOT).as_posix()
            if relative in SDK_SAMPLES:
                continue
            scanned.append(relative)
            extra = sorted(
                imported_roots(ast.parse(path.read_text(encoding="utf-8")))
                - allowed
            )
            if extra:
                failures.append("{}: {}".format(relative, extra))
        self.assertIn("examples/common/client.py", scanned)
        self.assertIn("examples/cli_companion/main.py", scanned)
        self.assertIn("examples/telegram_bot/main.py", scanned)
        self.assertEqual(failures, [], "non-stdlib imports in examples")
