import ast
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIRECTORIES = (ROOT / "examples" / "common", ROOT / "examples" / "cli_companion")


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
        for directory in DIRECTORIES:
            for path in sorted(directory.glob("**/*.py")):
                extra = sorted(
                    imported_roots(ast.parse(path.read_text(encoding="utf-8")))
                    - allowed
                )
                if extra:
                    failures.append("{}: {}".format(path.relative_to(ROOT), extra))
        self.assertEqual(failures, [], "non-stdlib imports in examples")
