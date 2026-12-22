"""The reference pages are generated, and each gate fails on real drift.

The cases mutate a temp copy (OpenAPI document, a parser, a docs tree) rather
than trusting the committed page, so a generator that silently truncates or a
link checker that always passes fails here.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_docs_links  # noqa: E402
import gen_docs_reference  # noqa: E402

from lares.cli import build_parser  # noqa: E402

OPERATIONS = ("get", "post", "put", "patch", "delete", "head", "options")


def _operations() -> int:
    document = json.loads((ROOT / "lares" / "openapi.json").read_text())
    return sum(
        1
        for item in document["paths"].values()
        for method in item
        if method in OPERATIONS
    )


class ApiReferenceTests(unittest.TestCase):
    def test_the_committed_page_is_current(self):
        completed = subprocess.run(
            [sys.executable, "scripts/gen_docs_reference.py", "--api", "--check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_the_page_names_every_operation(self):
        # Count headings instead of trusting the generator to write them all:
        # a silently truncated page fails the pin even though it still parses.
        page = (ROOT / "docs" / "reference" / "API.md").read_text()
        headings = [
            line
            for line in page.splitlines()
            if line.startswith("## ") and line.split()[1] in {m.upper() for m in OPERATIONS}
        ]
        self.assertEqual(len(headings), _operations())
        document = json.loads((ROOT / "lares" / "openapi.json").read_text())
        for path in document["paths"]:
            self.assertIn(path, page)

    def test_adding_a_path_makes_the_api_check_fail(self):
        document = json.loads((ROOT / "lares" / "openapi.json").read_text())
        document["paths"]["/v1/__drift__"] = {
            "get": {"summary": "drift probe", "responses": {"200": {}}}
        }
        with tempfile.TemporaryDirectory() as directory:
            changed = pathlib.Path(directory) / "openapi.json"
            changed.write_text(json.dumps(document))
            completed = subprocess.run(
                [
                    sys.executable,
                    "scripts/gen_docs_reference.py",
                    "--api",
                    "--check",
                    "--openapi",
                    str(changed),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
        self.assertEqual(completed.returncode, 1)
        self.assertIn("/v1/__drift__", completed.stdout)


class CliReferenceTests(unittest.TestCase):
    def test_the_committed_page_is_current(self):
        completed = subprocess.run(
            [sys.executable, "scripts/gen_docs_reference.py", "--cli", "--check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_adding_a_subparser_changes_the_rendered_page(self):
        # The generator imports the real parser, so a new subcommand is drift
        # without editing the generator. ``--check`` compares the same string.
        committed = (ROOT / "docs" / "reference" / "CLI.md").read_text()
        parser = build_parser()
        self.assertEqual(gen_docs_reference.render_cli(parser), committed)
        for action in parser._actions:
            if hasattr(action, "add_parser"):
                action.add_parser("__drift__", help="drift probe")
                break
        self.assertNotEqual(gen_docs_reference.render_cli(parser), committed)
        self.assertIn("lares __drift__", gen_docs_reference.render_cli(parser))


class HomePageTests(unittest.TestCase):
    def test_the_committed_home_page_is_current(self):
        completed = subprocess.run(
            [sys.executable, "scripts/gen_docs_reference.py", "--home", "--check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_the_home_page_rewrites_only_repository_root_links(self):
        rendered = gen_docs_reference.render_home(
            "# Home\n\n"
            "[design](docs/DESIGN.md#principle)\n"
            "[source](lares/memory.py)\n"
            "[external](https://example.com/x)\n"
            "[anchor](#home)\n"
            '[missing](docs/__absent__.md)\n'
            '<img src="docs/images/lares-wordmark.svg">\n'
        )
        self.assertIn("(DESIGN.md#principle)", rendered)
        self.assertIn(
            "(https://github.com/HugoXK/lares/blob/main/lares/memory.py)",
            rendered,
        )
        self.assertIn("(https://example.com/x)", rendered)
        self.assertIn("(#home)", rendered)
        # A docs/ path that does not exist is not silently pointed at a 404.
        self.assertIn(
            "(https://github.com/HugoXK/lares/blob/main/docs/__absent__.md)",
            rendered,
        )
        self.assertIn('src="images/lares-wordmark.svg"', rendered)
        self.assertTrue(
            rendered.startswith(gen_docs_reference.HEADER), rendered[:80]
        )

    def test_a_dot_prefixed_link_is_normalised_to_the_site_path(self):
        # ``./docs/DESIGN.md`` names the same page as ``docs/DESIGN.md``; without
        # normalisation the leading ``./`` survives and the site link 404s (#70 F2).
        rendered = gen_docs_reference.render_home(
            "# Home\n\n[design](./docs/DESIGN.md#principle)\n"
        )
        self.assertIn("(DESIGN.md#principle)", rendered)

    def test_a_directory_or_escaping_link_keeps_the_repository_view(self):
        # A directory is not a page, and neither is a path above the repository
        # root: both must stay at the GitHub blob URL instead of a site 404.
        rendered = gen_docs_reference.render_home(
            "# Home\n\n[adr](docs/adr/)\n[up](../README.md)\n"
        )
        self.assertIn(
            "(https://github.com/HugoXK/lares/blob/main/docs/adr/)", rendered
        )
        self.assertIn(
            "(https://github.com/HugoXK/lares/blob/main/../README.md)", rendered
        )

    def test_a_readme_edit_is_drift_against_the_committed_page(self):
        # ``--check`` compares the rendered README with the committed page, so
        # a README edit that was never regenerated is exactly this difference.
        committed = gen_docs_reference.HOME_PAGE.read_text()
        self.assertEqual(
            gen_docs_reference.render_home(gen_docs_reference.README.read_text()),
            committed,
        )
        self.assertNotEqual(
            gen_docs_reference.render_home("# Different\n"), committed
        )


class LinkCheckTests(unittest.TestCase):
    def test_a_broken_relative_link_and_anchor_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            docs = root / "docs"
            docs.mkdir()
            (docs / "INTRO.md").write_text(
                "# Hello\n\n"
                "[missing file](MISSING.md)\n"
                "[missing anchor](#nope)\n"
                "[good anchor](#hello)\n"
            )
            (root / "README.md").write_text("[good page](docs/INTRO.md)\n")
            errors = check_docs_links.check(root)
        self.assertEqual(len(errors), 2, errors)
        self.assertTrue(any("MISSING.md" in error for error in errors))
        self.assertTrue(any("#nope" in error for error in errors))

    def test_the_committed_tree_has_no_broken_links(self):
        self.assertEqual(check_docs_links.check(ROOT), [])


class NavCompletenessTests(unittest.TestCase):
    """Every page under docs/ must be reachable from the site nav (#70 review F1).

    ``mkdocs build --strict`` only logs this as INFO, so a page that exists but
    is absent from the nav builds green while being unreachable from the site.
    These assertions are what makes the next ADR unable to drift out unnoticed.
    """

    def _nav_targets(self):
        lines = (ROOT / "mkdocs.yml").read_text(encoding="utf-8").splitlines()
        targets = []
        in_nav = False
        for line in lines:
            if line.strip() == "nav:":
                in_nav = True
                continue
            if not in_nav:
                continue
            if not line.startswith((" ", "\t")):
                break
            entry = line.strip()
            if not entry.startswith("- ") or ":" not in entry:
                continue
            target = entry.rsplit(":", 1)[1].strip()
            if target.endswith(".md"):
                targets.append(target)
        return targets

    def test_every_page_under_docs_is_in_the_nav(self):
        targets = set(self._nav_targets())
        pages = {
            path.relative_to(ROOT / "docs").as_posix()
            for path in (ROOT / "docs").rglob("*.md")
        }
        self.assertEqual(
            sorted(pages - targets), [], "docs pages missing from mkdocs.yml nav"
        )

    def test_every_nav_target_exists_on_disk(self):
        missing = [
            target
            for target in self._nav_targets()
            if not (ROOT / "docs" / target).is_file()
        ]
        self.assertEqual(missing, [])


class TraceDropDocTests(unittest.TestCase):
    def test_both_drop_reason_lists_name_every_reason_the_code_emits(self):
        # #594: the two lists are what an operator greps, so a reason missing
        # from either one reads as "this cannot happen". The set comes from the
        # code (``_drop(...)`` in the tracing store, plus the two label sites
        # outside it) so a new reason cannot land with its lists untouched.
        pattern = re.compile(
            r'(?:_drop\(\s*"([a-z_]+)"'
            r'|"lares_trace_dropped_total"[\s\S]{0,200}?"reason":\s*"([a-z_]+)")'
        )
        source = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted((ROOT / "lares").glob("*.py"))
        )
        emitted = {
            left or right for left, right in pattern.findall(source)
        }
        self.assertIn("conversation_erased", emitted)
        self.assertIn("export_failed", emitted)

        text = (ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
        lists = [
            match.group(0)
            for match in re.finditer(
                r"`lares_trace_dropped_total`[^.]*\.", text, re.DOTALL
            )
        ]
        self.assertEqual(len(lists), 2, "both operator lists must be found")
        for index, block in enumerate(lists, start=1):
            for reason in sorted(emitted):
                self.assertIn(
                    "`{}`".format(reason),
                    block,
                    "drop-reason list {} misses {}".format(index, reason),
                )


class PackagingTests(unittest.TestCase):
    def test_no_runtime_dependency_was_added(self):
        # The docs toolchain must not leak into the shipped package.
        text = (ROOT / "pyproject.toml").read_text()
        project = text.split("[project]", 1)[1].split("[project.", 1)[0]
        self.assertIn("dependencies = []", project)


class EnvTemplateTests(unittest.TestCase):
    def test_every_operations_variable_is_in_the_env_template(self):
        # docs/OPERATIONS.md is the complete configuration table; .env.example
        # is the copy-paste template. A variable documented in one and absent
        # from the other is a reader finding two different products.
        operations = (ROOT / "docs" / "OPERATIONS.md").read_text()
        template = (ROOT / ".env.example").read_text()
        documented = set(
            re.findall(r"(?m)^\| `(LARES_[A-Z0-9_]+)` \|", operations)
        )
        templated = set(re.findall(r"LARES_[A-Z0-9_]+", template))
        self.assertTrue(documented, "the OPERATIONS table vanished")
        self.assertEqual(
            sorted(documented - templated),
            [],
            ".env.example is missing documented variables",
        )


if __name__ == "__main__":
    unittest.main()
