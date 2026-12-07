import fnmatch
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCKERIGNORE = ROOT / ".dockerignore"
DOCKERFILE = ROOT / "examples" / "cli_companion" / "Dockerfile"
README = ROOT / "examples" / "cli_companion" / "README.md"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

BUILD_COMMAND = "docker build -f examples/cli_companion/Dockerfile"


def ignore_rules():
    """The ``.dockerignore`` patterns as ``(pattern, negated)`` pairs."""
    rules = []
    for raw in DOCKERIGNORE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line[1:].strip() if negated else line
        if pattern:
            rules.append((pattern.lstrip("/"), negated))
    return rules


def copy_sources(dockerfile):
    """Every source path named by a COPY/ADD instruction."""
    sources = []
    for raw in dockerfile.read_text(encoding="utf-8").splitlines():
        fields = raw.split()
        if not fields or fields[0].upper() not in ("ADD", "COPY"):
            continue
        args = [field for field in fields[1:] if not field.startswith("--")]
        sources.extend(args[:-1])
    return sources


def is_ignored(path, rules):
    """Docker's last-match-wins rule, including matches on a parent directory."""
    path = pathlib.PurePosixPath(path)
    candidates = [path]
    candidates.extend(parent for parent in path.parents if str(parent) != ".")
    ignored = False
    for pattern, negated in rules:
        if any(fnmatch.fnmatchcase(str(candidate), pattern) for candidate in candidates):
            ignored = not negated
    return ignored


class ExampleDockerfileTests(unittest.TestCase):
    """The documented companion build must see every path its Dockerfile copies."""

    def test_copy_sources_are_not_dockerignored(self):
        rules = ignore_rules()
        sources = copy_sources(DOCKERFILE)
        self.assertTrue(sources, "the companion Dockerfile names no COPY source")
        for source in sources:
            with self.subTest(source=source):
                self.assertFalse(
                    is_ignored(source, rules),
                    "{} is excluded by .dockerignore".format(source),
                )

    def test_documented_build_uses_the_repo_root_and_ci_builds_it(self):
        self.assertIn(BUILD_COMMAND, README.read_text(encoding="utf-8"))
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn(BUILD_COMMAND, workflow)
        self.assertRegex(
            workflow,
            re.escape(BUILD_COMMAND) + r"[^\n]* \.",
            "CI must build the companion from the repository root",
        )
