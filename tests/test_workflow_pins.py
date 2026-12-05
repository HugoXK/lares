"""Every third-party `uses:` in `.github/workflows` must pin a commit SHA.

`#314` pinned all of them by hand, and its acceptance was a `grep` a human
runs. A grep is not a gate: the next hand-written `uses: actions/checkout@v7`
walks straight back in. This file turns that command into a test, so the pin
regresses only if CI is red.

What is allowed, and why:

* `uses: owner/action@<40 hex>` with a trailing `# vX.Y.Z` comment. The SHA is
  the immutable thing; the comment is for the next human bump (and for
  `dependabot`, which rewrites both).
* `uses: ./.github/workflows/x.yml` - a local reusable workflow has no ref.
* `uses: docker://image:tag` - a container job; the digest pin is a separate
  policy and this repo uses none today.

Everything else is a violation: a tag, a branch, a short SHA, or a pin whose
version comment was stripped.
"""

import os
import re
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS = os.path.join(ROOT, ".github", "workflows")

USES = re.compile(
    r"(?m)^(?P<indent>\s*)(?:-\s+)?uses:\s*(?P<ref>[^#\s]+)(?P<tail>.*)$"
)
PINNED = re.compile(r"^[0-9a-f]{40}$")
VERSION_COMMENT = re.compile(r"#\s*v\d+\.\d+\.\d+")
LOCAL = "./"


def scan(directory):
    """Return `[(relative file, line number, ref, reason), ...]` for one directory.

    A pure function over text, so the tests can also point it at a fixture
    directory instead of the repository. Fails closed: a missing or empty
    directory is an error, never "zero violations".
    """
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"no workflow directory at {directory}")
    problems = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith((".yml", ".yaml")):
            continue
        path = os.path.join(directory, name)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        for number, line in enumerate(text.splitlines(), start=1):
            match = USES.match(line)
            if match is None:
                continue
            ref = match.group("ref")
            tail = match.group("tail")
            if ref.startswith(LOCAL) or ref.startswith("docker://"):
                continue
            if "@" not in ref:
                problems.append((name, number, ref, "no @ref at all"))
                continue
            _, _, pin = ref.rpartition("@")
            if not PINNED.match(pin):
                problems.append(
                    (name, number, ref, f"ref {pin!r} is not a 40-hex commit sha")
                )
                continue
            if not VERSION_COMMENT.search(tail):
                problems.append(
                    (name, number, ref, "no trailing '# vX.Y.Z' comment")
                )
    return problems


def report(directory):
    """Human-readable failure text naming `file:line` for every violation."""
    problems = scan(directory)
    if not problems:
        return ""
    lines = [
        "workflow `uses:` refs must be pinned to a commit sha (see #319):"
    ]
    for name, number, ref, reason in problems:
        lines.append(f"  .github/workflows/{name}:{number}: {ref} - {reason}")
    return "\n".join(lines)


def _fixture(directory, name, text):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


class WorkflowPinTests(unittest.TestCase):
    def test_every_third_party_uses_in_the_repo_is_pinned(self):
        problems = scan(WORKFLOWS)
        self.assertEqual(problems, [], report(WORKFLOWS))

    def test_the_repo_scan_actually_saw_the_workflows(self):
        """A guard that scans nothing must never look green.

        If `.github/workflows` is renamed, emptied, or this file is copied to
        a tree that lacks it, `scan` returning `[]` would be indistinguishable
        from "everything is pinned". Count what was seen, and require it.
        """
        self.assertTrue(os.path.isdir(WORKFLOWS), WORKFLOWS)
        names = [n for n in os.listdir(WORKFLOWS) if n.endswith((".yml", ".yaml"))]
        self.assertGreaterEqual(len(names), 3, names)
        uses = 0
        for name in names:
            with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as handle:
                uses += len(USES.findall(handle.read()))
        self.assertGreaterEqual(uses, 30, f"only {uses} `uses:` lines seen")

    def test_a_mutation_of_the_real_workflows_is_reported(self):
        """Revert one real pin to its tag in a copy; the guard must name it.

        This is the card's acceptance 2 done against the actual workflow text
        rather than a synthetic fixture: same bytes, one line put back to a
        movable tag.
        """
        source = os.path.join(WORKFLOWS, "release.yml")
        with open(source, encoding="utf-8") as handle:
            text = handle.read()
        # Derive the anchor instead of storing one literal: a grouped bump
        # rewrites sha and comment, and a hard-coded pair turns that bump into
        # a red matrix on this one assertion. Exactly one login-action pin must
        # exist in release.yml - zero means the guard lost its anchor, several
        # mean it does not know which line it mutated.
        matches = re.findall(
            r"docker/login-action@([0-9a-f]{40})\s+#\s*(v[0-9.]+)", text
        )
        self.assertEqual(len(matches), 1, matches)
        sha, version = matches[0]
        pinned = f"docker/login-action@{sha}  # {version}"
        with tempfile.TemporaryDirectory() as tmp:
            for name in os.listdir(WORKFLOWS):
                if not name.endswith((".yml", ".yaml")):
                    continue
                with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as handle:
                    body = handle.read()
                if name == "release.yml":
                    body = body.replace(pinned, "docker/login-action@v3", 1)
                _fixture(tmp, name, body)
            problems = scan(tmp)
            mutated = report(tmp)
        self.assertEqual(len(problems), 1, problems)
        name, number, ref, _ = problems[0]
        self.assertEqual((name, ref), ("release.yml", "docker/login-action@v3"))
        self.assertIn(f"release.yml:{number}: docker/login-action@v3", mutated)

    def test_a_missing_directory_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "nope")
            with self.assertRaises(NotADirectoryError):
                scan(missing)
            with self.assertRaises(NotADirectoryError):
                report(missing)

    def test_a_movable_tag_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "a.yml", "    steps:\n      - uses: actions/checkout@v7\n")
            problems = scan(tmp)
        self.assertEqual(len(problems), 1, problems)
        name, number, ref, reason = problems[0]
        self.assertEqual((name, number), ("a.yml", 2))
        self.assertEqual(ref, "actions/checkout@v7")
        self.assertIn("not a 40-hex commit sha", reason)

    def test_a_branch_ref_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(
                tmp,
                "a.yml",
                "  - uses: pypa/gh-action-pypi-publish@release/v1\n",
            )
            problems = scan(tmp)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("release/v1", problems[0][3])

    def test_a_short_sha_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "a.yml", "  - uses: actions/checkout@3d3c42e  # v7.0.1\n")
            problems = scan(tmp)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("not a 40-hex commit sha", problems[0][3])

    def test_a_pin_without_its_version_comment_is_rejected(self):
        sha = "3d3c42e5aac5ba805825da76410c181273ba90b1"
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "a.yml", f"  - uses: actions/checkout@{sha}\n")
            problems = scan(tmp)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no trailing", problems[0][3])

    def test_a_pinned_ref_with_its_comment_is_accepted(self):
        sha = "3d3c42e5aac5ba805825da76410c181273ba90b1"
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(
                tmp,
                "a.yml",
                f"  - uses: actions/checkout@{sha}  # v7.0.1\n",
            )
            self.assertEqual(scan(tmp), [])

    def test_a_local_reusable_workflow_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "a.yml", "    uses: ./.github/workflows/ci.yml\n")
            self.assertEqual(scan(tmp), [])

    def test_a_container_job_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "a.yml", "    uses: docker://alpine:3.20\n")
            self.assertEqual(scan(tmp), [])

    def test_a_ref_without_the_at_sign_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "a.yml", "  - uses: actions/checkout\n")
            problems = scan(tmp)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("no @ref", problems[0][3])

    def test_the_report_names_file_line_and_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "release.yml", "    steps:\n      - uses: docker/login-action@v3\n")
            text = report(tmp)
        self.assertIn(".github/workflows/release.yml:2:", text)
        self.assertIn("docker/login-action@v3", text)
        self.assertIn("not a 40-hex commit sha", text)

    def test_only_yaml_files_are_scanned(self):
        with tempfile.TemporaryDirectory() as tmp:
            _fixture(tmp, "notes.md", "  - uses: actions/checkout@v7\n")
            self.assertEqual(scan(tmp), [])


if __name__ == "__main__":
    unittest.main()
