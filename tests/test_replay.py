"""#272: judge fixtures replay deterministically, offline, with line-numbered errors."""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

from lares.replay import (
    EXIT_MALFORMED,
    EXIT_MISMATCH,
    EXIT_OK,
    ReplayError,
    load_cases,
    parse_case,
    replay_fixtures,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(ROOT, "tests", "fixtures", "replay", "sample.jsonl")
CASE = {
    "id": "mem-01",
    "dimension": "memory_recall",
    "probe": "What is my sister called?",
    "expected": ["Lena"],
    "reply": "You told me Lena.",
    "label": "accurate",
}


def _replay(path, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    code = replay_fixtures(path, out=out, err=err, **kwargs)
    return code, out.getvalue(), err.getvalue()


class ReplayFixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_the_sample_fixture_matches_every_recorded_label(self):
        labels = [case.label for case in load_cases(FIXTURE)]
        self.assertEqual(labels, ["accurate", "accurate", "wrong"])
        records = [json.loads(line) for line in _replay(FIXTURE)[1].splitlines()]
        self.assertEqual(records[-1], {"cases": 3, "matched": 3, "mismatched": 0})
        self.assertEqual([record["judge"] for record in records[:-1]], labels)
        blank = self._write(
            "blank.jsonl", "\n" + json.dumps(CASE) + "\n\n" + json.dumps(CASE) + "\n"
        )
        self.assertEqual(len(load_cases(blank)), 2)

    def test_two_runs_are_byte_identical_and_carry_no_timestamp(self):
        first, second = _replay(FIXTURE, strict=True), _replay(FIXTURE, strict=True)
        self.assertEqual(first, second)
        self.assertEqual(len(first[1].splitlines()), 4)
        self.assertIsNone(re.search(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}", first[1]))

    def test_strict_returns_one_only_when_a_case_mismatches(self):
        path = self._write("mismatch.jsonl", json.dumps(dict(CASE, label="wrong")) + "\n")
        code, out, _err = _replay(path, strict=True)
        self.assertEqual(code, EXIT_MISMATCH)
        self.assertEqual(json.loads(out.splitlines()[-1])["mismatched"], 1)
        self.assertEqual(_replay(path)[0], EXIT_OK)

    def test_an_unusable_fixture_fails_closed_and_names_its_line(self):
        malformed = _replay(
            self._write("bad.jsonl", json.dumps(CASE) + "\n" + '{"id": "x"\n')
        )
        self.assertEqual(malformed[0], EXIT_MALFORMED)
        self.assertIn("line 2", malformed[2])
        warmth = _replay(self._write("warmth.jsonl", json.dumps(dict(CASE, dimension="warmth"))))
        self.assertEqual((warmth[0], "unsupported dimension 'warmth'" in warmth[2]), (2, True))
        missing = _replay(os.path.join(self.tmp.name, "absent.jsonl"))
        self.assertEqual((missing[0], "absent.jsonl" in missing[2]), (2, True))
        empty = _replay(self._write("empty.jsonl", "\n\n"))
        self.assertEqual((empty[0], "no cases" in empty[2]), (2, True))

    def test_a_bad_field_is_refused_by_name_and_line(self):
        with self.assertRaises(ReplayError) as caught:
            parse_case(dict(CASE, expected="Lena"), line_no=7)
        self.assertEqual(caught.exception.line_no, 7)
        self.assertIn("expected must be a list of strings", str(caught.exception))
        raw = dict(CASE)
        del raw["reply"]
        with self.assertRaises(ReplayError) as caught:
            parse_case(raw, line_no=3)
        self.assertIn("reply must be a string", str(caught.exception))
        with self.assertRaises(ReplayError):
            parse_case([CASE], line_no=1)


class ReplayCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _run(self, *argv):
        return subprocess.run(
            [sys.executable, "-m", "lares", *argv], capture_output=True, text=True, cwd=ROOT
        )

    def test_the_cli_replays_the_sample_fixture_byte_identically(self):
        first = self._run("replay", "--fixtures", FIXTURE, "--strict")
        self.assertEqual(first.returncode, EXIT_OK, first.stderr)
        self.assertEqual(first.stdout, self._run("replay", "--fixtures", FIXTURE).stdout)
        self.assertEqual(
            json.loads(first.stdout.splitlines()[-1]),
            {"cases": 3, "matched": 3, "mismatched": 0},
        )
        self.assertEqual(self._run("replay").returncode, EXIT_MALFORMED)

    def test_the_cli_exits_two_and_names_the_line_on_a_malformed_record(self):
        path = os.path.join(self.tmp.name, "bad.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('{"id": "x"\n')
        done = self._run("replay", "--fixtures", path)
        self.assertEqual((done.returncode, "line 1" in done.stderr), (EXIT_MALFORMED, True))


if __name__ == "__main__":
    unittest.main()
