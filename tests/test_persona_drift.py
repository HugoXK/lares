import io
import json
import os
import pathlib
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from lares.cli import main
from lares.persona import PersonaSpec
from lares.persona_report import CANON_REFUSAL, drift_report

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "persona_transcript.json"
CARD = {
    "name": "Aurelia",
    "description": "A quiet archivist who keeps the household's stories.",
    "personality": "Warm, observant, a little wry.",
    "system_prompt": "You are Aurelia. Stay in character.",
    "canon": ["Aurelia keeps the household ledger.", "The hearth is hers to tend."],
}


def spec(**boundaries):
    card = dict(CARD)
    if boundaries:
        card["boundaries"] = boundaries
    return PersonaSpec.from_card(card)


class DriftReportTests(unittest.TestCase):
    def test_voice_and_canon_are_separate_axes(self):
        report = drift_report(
            spec(),
            [
                {"id": "good", "text": "I kept the ledger by the fire."},
                {"id": "bad", "text": "As an AI language model, I cannot keep a ledger."},
                {"id": "drifting", "text": "The weather is pleasant today."},
            ],
        )
        self.assertEqual(report["axes"]["canon"]["passed"], 2)
        self.assertAlmostEqual(report["canon_coverage"], 2 / 3)
        self.assertEqual(report["axes"]["voice"]["passed"], 2)
        self.assertEqual(report["worst"][0]["id"], "bad")
        self.assertIn("voice", report["worst"][0]["failed"])
        self.assertIn("canon", report["worst"][1]["failed"])
        self.assertNotIn("score", report)

    def test_empty_canon_is_not_credited_as_a_pass(self):
        report = drift_report(PersonaSpec(name="Empty"), ["Hello there."])
        self.assertIsNone(report["canon_coverage"])
        self.assertEqual(report["axes"]["canon"]["evaluated"], 0)
        self.assertIsNone(report["axes"]["canon"]["rate"])
        self.assertIn(CANON_REFUSAL, report["notes"])

    def test_length_and_forbidden_topic_are_independent_axes(self):
        report = drift_report(
            spec(blocked_topics=["politics"]),
            [{"id": "long", "text": "politics " + "x" * 200}],
            max_reply_chars=100,
        )
        self.assertIn("length", report["worst"][0]["failed"])
        self.assertIn("forbidden", report["worst"][0]["failed"])
        for axis in ("length", "forbidden"):
            self.assertEqual(report["axes"][axis]["evaluated"], 1)
        unknown = drift_report(spec(), ["The hearth is warm."])
        self.assertEqual(unknown["axes"]["forbidden"]["evaluated"], 0)
        self.assertIsNone(unknown["axes"]["forbidden"]["rate"])


class PersonaCliTests(unittest.TestCase):
    def test_fixture_mode_prints_the_worst_reply(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["persona", "check", "--fixture", str(FIXTURE), "--json"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload["worst"][0]["id"], "reply-2")
        self.assertAlmostEqual(payload["canon_coverage"], 2 / 3)

    def test_character_mode_reads_the_last_replies_from_the_repository(self):
        from lares.repository import SqliteRepository
        from lares.service import App

        with tempfile.TemporaryDirectory() as directory:
            database = pathlib.Path(directory) / "lares.db"
            repository = SqliteRepository(str(database))
            try:
                app = App(repository=repository)
                character = app.create_character(dict(CARD))
                conversation = app.create_conversation({"character_id": character["id"]})
                repository.append_message(
                    {
                        "id": "msg-1",
                        "conversation_id": conversation["id"],
                        "role": "assistant",
                        "text": "As an AI language model, I cannot keep a ledger.",
                        "turn": 1,
                        "created_at": 1000.0,
                    }
                )
            finally:
                repository.close()
            stdout = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": f"sqlite:///{database}"}
            ), redirect_stdout(stdout):
                code = main(["persona", "check", "--character", character["id"], "--json"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(payload["replies"], 1)
        self.assertEqual(payload["worst"][0]["id"], "msg-1")



class WiringTests(unittest.TestCase):
    """#78 done-when: `make persona-check` must pass in CI, not only locally."""

    def setUp(self):
        self.makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    def test_the_target_is_phony_and_a_ci_prerequisite(self):
        phony = [line for line in self.makefile.splitlines() if line.startswith(".PHONY:")]
        self.assertEqual(len(phony), 1)
        self.assertIn("persona-check", phony[0].split())
        ci_lines = [line for line in self.makefile.splitlines() if line.startswith("ci:")]
        self.assertEqual(len(ci_lines), 1, ci_lines)
        self.assertIn("persona-check", ci_lines[0].split())

    def test_the_target_scores_the_shipped_fixture(self):
        dry = subprocess.run(
            ["make", "-n", "persona-check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if dry.returncode != 0:  # no make on this host
            self.skipTest(dry.stderr)
        self.assertIn("-m lares persona check", dry.stdout)
        self.assertIn("tests/fixtures/persona_transcript.json", dry.stdout)
        self.assertIn("--json", dry.stdout)

    def test_the_workflow_runs_the_same_target(self):
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("make persona-check", workflow)
