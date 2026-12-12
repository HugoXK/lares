"""#56: ``lares audit replay`` coverage and redaction summary."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.replay_report import (
    EXIT_DRIFT,
    EXIT_UNUSABLE,
    build_replay_audit,
    render_replay_audit,
    replay_audit_exit,
)
from lares.repository import SqliteRepository
from lares.service import App
from tests.test_app import make_app


class ReplayAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = SqliteRepository(os.path.join(self.tmp.name, "lares.db"))
        self.addCleanup(self.repo.close)
        self.app, _character, self.conversation = make_app(repository=self.repo)
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.app.post_message(self.conversation["id"], {"text": "What do I drink?"})

    def test_summary_counts_integrity_redaction_and_models(self):
        report = build_replay_audit(self.repo)
        self.assertEqual(report["totals"]["records"], 2)
        self.assertEqual(report["totals"]["redacted"], 2)
        self.assertEqual(report["totals"]["integrity_ok"], 2)
        self.assertGreaterEqual(report["totals"]["messages"], 3)
        self.assertEqual(report["status"], "ok")
        self.assertIsNone(report["replay"])
        self.assertIn("redaction   redacted 2", render_replay_audit(report))

    def test_verify_reconstructs_every_prompt(self):
        report = build_replay_audit(self.repo, verify=True)
        self.assertEqual(report["replay"]["checked"], 2)
        self.assertEqual(report["replay"]["reproducible"], 2)
        self.assertEqual(report["replay"]["drifted"], 0)
        self.assertEqual(replay_audit_exit(report), 0)

    def test_a_rehashed_prompt_is_reported_as_drift(self):
        record = dict(self.repo.get_turn_record(self.conversation["id"], 1))
        record["prompt_text"] = '[{"role":"user","content":"edited"}]'
        self.repo.save_turn_record(record)
        report = build_replay_audit(self.repo, verify=True)
        self.assertEqual(report["replay"]["drifted"], 1)
        self.assertEqual(report["reasons"]["prompt_drift"], 1)
        self.assertEqual(report["status"], "drift")
        self.assertEqual(replay_audit_exit(report), EXIT_DRIFT)

    def test_a_tampered_hash_fails_the_audit(self):
        self.repo._execute(
            "UPDATE turn_records SET prompt_text = ? WHERE conversation_id = ?",
            ('[{"role":"user","content":"edited"}]', self.conversation["id"]),
        )
        report = build_replay_audit(self.repo)
        self.assertEqual(report["totals"]["integrity_failed"], 2)
        self.assertEqual(report["status"], "integrity_failed")
        self.assertEqual(replay_audit_exit(report), EXIT_UNUSABLE)

    def test_a_deleted_conversation_is_unavailable_not_reproducible(self):
        self.repo._execute(
            "DELETE FROM conversations WHERE id = ?", (self.conversation["id"],)
        )
        report = build_replay_audit(self.repo, verify=True)
        self.assertEqual(report["replay"]["unavailable"], 2)
        self.assertEqual(report["replay"]["reproducible"], 0)
        self.assertEqual(report["status"], "drift")


class ReplayAuditCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        repository = SqliteRepository(self.path)
        app = App(repository=repository)
        character = app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        self.conversation_id = app.create_conversation(
            {"character_id": character["id"]}
        )["id"]
        app.post_message(self.conversation_id, {"text": "I prefer tea."})
        repository.close()

    def _run(self, argv):
        buffer, errors = io.StringIO(), io.StringIO()
        env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(errors):
            code = cli.main(argv)
        self.errors = errors.getvalue()
        return code, buffer.getvalue()

    def test_audit_replay_reports_and_exits_clean(self):
        code, output = self._run(["audit", "replay", "--verify"])
        self.assertEqual(code, 0, self.errors)
        self.assertIn("integrity   ok 1  failed 0", output)
        self.assertIn("reproducible 1", output)

    def test_json_is_machine_readable(self):
        code, output = self._run(["audit", "replay", "--json"])
        self.assertEqual(code, 0, self.errors)
        self.assertEqual(json.loads(output)["status"], "ok")

    def test_a_tampered_row_exits_2(self):
        repository = SqliteRepository(self.path)
        try:
            repository._execute(
                "UPDATE turn_records SET prompt_text = ? WHERE conversation_id = ?",
                ('[{"role":"user","content":"edited"}]', self.conversation_id),
            )
        finally:
            repository.close()
        code, _output = self._run(["audit", "replay"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
