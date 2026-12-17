"""#56: ``lares audit replay`` coverage and redaction summary."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli, replay_report
from lares.llm import DeterministicGateway
from lares.replay_report import (
    EXIT_DRIFT,
    EXIT_PARTIAL,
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

    def test_a_capped_page_is_reported_as_partial(self):
        report = build_replay_audit(self.repo, limit=1)
        self.assertEqual(report["scope"]["records"], 1)
        self.assertTrue(report["scope"]["truncated"])
        self.assertEqual(report["status"], "partial")
        self.assertEqual(replay_audit_exit(report), EXIT_PARTIAL)
        rendered = render_replay_audit(report)
        self.assertIn("truncated at 1", rendered)
        self.assertIn("status      partial", rendered)

    def test_a_budgeted_turn_records_the_budget_it_used(self):
        app = App(repository=self.repo, gateway=DeterministicGateway(budget_tokens=200))
        character = app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        record = self.repo.get_turn_record(conversation["id"], 1)
        self.assertEqual(record["params"]["budget_tokens"], 200)

    def test_a_full_page_is_not_reported_as_partial(self):
        report = build_replay_audit(self.repo, limit=2)
        self.assertFalse(report["scope"]["truncated"])
        self.assertEqual(report["status"], "ok")
        self.assertEqual(replay_audit_exit(report), 0)

    def test_the_verifier_rebuilds_with_the_record_s_own_knobs(self):
        # #700 CR: the rebuild gets the numbers the record carries, not the ones
        # configured today. Re-saving a row recomputes its hashes, so the wiring
        # is what this pins: the values handed to ``reconstruct_turn``.
        record = dict(self.repo.get_turn_record(self.conversation["id"], 2))
        record["params"] = dict(
            record.get("params") or {}, budget_tokens=1, max_history_chars=77
        )
        self.repo.save_turn_record(record)
        seen = []
        real = replay_report.reconstruct_turn

        def spy(repository, row, **kwargs):
            seen.append(kwargs)
            return real(repository, row, **kwargs)

        with patch.object(replay_report, "reconstruct_turn", side_effect=spy):
            report = build_replay_audit(self.repo, verify=True)
        self.assertEqual(len(seen), 2)
        self.assertEqual(
            sorted(str(item["budget_tokens"]) for item in seen), ["1", "None"]
        )
        self.assertIn(77, [item["max_history_chars"] for item in seen])
        # The row asked for a budget its prompt was not assembled with, so it
        # drifts on that record's own terms; the environment decided nothing.
        self.assertEqual(report["replay"]["drifted"], 1)
        self.assertEqual(report["reasons"]["prompt_drift"], 1)

    def test_a_record_without_assembly_knobs_is_unavailable_not_drift(self):
        # #700 CR: an old record cannot be verified; guessing today's config
        # would mislabel it, so it is unavailable and says why.
        record = dict(self.repo.get_turn_record(self.conversation["id"], 1))
        record["params"] = {"model": "reference"}
        self.repo.save_turn_record(record)
        report = build_replay_audit(self.repo, verify=True)
        self.assertEqual(report["replay"]["unavailable"], 1)
        self.assertEqual(report["replay"]["drifted"], 0)
        self.assertEqual(report["reasons"]["assembly_not_recorded"], 1)

    def test_an_empty_store_renders_without_rows(self):
        empty = SqliteRepository(os.path.join(self.tmp.name, "empty.db"))
        self.addCleanup(empty.close)
        report = build_replay_audit(empty, verify=True)
        self.assertEqual(report["scope"]["records"], 0)
        self.assertFalse(report["scope"]["truncated"])
        self.assertEqual(report["span"], {"oldest": None, "newest": None})
        self.assertEqual(report["status"], "ok")
        self.assertEqual(replay_audit_exit(report), 0)
        rendered = render_replay_audit(report)
        self.assertIn("models      none", rendered)
        self.assertIn("relics      0", rendered)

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

    def _run(self, argv, env_extra=None):
        buffer, errors = io.StringIO(), io.StringIO()
        env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        env.update(env_extra or {})
        with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(errors):
            code = cli.main(argv)
        self.errors = errors.getvalue()
        return code, buffer.getvalue()

    def test_a_changed_budget_is_not_reported_as_drift(self):
        # #700 CR, as an operator sees it: the turn was recorded without a
        # budget and today's environment says one token. The record still wins.
        code, output = self._run(
            ["audit", "replay", "--verify"],
            {"LARES_CONTEXT_BUDGET_TOKENS": "1"},
        )
        self.assertEqual(code, 0, self.errors)
        self.assertIn("reproducible 1", output)
        self.assertIn("status      ok", output)

    def test_audit_replay_reports_and_exits_clean(self):
        code, output = self._run(["audit", "replay", "--verify"])
        self.assertEqual(code, 0, self.errors)
        self.assertIn("integrity   ok 1  failed 0", output)
        self.assertIn("reproducible 1", output)

    def test_json_is_machine_readable(self):
        code, output = self._run(["audit", "replay", "--json"])
        self.assertEqual(code, 0, self.errors)
        self.assertEqual(json.loads(output)["status"], "ok")

    def test_a_truncated_page_exits_3(self):
        app = App(repository=SqliteRepository(self.path))
        app.post_message(self.conversation_id, {"text": "What do I drink?"})
        code, output = self._run(["audit", "replay", "--limit", "1"])
        self.assertEqual(code, 3, self.errors)
        self.assertIn("truncated at 1", output)
        self.assertIn("status      partial", output)

    def test_a_limit_above_the_ceiling_is_refused(self):
        errors = io.StringIO()
        parser = cli.build_parser()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as caught:
            parser.parse_args(["audit", "replay", "--limit", "1000000"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("must be between 1 and 10000", errors.getvalue())

    def test_help_names_the_tenant_scope_and_the_limit_cost(self):
        parser = cli.build_parser()
        audit = parser._subparsers._group_actions[0].choices["audit"]
        replay = audit._subparsers._group_actions[0].choices["replay"]
        actions = {
            option: action
            for action in replay._actions
            for option in (action.option_strings or [])
        }
        self.assertIn("all tenants", actions["--tenant"].help)
        self.assertIn("max 10000", actions["--limit"].help)
        self.assertIn("reconstruction per row", actions["--limit"].help)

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
