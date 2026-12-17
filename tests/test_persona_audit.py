import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.auth import reset_principal, set_principal
from lares.errors import ApiError
from lares.persona_report import build_persona_report, render_persona_report
from lares.repository import SqliteRepository
from lares.service import App
from lares.tracing import turn_key


class Gateway:
    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)

    def reply(self, spec, memories, user_text, history=()):
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def make_app(*replies, canon=None, greeting=None, repository=None):
    app = App(gateway=Gateway(*replies), repository=repository)
    card = {"name": "Aurelia", "system_prompt": "You are Aurelia.",
            "canon": {"must_not_contain": ["AI"]} if canon is None else canon}
    if greeting is not None:
        card["greeting"] = greeting
    character = app.create_character({"card": card})
    return app, app.create_conversation({"character_id": character["id"]})


def report_for(app, conv):
    return build_persona_report(app.repo.get_turn_trace(turn_key(conv["id"], 1)))


class PersonaAuditTests(unittest.TestCase):
    def test_repaired_turn_lists_rules_violations_and_regenerations(self):
        app, conv = make_app("I am an AI.", "Aurelia keeps the ledger.", canon={
            "must_not_contain": ["AI"], "custom": [{"pattern": "dragon"}]})
        self.addCleanup(app.repo.close)
        app.post_message(conv["id"], {"text": "hi"})
        report = report_for(app, conv)
        self.assertEqual((report["outcome"], report["rules"], report["rules_count"]),
                         ("repaired", ["must_not_contain:AI", "custom:dragon"], 2))
        self.assertTrue(report["rules_complete"])
        self.assertEqual([r["outcome"] for r in report["evaluations"]],
                         ["violation", "clean"])
        self.assertEqual(report["evaluations"][0]["violations"],
                         [{"rule_id": "must_not_contain:AI", "severity": "hard"}])
        self.assertEqual((report["regeneration_count"],
                          report["regenerations"][0]["rules"]),
                         (1, ["must_not_contain:AI"]))
        self.assertEqual((len(report["rules_hash"]),
                          len(report["regenerations"][0]["reply_hash"])), (16, 16))
        text = render_persona_report(report)
        self.assertIn("outcome      repaired", text)
        self.assertIn("attempt 1  violation  hard=1 soft=0  "
                      "violations=must_not_contain:AI", text)

    def test_clean_blocked_and_fallback_outcomes(self):
        app, conv = make_app("Hello there.", canon={
            "must_mention": [{"term": "Aurelia", "severity": "soft"}]})
        self.addCleanup(app.repo.close)
        app.post_message(conv["id"], {"text": "hi"})
        clean = report_for(app, conv)
        self.assertEqual((clean["outcome"], clean["violations"][0]["severity"],
                          clean["evaluations"][0]["soft"]), ("clean", "soft", 1))
        app, conv = make_app("I am an AI.")
        self.addCleanup(app.repo.close)
        with self.assertRaises(ApiError):
            app.post_message(conv["id"], {"text": "hi"})
        blocked = report_for(app, conv)
        self.assertEqual((blocked["outcome"], blocked["status"]), ("blocked", "error"))
        self.assertEqual((len(blocked["evaluations"]),
                          blocked["regeneration_count"]), (3, 2))
        self.assertIsNone(blocked["fallback"])
        app, conv = make_app("I am an AI.", greeting="You're back.")
        self.addCleanup(app.repo.close)
        app.post_message(conv["id"], {"text": "hi"})
        fallback = report_for(app, conv)
        self.assertEqual((fallback["outcome"], fallback["fallback"]["rules"]),
                         ("fallback", ["must_not_contain:AI"]))

    def test_legacy_and_malformed_traces_are_read_safely(self):
        report = build_persona_report({"turn_id": "c:1", "trace_id": "a" * 32,
            "status": "ok", "created_at": 1.0, "spans": [{"name": "canon.repair",
            "attributes": {"attempt": 1, "rules": ["must_not_contain:AI"],
                           "rules_hash": "b" * 16, "reply_hash": "c" * 16}}]})
        self.assertEqual((report["rules_source"], report["outcome"], report["rules_complete"]),
                         ("legacy", "repaired", False))
        self.assertIn("legacy trace", render_persona_report(report))
        report = build_persona_report({"turn_id": "c:2", "trace_id": "a" * 32,
            "spans": [{"name": "canon.evaluate", "attributes": {
                "attempt": "bad", "rules": "oops", "violations": None,
                "hard": True, "rules_hash": 5}}]})
        self.assertEqual((report["rules"], report["evaluations"][0]["attempt"],
                          report["evaluations"][0]["hard"]), ([], 1, 0))

    def test_cli_reads_trace_and_enforces_tenant_scope(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "lares.db")
        env = {"LARES_DATABASE_URL": "sqlite:///" + path}
        app, conv = make_app("I am an AI.", "Aurelia keeps the ledger.",
                             repository=SqliteRepository(path))
        app.post_message(conv["id"], {"text": "hi"})
        turn = turn_key(conv["id"], 1)
        app.repo.close()
        token = set_principal({"tenant_id": "other", "user_id": "keeper"})
        try:
            app, other = make_app("I am an AI.", "Aurelia is here.",
                                  repository=SqliteRepository(path))
            app.post_message(other["id"], {"text": "hi"})
            other_turn = turn_key(other["id"], 1)
            app.repo.close()
        finally:
            reset_principal(token)

        def run(argv, extra=None):
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, {**env, **(extra or {})}, clear=False), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(argv)
            return code, out.getvalue(), err.getvalue()

        code, output, _ = run(["audit", "persona", "--turn", turn, "--json"])
        payload = json.loads(output)
        self.assertEqual((code, payload["outcome"],
                          payload["regenerations"][0]["attempt"]), (0, "repaired", 1))
        code, output, _ = run(["audit", "persona", "--turn", turn])
        self.assertEqual((code, "evaluations  2" in output), (0, True))
        code, _, err = run(["audit", "persona", "--turn", other_turn])
        self.assertEqual((code, "turn not found" in err, "Aurelia" in err), (2, True, False))
        for argv, extra in (
            (["audit", "persona", "--turn", other_turn, "--tenant", "other"], None),
            (["audit", "persona", "--turn", other_turn], {"LARES_TENANT_ID": "other"}),
        ):
            code, output, _ = run(argv, extra)
            self.assertEqual((code, "tenant       other" in output), (0, True))


if __name__ == "__main__":
    unittest.main()
