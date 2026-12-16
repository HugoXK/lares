"""#29 follow-up: ``lares audit relationship`` event log and state curve."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.relationship_report import (
    MAX_AUDIT_LIMIT,
    RelationshipAuditError,
    build_relationship_audit,
)
from lares.repository import InMemoryRepository, SqliteRepository

HALF_LIFE = 604800.0

class RelationshipAuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        self.repo = SqliteRepository(self.path)
        self.addCleanup(self.repo.close)
        for character_id in ("chr_cli", "chr_empty"):
            self.repo.save_character({
                "id": character_id, "name": "Aurelia", "created_at": 1.0,
                "tenant_id": "t1",
                "card": {"name": "Aurelia", "system_prompt": "You are Aurelia."},
            })
        self.repo.save_relationship({
            "character_id": "chr_cli", "user_id": "keeper",
            "trust": 0.0, "intimacy": 0.0, "tension": 0.0, "updated_at": 1000.0,
        })
        for turn, event_type, delta, conversation in (
            (1, "conflict", {"trust": -0.2, "tension": 0.4}, "conv_a"),
            (2, "repair", {"trust": 0.6, "tension": -0.2}, "conv_b"),
            (3, "milestone", {"trust": 5.0}, "conv_b"),
        ):
            state = self.repo.apply_event(
                "chr_cli", "keeper", event_type, delta,
                source_turn=turn, conversation_id=conversation)
        self.repo.save_relationship({**state, "updated_at": 1000.0})

    def run_cli(self, *argv, env=None):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env or self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["audit", "relationship", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_json_replays_clamped_curve_and_reports_decay(self):
        code, out, err = self.run_cli(
            "--character", "chr_cli", "--user", "keeper", "--tenant", "t1",
            "--now", str(1000.0 + HALF_LIFE), "--json")
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report["tenant_id"], "t1")
        self.assertTrue(report["relationship_exists"])
        self.assertAlmostEqual(report["state"]["trust"], 1.0)
        self.assertAlmostEqual(report["decayed"]["trust"], 0.5)
        self.assertAlmostEqual(report["decayed"]["tension"], 0.1)
        self.assertEqual(report["events_total"], 3)
        self.assertIs(report["truncated"], False)
        self.assertEqual([e["type"] for e in report["events"]],
                         ["conflict", "repair", "milestone"])
        after = [e["state_after"] for e in report["events"]]
        self.assertAlmostEqual(after[0]["tension"], 0.4)
        self.assertAlmostEqual(after[1]["trust"], 0.6)
        self.assertEqual(after[2]["trust"], 1.0)
        self.assertEqual(report["events"][1]["delta"],
                         {"trust": 0.6, "tension": -0.2})
        self.assertNotIn("delta_json", out)
        code, out, err = self.run_cli(
            "--character", "chr_cli", "--limit", "0", "--json")
        self.assertEqual(code, 0, err)
        empty = json.loads(out)
        self.assertEqual(empty["events"], [])
        self.assertEqual(empty["events_total"], 3)
        self.assertIs(empty["truncated"], True)

    def test_text_shows_event_log_curve_and_truncation(self):
        code, out, err = self.run_cli(
            "--character", "chr_cli", "--now", str(1000.0 + HALF_LIFE),
            "--limit", "2")
        self.assertEqual(code, 0, err)
        for expected in (
            "tenant: t1", "state: trust=1.000 intimacy=0.000 tension=0.200",
            "decayed: trust=0.500 intimacy=0.000 tension=0.100",
            "events: 2 shown of 3 (limit 2)", "truncated: yes",
            "repair", "milestone",
            "delta=tension=-0.200 trust=+0.600",
            "state=trust=1.000,intimacy=0.000,tension=0.200",
        ):
            self.assertIn(expected, out)
        self.assertNotIn("conflict", out)

    def test_tenant_is_enforced_and_character_tenant_recorded(self):
        other_env = {"LARES_DATABASE_URL": self.env["LARES_DATABASE_URL"],
                     "LARES_TENANT_ID": "other"}
        for argv, env in (
            (("--character", "chr_missing", "--json"), {}),
            (("--character", "chr_cli", "--tenant", "other", "--json"), None),
            (("--character", "chr_cli", "--json"), other_env),
        ):
            code, out, _err = self.run_cli(*argv, env=env)
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(out)["error"]["code"],
                             "character_not_found")
        code, out, err = self.run_cli("--character", "chr_cli", "--json", env={})
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["tenant_id"], "t1")

    def test_bad_parameters_return_typed_error(self):
        for flag, value in (
            ("--limit", "-1"), ("--limit", str(MAX_AUDIT_LIMIT + 1)),
            ("--half-life", "0"), ("--now", "nan"),
        ):
            with self.subTest(flag=flag, value=value):
                code, out, _err = self.run_cli(
                    "--character", "chr_cli", flag, value, "--json")
                self.assertEqual(code, 2)
                error = json.loads(out)["error"]
                self.assertEqual(error["code"], "bad_request")
                self.assertTrue(error["message"])

    def test_missing_relationship_is_neutral_and_malformed_delta_tolerated(self):
        code, out, err = self.run_cli(
            "--character", "chr_empty", "--json", "--now", "1000")
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertFalse(report["relationship_exists"])
        self.assertEqual(report["events"], [])
        self.assertEqual(report["state"]["trust"], 0.0)
        repo = InMemoryRepository()
        repo.save_relationship({"character_id": "c1", "user_id": "u1",
                                "trust": 0.2, "tension": 0.0, "updated_at": 5.0})
        repo.relationship_events["ev_bad"] = {
            "id": "ev_bad", "character_id": "c1", "user_id": "u1",
            "type": "conflict", "delta_json": "[1, 2]", "source_turn": 1,
            "conversation_id": "conv\nforged", "created_at": 5.0}
        report = build_relationship_audit(
            repo, "c1", "u1", tenant_id="t1", now=5.0)
        self.assertEqual(report["events"][0]["delta"], {})
        self.assertEqual(report["events"][0]["state_after"]["trust"], 0.0)
        with self.assertRaises(RelationshipAuditError):
            build_relationship_audit(
                repo, "c1", "u1", tenant_id="t1", now=5.0, limit=True)

if __name__ == "__main__":
    unittest.main()
