"""``lares world show`` (#30 P27c): what a world says and who may know it.

The prompt guard (P27b) decides what a character is told; an operator had no
way to see the same decision from the outside. These tests pin the read side:
the facts in timeline order, the visibility, and -- for one character at one
moment -- the ``can_know`` verdict beside the knowledge edge that produced it.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.decision import (
    DECISION_EVENT_TYPE,
    DECISION_RECORD_FIELDS,
    DecisionRecord,
)
from lares.repository import SqliteRepository
from lares.service import App

TENANT = "t1"
CHARACTER = "chr_cli"


def _fact(repo, world_id, fact_id, text, visibility="public",
          valid_from=0.0, valid_to=None):
    return repo.save_world_fact(
        {"id": fact_id, "world_id": world_id, "fact": text,
         "visibility": visibility, "valid_from": valid_from, "valid_to": valid_to},
        tenant_id=TENANT,
    )


class WorldShowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repo = SqliteRepository(self.path)
        repo.save_character({
            "id": CHARACTER, "name": "Aurelia", "created_at": 1.0,
            "tenant_id": TENANT,
            "card": {"name": "Aurelia", "description": "dry",
                     "system_prompt": "You are Aurelia."},
        })
        self.world = repo.save_world({"id": "wld_cli", "tenant_id": TENANT,
                                      "name": "Ashfall"})
        _fact(repo, self.world["id"], "wfact_open", "The river is frozen.")
        _fact(repo, self.world["id"], "wfact_secret", "The duke is dead.",
              visibility="secret")
        _fact(repo, self.world["id"], "wfact_later", "The siege begins.",
              valid_from=2_000_000.0)
        repo.save_character_knowledge({
            "character_id": CHARACTER, "fact_id": "wfact_secret",
            "knows": True, "source": "turn:12",
        })
        repo.close()

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["world", *argv])
        return code, out.getvalue(), err.getvalue()

    def _reseed(self, **knowledge):
        repo = SqliteRepository(self.path)
        try:
            repo.save_character_knowledge({
                "character_id": CHARACTER, "fact_id": knowledge["fact_id"],
                "knows": knowledge["knows"], "source": knowledge["source"],
            })
        finally:
            repo.close()

    def test_the_text_form_prints_the_world_and_every_fact(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", TENANT)
        self.assertEqual(code, 0, err)
        self.assertIn("world wld_cli  tenant=t1  name=Ashfall", out)
        self.assertIn("facts: 3", out)
        self.assertIn("The river is frozen.", out)
        self.assertIn("The duke is dead.", out)
        # No character was named, so no knowledge verdict is invented.
        self.assertNotIn("may_know", out)

    def test_the_json_form_keeps_visibility_and_the_timeline(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", TENANT, "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["world"]["name"], "Ashfall")
        self.assertEqual(payload["tenant_id"], TENANT)
        self.assertEqual([fact["id"] for fact in payload["facts"]],
                         ["wfact_open", "wfact_secret", "wfact_later"])
        self.assertEqual(
            [fact["visibility"] for fact in payload["facts"]],
            ["public", "secret", "public"])
        self.assertIsNone(payload["character_id"])

    def test_a_character_sees_the_verdict_and_the_edge_behind_it(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", TENANT, "--character", CHARACTER,
                                      "--as-of", "1000000", "--json")
        self.assertEqual(code, 0, err)
        facts = {fact["id"]: fact for fact in json.loads(out)["facts"]}
        self.assertTrue(facts["wfact_open"]["may_know"])
        self.assertIsNone(facts["wfact_open"]["edge"])
        self.assertTrue(facts["wfact_secret"]["may_know"])
        self.assertEqual(facts["wfact_secret"]["edge"],
                         {"knows": True, "source": "turn:12"})
        # The timeline still wins: a fact that is not valid yet stays unknown.
        self.assertFalse(facts["wfact_later"]["may_know"])

    def test_a_later_moment_makes_the_future_fact_known(self):
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT, "--character", CHARACTER,
                                       "--as-of", "2100000", "--json")
        self.assertEqual(code, 0)
        facts = {fact["id"]: fact for fact in json.loads(out)["facts"]}
        self.assertTrue(facts["wfact_later"]["may_know"])

    def test_a_revoked_edge_is_reported_as_revoked(self):
        self._reseed(fact_id="wfact_secret", knows=False, source="turn:40")
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT, "--character", CHARACTER,
                                       "--as-of", "1000000", "--json")
        self.assertEqual(code, 0)
        facts = {fact["id"]: fact for fact in json.loads(out)["facts"]}
        self.assertFalse(facts["wfact_secret"]["may_know"])
        self.assertEqual(facts["wfact_secret"]["edge"],
                         {"knows": False, "source": "turn:40"})

    def test_another_tenants_world_is_not_found(self):
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", "other", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "world_not_found")
        code, out, err = self.run_cli("show", "--world", "wld_cli",
                                      "--tenant", "other")
        self.assertEqual(code, 2)
        self.assertIn("world not found", err)

    def test_an_unknown_character_is_refused_rather_than_read_as_unknowing(self):
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT,
                                       "--character", "chr_missing", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "character_not_found")

    def test_a_non_finite_moment_is_refused_rather_than_read_as_omniscient(self):
        code, out, _err = self.run_cli("show", "--world", "wld_cli",
                                       "--tenant", TENANT, "--character", CHARACTER,
                                       "--as-of", "nan", "--json")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "bad_as_of")

    def test_no_action_prints_the_group_help(self):
        code, out, _err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("show", out)


class WorldAuditCliTests(unittest.TestCase):
    """``lares audit world --id`` and the world id on world_knowledge (#881)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        self.clock = [1000.0]
        self.repo = SqliteRepository(self.path)
        self.addCleanup(self.repo.close)
        self.app = App(repository=self.repo, clock=lambda: self.clock[0])
        for world_id, fact_id in (("wld_one", "wf_one"), ("wld_two", "wf_two")):
            self.repo.save_world(
                {"id": world_id, "tenant_id": "default", "name": world_id})
            self.repo.save_world_fact(
                {"id": fact_id, "world_id": world_id, "fact": "Fact " + fact_id + ".",
                 "visibility": "secret", "valid_from": 0.0, "valid_to": None},
                tenant_id="default",
            )
        self.char1, self.conv1 = self._actor("wf_one")
        self.char2, self.conv2 = self._actor("wf_two")

    def _actor(self, fact_id):
        character = self.app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."})
        self.repo.save_character_knowledge(
            {"character_id": character["id"], "fact_id": fact_id,
             "knows": True, "source": "seed"})
        conversation = self.app.create_conversation(
            {"character_id": character["id"]})
        return character, conversation

    def _turn(self, conversation, at):
        self.clock[0] = at
        self.app.post_message(conversation["id"], {"text": "News?"})

    def _run(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["audit", "world", *argv])
        return code, out.getvalue(), err.getvalue()

    def _decisions(self):
        events = self.repo.list_events(event_type=DECISION_EVENT_TYPE, limit=500)
        return [event["payload"] for event in events
                if event["payload"].get("action") == "world_knowledge"]

    def _append(self, payload, created_at):
        self.repo.append_event({
            "type": DECISION_EVENT_TYPE, "payload": payload,
            "session_id": "conv_x", "created_at": created_at})

    def test_a_turn_records_the_world_id_and_keeps_existing_fields(self):
        self._turn(self.conv1, 1000.0)
        payload = self._decisions()[0]
        inputs = payload["inputs"]
        self.assertEqual(inputs["world_id"], "wld_one")
        self.assertEqual(
            {key: inputs[key] for key in (
                "script", "character_id", "conversation_id", "as_of", "token_budget")},
            {"script": "world_knowledge", "character_id": self.char1["id"],
             "conversation_id": self.conv1["id"], "as_of": 1000.0,
             "token_budget": self.app.world_fact_max_tokens},
        )
        self.assertEqual(len(inputs["candidates_hash"]), 64)
        self.assertEqual(set(payload), set(DECISION_RECORD_FIELDS) | {"inputs"})
        self.assertEqual(payload["scores"]["selected_count"], 1.0)
        code, out, err = self._run(
            "--id", "wld_one", "--tenant", "default", "--json")
        self.assertEqual(code, 0, err)
        rows = json.loads(out)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), {
            "created_at", "decision_id", "outcome", "character_id",
            "conversation_id", "candidate_count", "selected_count",
            "selected_tokens", "dropped_count", "rejected_count"})
        self.assertEqual(
            {key: rows[0][key] for key in (
                "created_at", "decision_id", "outcome", "character_id",
                "conversation_id", "candidate_count", "selected_count",
                "selected_tokens", "dropped_count", "rejected_count")},
            {"created_at": 1000.0, "decision_id": payload["decision_id"],
             "outcome": "attached", "character_id": self.char1["id"],
             "conversation_id": self.conv1["id"], "candidate_count": 1.0,
             "selected_count": 1.0,
             "selected_tokens": payload["scores"]["selected_tokens"],
             "dropped_count": 0.0, "rejected_count": 0.0},
        )
        code, out, err = self._run("--id", "wld_one", "--tenant", "default")
        self.assertEqual(code, 0, err)
        self.assertIn(payload["decision_id"], out)
        self.assertIn("candidate_count=1", out)
        self.assertIn(self.conv1["id"], out)

    def test_filter_excludes_other_worlds_orders_newest_and_honours_limit(self):
        self._turn(self.conv1, 1000.0)
        self._turn(self.conv2, 2000.0)
        self._turn(self.conv1, 3000.0)
        code, out, err = self._run(
            "--id", "wld_one", "--tenant", "default", "--json")
        self.assertEqual(code, 0, err)
        rows = json.loads(out)
        self.assertEqual([row["created_at"] for row in rows], [3000.0, 1000.0])
        self.assertEqual({row["character_id"] for row in rows}, {self.char1["id"]})
        code, out, err = self._run(
            "--id", "wld_one", "--tenant", "default", "--limit", "1", "--json")
        self.assertEqual(code, 0, err)
        rows = json.loads(out)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["created_at"], 3000.0)
        code, out, err = self._run(
            "--id", "wld_two", "--tenant", "default", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual([row["created_at"] for row in json.loads(out)], [2000.0])

    def test_multi_world_decision_is_listed_by_each_member_world(self):
        char3, conv3 = self._actor("wf_two")
        self.repo.save_character_knowledge(
            {"character_id": char3["id"], "fact_id": "wf_one",
             "knows": True, "source": "seed"})
        self._turn(conv3, 1500.0)
        payload = self._decisions()[0]
        self.assertEqual(payload["inputs"]["world_id"], "wld_one,wld_two")
        for world_id in ("wld_one", "wld_two"):
            code, out, err = self._run(
                "--id", world_id, "--tenant", "default", "--json")
            self.assertEqual(code, 0, err)
            self.assertEqual(
                [row["decision_id"] for row in json.loads(out)],
                [payload["decision_id"]])

    def test_tenant_scope_legacy_rows_and_empty_result(self):
        self._turn(self.conv1, 1000.0)
        real = self._decisions()[0]
        legacy = DecisionRecord.build(
            tenant_id="default", actor="system", action="world_knowledge",
            subject=CHARACTER, inputs={"script": "world_knowledge"},
            policy_version="4", model_version="reference",
            outcome="attached", trace_id="req_legacy", created_at=2000.0)
        self._append(legacy.to_document(), 2000.0)
        bare = legacy.to_document()
        bare["inputs"] = {"script": "world_knowledge"}
        self._append(bare, 2500.0)
        foreign = DecisionRecord.build(
            tenant_id="other", actor="system", action="world_knowledge",
            subject=CHARACTER,
            inputs={"script": "world_knowledge", "character_id": CHARACTER,
                    "conversation_id": "conv_foreign", "world_id": "wld_one"},
            policy_version="4", model_version="reference",
            scores={"candidate_count": 1.0, "selected_count": 1.0,
                    "selected_tokens": 10.0, "header_tokens": 0.0,
                    "token_budget": 512.0, "dropped_count": 0.0,
                    "rejected_count": 0.0},
            outcome="attached", trace_id="req_test", created_at=3500.0)
        foreign_payload = dict(foreign.to_document(), inputs={
            "script": "world_knowledge", "character_id": CHARACTER,
            "conversation_id": "conv_foreign", "world_id": "wld_one"})
        self._append(foreign_payload, 3500.0)
        code, out, err = self._run(
            "--id", "wld_one", "--tenant", "default", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual(
            [row["decision_id"] for row in json.loads(out)],
            [real["decision_id"]])
        code, out, err = self._run("--id", "wld_one", "--tenant", "other", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual(
            [row["decision_id"] for row in json.loads(out)],
            [foreign.decision_id])
        code, out, err = self._run("--id", "wld_one", "--tenant", "third", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out), [])
        code, out, err = self._run("--id", "wld_one", "--tenant", "third")
        self.assertEqual(code, 0, err)
        self.assertIn("world decisions: 0", out)
        self.assertIn("[]", out)
        self.assertNotIn(foreign.decision_id, out)


if __name__ == "__main__":
    unittest.main()
