"""P52 (#55): the agent search tool is the chat read, audited by hash.

The card's diff test is the point of this file: the tool must return the same
memory ids as ``App.retrieve`` for the same query, or the two ranking paths
have already drifted. The audit event is asserted to carry a hash and ids, and
never the query or the memory text.
"""

import json
import unittest

from lares import tools
from lares.auth import reset_principal, set_principal
from lares.errors import ApiError, Forbidden
from lares.memory import Memory
from lares.service import App, api_key_route_scope


def make_app():
    app = App()
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the ledger."],
        }
    )
    meta = {"character_id": character["id"], "user_id": "u1"}
    for index, text in enumerate(
        (
            "I prefer tea over coffee.",
            "I adopted a cat named Miso.",
            "My birthday is in April.",
        )
    ):
        app.repo.save_memory(
            Memory(
                id="mem_%d" % index,
                kind="fact",
                text=text,
                importance=0.8,
                created_at=100.0 + index,
                meta=dict(meta),
            )
        )
    return app, character


class ToolSearchTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character = make_app()
        self.addCleanup(self.app.repo.close)
        self.body = {"character_id": self.character["id"], "query": "tea"}

    def test_search_matches_the_chat_retrieval_ids(self):
        chat = self.app.retrieve(dict(self.body))
        tool = self.app.memory_tool_search(dict(self.body))
        self.assertEqual(
            [item["id"] for item in tool["memories"]],
            [item["id"] for item in chat["items"]],
        )
        self.assertEqual(
            [citation["memory_id"] for citation in tool["citations"]],
            [citation["memory_id"] for citation in chat["citations"]],
        )

    def test_the_envelope_is_stable(self):
        result = self.app.memory_tool_search(dict(self.body))
        for key in ("tool", "call_id", "decision", "memory_id", "provenance", "reason"):
            self.assertIn(key, result)
        self.assertEqual(result["tool"], "search")
        self.assertEqual(result["decision"], "not_written")
        self.assertIsNone(result["memory_id"])
        self.assertIsNone(result["provenance"])
        self.assertTrue(result["call_id"].startswith(tools.CALL_ID_PREFIX))
        self.assertIn("relics", result["reason"])

    def test_a_caller_supplied_call_id_is_echoed(self):
        result = self.app.memory_tool_search(dict(self.body, call_id="call_fixed"))
        self.assertEqual(result["call_id"], "call_fixed")

    def test_the_event_has_an_argument_hash_and_no_argument_text(self):
        self.app.memory_tool_search(dict(self.body, call_id="call_audit"))
        events = [
            event
            for event in self.app.repo.list_events(limit=100)
            if event["type"] == tools.TOOL_EVENT_TYPE
        ]
        self.assertEqual(len(events), 1)
        payload = events[0]["payload"]
        self.assertEqual(payload["call_id"], "call_audit")
        self.assertEqual(payload["decision"], "not_written")
        self.assertEqual(
            payload["argument_hash"],
            tools.argument_hash(
                {"character_id": self.character["id"], "query": "tea"}
            ),
        )
        segment = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("tea", segment)
        self.assertNotIn("Miso", segment)

    def test_a_rejected_call_is_audited_before_it_raises(self):
        with self.assertRaises(ApiError):
            self.app.memory_tool_search(
                {"character_id": "lar_missing", "query": "tea"}
            )
        events = [
            event
            for event in self.app.repo.list_events(limit=100)
            if event["type"] == tools.TOOL_EVENT_TYPE
        ]
        self.assertEqual(events[0]["payload"]["decision"], "rejected")

    def test_the_route_dispatches_and_is_scoped_for_api_keys(self):
        status, result = self.app.dispatch(
            "POST", "/v1/tools/memory/search", dict(self.body)
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["tool"], "search")
        self.assertEqual(
            api_key_route_scope("POST", ["v1", "tools", "memory", "search"]),
            (True, "memory:read"),
        )
        self.assertEqual(
            api_key_route_scope("GET", ["v1", "tools", "memory", "search"]),
            (False, None),
        )

    def test_unknown_tools_and_decisions_are_refused(self):
        with self.assertRaises(ValueError):
            tools.envelope(tool="delete", decision="not_written", call_id="c", reason="")
        with self.assertRaises(ValueError):
            tools.envelope(tool="search", decision="ok", call_id="c", reason="")


def add_turn(app, character, turn=1, text="I like tea."):
    """A stored user turn the write tool can cite as provenance."""

    conversation_id = "conv_tools_%d" % turn
    app.repo.save_conversation(
        {
            "id": conversation_id,
            "character_id": character["id"],
            "user_id": "u1",
            "branch_id": "main",
            "parent_id": None,
            "turn": turn,
            "created_at": 1.0,
            "tenant_id": "default",
        }
    )
    app.repo.append_message(
        {
            "id": "msg_tools_%d" % turn,
            "conversation_id": conversation_id,
            "role": "user",
            "text": text,
            "turn": turn,
            "sequence": 2,
            "engine": None,
            "created_at": 1.0,
            "meta": {},
        }
    )
    return conversation_id


class ToolWriteTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character = make_app()
        self.addCleanup(self.app.repo.close)
        self.conversation_id = add_turn(self.app, self.character)

    def _body(self, **overrides):
        text = overrides.pop("text", "I like jasmine tea")
        body = {
            "character_id": self.character["id"],
            "kind": "preference",
            "text": text,
            "source_turn": 1,
            "evidence": {"turn": 1, "start": 0, "end": len(text), "text": text},
        }
        body.update(overrides)
        return body

    def _tool_memories(self):
        return [
            memory
            for memory in self.app.repo.list_memories(self.character["id"])
            if (memory.meta or {}).get("source") == "tool"
        ]

    def test_a_write_needs_a_source_turn_and_evidence(self):
        for body in (
            {key: value for key, value in self._body().items() if key != "evidence"},
            {key: value for key, value in self._body().items() if key != "source_turn"},
            self._body(evidence={"turn": 1, "start": 0, "end": 3, "text": "nope"}),
        ):
            result = self.app.memory_tool_write(body)
            self.assertEqual(result["decision"], "rejected")
        self.assertEqual(self._tool_memories(), [])

    def test_an_unknown_turn_is_rejected_and_writes_nothing(self):
        result = self.app.memory_tool_write(self._body(source_turn=9))
        self.assertEqual((result["decision"], result["reason"]), ("rejected", "bad_request"))
        result = self.app.memory_tool_write(
            self._body(evidence={"turn": 2, "start": 0, "end": 1, "text": "I"})
        )
        self.assertEqual(result["reason"], "evidence_turn_mismatch")
        self.assertEqual(self._tool_memories(), [])

    def test_a_write_goes_through_the_pipeline_and_ignores_agent_fields(self):
        result = self.app.memory_tool_write(
            self._body(status="active", importance=1.0, branch_id="evil")
        )
        self.assertEqual(result["decision"], "written")
        self.assertEqual(result["provenance"]["source_turn"], 1)
        self.assertEqual(result["memory"]["branch_id"], "main")
        self.assertEqual(result["memory"]["importance"], 0.5)
        self.assertEqual(result["memory"]["meta"]["source"], "tool")

    def test_a_pii_write_waits_for_approval_and_stores_nothing(self):
        text = "My card is 4111 1111 1111 1111."
        result = self.app.memory_tool_write(self._body(text=text))
        self.assertEqual(result["decision"], "pending_approval")
        self.assertIn("pii:card", result["reason"])
        approval = self.app.repo.get_memory_approval(result["approval_id"])
        self.assertEqual((approval["tool"], approval["status"]), ("write", "pending"))
        self.assertEqual(approval["payload"]["text"], text)
        self.assertEqual(self._tool_memories(), [])

    def test_a_superseding_write_waits_for_approval(self):
        first = self.app.memory_tool_write(self._body(text="I like jasmine tea"))
        self.assertEqual(first["decision"], "written")
        add_turn(self.app, self.character, turn=2, text="I dislike jasmine tea")
        text = "I dislike jasmine tea"
        result = self.app.memory_tool_write(
            {
                "character_id": self.character["id"],
                "kind": "preference",
                "text": text,
                "source_turn": 2,
                "evidence": {"turn": 2, "start": 0, "end": len(text), "text": text},
            }
        )
        self.assertEqual(result["decision"], "pending_approval")
        self.assertIn("supersedes:1", result["reason"])
        old = self.app.repo.get_memory(first["memory_id"], tenant_id="default")
        self.assertEqual(old.status, "active")

    def test_the_per_turn_cap_returns_capped(self):
        for text in ("Miso is a cat", "Ada is my sister", "April is my birthday"):
            self.assertEqual(
                self.app.memory_tool_write(self._body(text=text))["decision"],
                "written",
            )
        result = self.app.memory_tool_write(self._body(text="The sky is blue"))
        self.assertEqual(result["decision"], "capped")
        self.assertEqual(len(self._tool_memories()), 3)

    def test_the_event_has_the_turn_and_hash_but_no_argument_text(self):
        self.app.memory_tool_write(self._body(call_id="call_write"))
        events = [
            event
            for event in self.app.repo.list_events(limit=100)
            if event["type"] == tools.TOOL_EVENT_TYPE
        ]
        payload = events[0]["payload"]
        self.assertEqual((payload["tool"], payload["turn"]), ("write", 1))
        self.assertEqual(payload["decision"], "written")
        self.assertNotIn("jasmine", json.dumps(payload))

    def test_the_route_dispatches_and_is_scoped_for_api_keys(self):
        status, result = self.app.dispatch("POST", "/v1/tools/memory/write", self._body())
        self.assertEqual((status, result["decision"]), (200, "written"))
        self.assertEqual(
            api_key_route_scope("POST", ["v1", "tools", "memory", "write"]),
            (True, "memory:write"),
        )


class ToolCorrectTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character = make_app()
        self.addCleanup(self.app.repo.close)
        add_turn(self.app, self.character)

    def test_correct_supersedes_and_keeps_provenance(self):
        written = self.app.memory_tool_write(
            {
                "character_id": self.character["id"],
                "kind": "preference",
                "text": "I like jasmine tea",
                "source_turn": 1,
                "evidence": {
                    "turn": 1, "start": 0, "end": 18, "text": "I like jasmine tea",
                },
            }
        )
        result = self.app.memory_tool_correct(
            {"memory_id": written["memory_id"], "text": "I prefer oolong tea"}
        )
        self.assertEqual(result["decision"], "written")
        self.assertNotEqual(result["memory_id"], written["memory_id"])
        self.assertEqual(result["provenance"]["corrected_from"], written["memory_id"])
        self.assertEqual(result["provenance"]["source_turn"], 1)
        old = self.app.repo.get_memory(written["memory_id"], tenant_id="default")
        self.assertEqual(old.status, "superseded")
        new = self.app.repo.get_memory(result["memory_id"], tenant_id="default")
        self.assertEqual(new.meta["corrected_from"], written["memory_id"])

    def test_an_unknown_relic_is_rejected(self):
        result = self.app.memory_tool_correct(
            {"memory_id": "mem_missing", "text": "I prefer oolong tea"}
        )
        self.assertEqual(result["decision"], "rejected")
        self.assertEqual(result["reason"], "not_found")


class ToolForgetTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character = make_app()
        self.addCleanup(self.app.repo.close)
        add_turn(self.app, self.character)
        text = "I like jasmine tea"
        self.memory_id = self.app.memory_tool_write(
            {
                "character_id": self.character["id"],
                "kind": "preference",
                "text": text,
                "source_turn": 1,
                "evidence": {"turn": 1, "start": 0, "end": len(text), "text": text},
            }
        )["memory_id"]

    def _status(self):
        return self.app.repo.get_memory(self.memory_id, tenant_id="default").status

    def test_forget_without_confirmation_waits_for_approval(self):
        result = self.app.memory_tool_forget({"memory_id": self.memory_id})
        self.assertEqual(result["decision"], "pending_approval")
        self.assertEqual(result["reason"], "confirm_required;admin_required")
        self.assertEqual(self._status(), "active")
        approval = self.app.repo.get_memory_approval(result["approval_id"])
        self.assertEqual((approval["tool"], approval["status"]), ("forget", "pending"))

    def test_a_member_that_confirms_is_forbidden(self):
        with self.assertRaises(Forbidden):
            self.app.memory_tool_forget(
                {"memory_id": self.memory_id, "confirm": True}
            )
        self.assertEqual(self._status(), "active")

    def test_an_admin_with_confirmation_tombstones(self):
        token = set_principal({"tenant_id": "default", "roles": ["admin"]})
        try:
            result = self.app.memory_tool_forget(
                {"memory_id": self.memory_id, "confirm": True}
            )
        finally:
            reset_principal(token)
        self.assertEqual(result["decision"], "written")
        self.assertEqual(self._status(), "tombstoned")

    def test_an_approved_forget_runs_once(self):
        pending = self.app.memory_tool_forget({"memory_id": self.memory_id})
        token = set_principal({"tenant_id": "default", "roles": ["admin"]})
        try:
            first = self.app.resolve_tool_approval(
                pending["approval_id"], {"status": "approved"}
            )
            second = self.app.resolve_tool_approval(
                pending["approval_id"], {"status": "approved"}
            )
        finally:
            reset_principal(token)
        self.assertEqual((first["decision"], second["decision"]), ("written", "not_written"))
        self.assertEqual(second["reason"], "already_resolved")
        self.assertEqual(self._status(), "tombstoned")

    def test_an_unknown_relic_is_rejected(self):
        result = self.app.memory_tool_forget({"memory_id": "mem_missing"})
        self.assertEqual(result["decision"], "rejected")
        self.assertEqual(result["reason"], "not_found")


class ToolApprovalTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character = make_app()
        self.addCleanup(self.app.repo.close)
        add_turn(self.app, self.character)
        self._principal = set_principal({"tenant_id": "default", "roles": ["admin"]})
        self.addCleanup(reset_principal, self._principal)
        text = "My card is 4111 1111 1111 1111."
        self.pending = self.app.memory_tool_write(
            {
                "character_id": self.character["id"],
                "kind": "fact",
                "text": text,
                "source_turn": 1,
                "evidence": {"turn": 1, "start": 0, "end": len(text), "text": text},
            }
        )
        self.assertEqual(self.pending["decision"], "pending_approval")

    def _resolve(self, status="approved"):
        return self.app.dispatch(
            "POST", "/v1/tools/approvals/" + self.pending["approval_id"],
            {"status": status},
        )

    def _tool_relics(self):
        return [
            memory
            for memory in self.app.repo.list_memories(self.character["id"])
            if (memory.meta or {}).get("source") == "tool"
        ]

    def test_approve_writes_exactly_once_and_a_replay_writes_nothing(self):
        status, first = self._resolve()
        self.assertEqual((status, first["decision"]), (200, "written"))
        self.assertIsNotNone(first["memory_id"])
        self.assertEqual(len(self._tool_relics()), 1)
        status, second = self._resolve()
        self.assertEqual(second["decision"], "not_written")
        self.assertEqual(second["reason"], "already_resolved")
        self.assertEqual(len(self._tool_relics()), 1)

    def test_denied_writes_nothing(self):
        status, result = self._resolve("denied")
        self.assertEqual((status, result["decision"]), (200, "not_written"))
        self.assertEqual(result["approval_status"], "denied")
        self.assertEqual(self._tool_relics(), [])

    def test_an_expired_approval_reports_not_written(self):
        self.app._clock = lambda: 9e9
        status, result = self._resolve()
        self.assertEqual((status, result["reason"]), (200, "expired"))
        self.assertEqual(result["approval_status"], "expired")
        self.assertEqual(self._tool_relics(), [])

    def test_a_member_role_cannot_resolve(self):
        token = set_principal({"tenant_id": "default", "roles": ["member"]})
        try:
            with self.assertRaises(Forbidden):
                self.app.resolve_tool_approval(
                    self.pending["approval_id"], {"status": "approved"}
                )
        finally:
            reset_principal(token)
        self.assertEqual(self._tool_relics(), [])

    def test_an_unknown_approval_is_404(self):
        status, _ = self.app.dispatch(
            "POST", "/v1/tools/approvals/appr_missing", {"status": "approved"}
        )
        self.assertEqual(status, 404)
