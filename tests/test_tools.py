"""P52 (#55): the agent search tool is the chat read, audited by hash.

The card's diff test is the point of this file: the tool must return the same
memory ids as ``App.retrieve`` for the same query, or the two ranking paths
have already drifted. The audit event is asserted to carry a hash and ids, and
never the query or the memory text.
"""

import json
import unittest
from pathlib import Path

from lares import tools
from lares.errors import ApiError
from lares.memory import Memory
from lares.service import App, api_key_route_scope

ROOT = Path(__file__).resolve().parents[1]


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

    def _write_events(self):
        return [
            event
            for event in self.app.repo.list_events(limit=100)
            if event["type"] == tools.TOOL_EVENT_TYPE
        ]

    def test_the_event_names_the_written_relic_but_not_the_text(self):
        result = self.app.memory_tool_write(self._body(call_id="call_write"))
        payload = self._write_events()[0]["payload"]
        self.assertEqual((payload["tool"], payload["turn"]), ("write", 1))
        self.assertEqual(payload["decision"], "written")
        self.assertEqual(payload["memory_ids"], [result["memory_id"]])
        self.assertNotIn("jasmine", json.dumps(payload))

    def test_a_duplicate_event_names_the_surviving_relic(self):
        first = self.app.memory_tool_write(self._body())
        second = self.app.memory_tool_write(self._body())
        self.assertEqual(second["decision"], "not_written")
        events = self._write_events()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["payload"]["memory_ids"], [first["memory_id"]])
        self.assertEqual(events[1]["payload"]["memory_ids"], [first["memory_id"]])

    def test_the_published_request_schema_describes_a_callable_body(self):
        spec = json.loads(
            (ROOT / "lares" / "openapi.json").read_text(encoding="utf-8")
        )
        schema = spec["paths"]["/v1/tools/memory/write"]["post"]["requestBody"][
            "content"
        ]["application/json"]["schema"]
        # The schema is ``additionalProperties: false``, so a field the handler
        # reads but the schema does not name makes the endpoint uncallable for
        # any client generated from the contract.
        for name in ("character_id", "kind", "text", "evidence"):
            self.assertIn(name, schema["required"])
            self.assertIn(name, schema["properties"])
        for name in ("source_turn", "source_turn_id", "user_id", "call_id", "source_id"):
            self.assertIn(name, schema["properties"])
        self.assertEqual(set(self._body()) - set(schema["properties"]), set())
        self.assertLessEqual(set(schema["required"]), set(self._body()))
        self.assertEqual(
            self.app.memory_tool_write(self._body())["decision"], "written"
        )
        # ``source_turn`` stays optional on purpose: without it the handler
        # answers 200 ``rejected``/``source_turn_missing``, not a 400.
        minimal = {
            key: self._body()[key]
            for key in ("character_id", "kind", "text", "evidence")
        }
        result = self.app.memory_tool_write(minimal)
        self.assertEqual(
            (result["decision"], result["reason"]),
            ("rejected", "source_turn_missing"),
        )

    def test_the_route_dispatches_and_is_scoped_for_api_keys(self):
        status, result = self.app.dispatch("POST", "/v1/tools/memory/write", self._body())
        self.assertEqual((status, result["decision"]), (200, "written"))
        self.assertEqual(
            api_key_route_scope("POST", ["v1", "tools", "memory", "write"]),
            (True, "memory:write"),
        )
