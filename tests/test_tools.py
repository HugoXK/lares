"""P52 (#55): the agent search tool is the chat read, audited by hash.

The card's diff test is the point of this file: the tool must return the same
memory ids as ``App.retrieve`` for the same query, or the two ranking paths
have already drifted. The audit event is asserted to carry a hash and ids, and
never the query or the memory text.
"""

import json
import unittest

from lares import tools
from lares.errors import ApiError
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
