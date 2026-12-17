"""P52 (#55): the agent search tool is the chat read, audited by hash.

The card's diff test is the point of this file: the tool must return the same
memory ids as ``App.retrieve`` for the same query, or the two ranking paths
have already drifted. The audit event is asserted to carry a hash and ids, and
never the query or the memory text.
"""

import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from lares import tools
from lares.atrest import AtRest, SealedApprovals, SealedMemories
from lares.auth import reset_principal, set_principal
from lares.crypto import CryptoError
from lares.errors import ApiError, Forbidden
from lares.memory import Memory
from lares.repository import InMemoryRepository
from lares.service import App, api_key_route_scope

ROOT = Path(__file__).resolve().parents[1]


def make_app(**kwargs):
    app = App(**kwargs)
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


class ToolWriteCapTests(unittest.TestCase):
    """The per-turn cap: one lock covers the count, the write and its audit row."""

    def _app(self, **kwargs):
        app, character = make_app(**kwargs)
        self.addCleanup(app.repo.close)
        add_turn(app, character)
        return app, character

    def _body(self, character, text="I like jasmine tea", **overrides):
        body = {
            "character_id": character["id"],
            "kind": "preference",
            "text": text,
            "source_turn": 1,
            "evidence": {"turn": 1, "start": 0, "end": len(text), "text": text},
        }
        body.update(overrides)
        return body

    def _relics(self, app, character):
        return [
            memory
            for memory in app.repo.list_memories(character["id"])
            if (memory.meta or {}).get("source") == "tool"
        ]

    def _write_events(self, app):
        return [
            event
            for event in app.repo.list_events(limit=100)
            if event["type"] == tools.TOOL_EVENT_TYPE
        ]

    def test_two_callers_racing_for_the_last_slot_land_one_relic(self):
        app, character = self._app(tool_writes_per_turn=1)
        original = App._record_tool_call

        def slow(self, tool, call_id, arguments, decision, started, **extra):
            # The audit append is the window the review widened: it happens after
            # the write, and it is what the count reads. Holding the lock across
            # it is the fix, so the sleep must not open a second window.
            if decision in tools.WRITE_DECISIONS:
                time.sleep(0.05)
            return original(self, tool, call_id, arguments, decision, started, **extra)

        results: list = []
        barrier = threading.Barrier(2)

        bodies = (self._body(character), self._body(character, text="Ada is my sister"))

        def call(body):
            barrier.wait()
            results.append(app.memory_tool_write(body))

        with mock.patch.object(App, "_record_tool_call", slow):
            threads = [threading.Thread(target=call, args=(body,)) for body in bodies]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
        self.assertEqual(sorted(r["decision"] for r in results), ["capped", "written"])
        self.assertEqual(len(self._relics(app, character)), 1)

    def test_a_burst_of_cheap_calls_does_not_buy_another_budget(self):
        app, character = self._app(tool_writes_per_turn=3)
        first = self._body(character)
        self.assertEqual(app.memory_tool_write(first)["decision"], "written")
        # Duplicates are audited with this turn and conversation but write
        # nothing: a fixed page of them would push the accepted writes out of
        # the window and hand the caller a fresh budget.
        for _ in range(500):
            self.assertEqual(app.memory_tool_write(dict(first))["decision"], "not_written")
        for text in ("Miso is a cat", "Ada is my sister"):
            self.assertEqual(
                app.memory_tool_write(self._body(character, text=text))["decision"],
                "written",
            )
        result = app.memory_tool_write(self._body(character, text="The sky is blue"))
        self.assertEqual(result["decision"], "capped")
        self.assertEqual(len(self._relics(app, character)), 3)

    def test_the_audit_row_is_appended_inside_the_write_lock(self):
        app, character = self._app(tool_writes_per_turn=3)
        seen = []
        original = App._record_tool_call

        def watching(self, tool, call_id, arguments, decision, started, **extra):
            # The count reads this row on the next call, so appending it after
            # the lock would let two callers pass on the same pre-append count.
            if decision in tools.WRITE_DECISIONS:
                seen.append(self._tool_write_lock.locked())
            return original(self, tool, call_id, arguments, decision, started, **extra)

        with mock.patch.object(App, "_record_tool_call", watching):
            self.assertEqual(
                app.memory_tool_write(self._body(character))["decision"], "written"
            )
        self.assertEqual(seen, [True])

    def test_a_pending_approval_takes_a_slot_in_the_cap(self):
        app, character = self._app(tool_writes_per_turn=1)
        flagged = self._body(character, text="My card is 4111 1111 1111 1111.")
        self.assertEqual(
            app.memory_tool_write(flagged)["decision"], "pending_approval"
        )
        result = app.memory_tool_write(self._body(character, text="Ada is my sister"))
        self.assertEqual(result["decision"], "capped")

    def test_a_zero_cap_disables_tool_writes(self):
        app, character = self._app(tool_writes_per_turn=0)
        result = app.memory_tool_write(self._body(character))
        self.assertEqual(result["decision"], "capped")
        self.assertEqual(self._relics(app, character), [])

    def test_a_capped_call_is_audited_with_the_count_and_no_relic_id(self):
        app, character = self._app(tool_writes_per_turn=1)
        first = app.memory_tool_write(self._body(character))
        app.memory_tool_write(self._body(character, text="Ada is my sister"))
        payload = self._write_events(app)[0]["payload"]
        self.assertEqual(payload["decision"], "capped")
        self.assertEqual(payload["memory_ids"], [])
        self.assertEqual(payload["writes_this_turn"], 1)
        written = self._write_events(app)[-1]["payload"]
        self.assertEqual(written["writes_this_turn"], 1)
        self.assertEqual(written["memory_ids"], [first["memory_id"]])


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


class FakeCipher:
    """Reversible and tenant-bound, like the real adapter for these tests."""

    def seal(self, tenant_id, plaintext):
        return b"F|" + tenant_id.encode("utf-8") + b"|" + bytes(plaintext)

    def open(self, tenant_id, blob):
        prefix = b"F|" + tenant_id.encode("utf-8") + b"|"
        if not bytes(blob).startswith(prefix):
            raise CryptoError("blob belongs to another tenant")
        return bytes(blob)[len(prefix) :]


class SealedToolWriteTests(unittest.TestCase):
    """The pending payload holds the flagged text, so the route seals it too."""

    def test_a_pending_payload_is_not_stored_in_plaintext(self):
        inner = InMemoryRepository()
        self.addCleanup(inner.close)
        app = App(repository=SealedApprovals(inner, AtRest(FakeCipher())))
        character = app.create_character(
            {"name": "Aurelia", "description": "A quiet archivist.",
             "system_prompt": "You are Aurelia.", "greeting": "You're back.",
             "canon": ["Aurelia keeps the ledger."]}
        )
        add_turn(app, character)
        text = "My email is ada@example.com."
        result = app.memory_tool_write(
            {
                "character_id": character["id"],
                "kind": "fact",
                "text": text,
                "source_turn": 1,
                "evidence": {"turn": 1, "start": 0, "end": len(text), "text": text},
            }
        )
        self.assertEqual(result["decision"], "pending_approval")
        stored = json.dumps(inner.memory_approvals[result["approval_id"]])
        self.assertIn("LAR1:", stored)
        self.assertNotIn("ada@example.com", stored)
        approval = app.repo.get_memory_approval(result["approval_id"])
        self.assertEqual(approval["payload"]["text"], text)

class SealedToolCorrectTests(unittest.TestCase):
    """The approved correction writes a new relic, so it must be sealed too."""

    def test_an_approved_correction_does_not_store_plaintext(self):
        inner = InMemoryRepository()
        self.addCleanup(inner.close)
        seam = AtRest(FakeCipher())
        app = App(repository=SealedApprovals(SealedMemories(inner, seam), seam))
        principal = set_principal({"tenant_id": "default", "roles": ["admin"]})
        self.addCleanup(reset_principal, principal)
        character = app.create_character(
            {"name": "Aurelia", "description": "A quiet archivist.",
             "system_prompt": "You are Aurelia.", "greeting": "You're back.",
             "canon": ["Aurelia keeps the ledger."]}
        )
        add_turn(app, character)
        written = app.memory_tool_write(
            {
                "character_id": character["id"],
                "kind": "preference",
                "text": "I like jasmine tea",
                "source_turn": 1,
                "evidence": {
                    "turn": 1, "start": 0, "end": 18, "text": "I like jasmine tea",
                },
            }
        )
        pending = app.memory_tool_correct(
            {"memory_id": written["memory_id"], "text": "I prefer oolong tea"}
        )
        self.assertEqual(pending["decision"], "pending_approval")
        status, result = app.dispatch(
            "POST", "/v1/tools/approvals/" + pending["approval_id"],
            {"status": "approved"},
        )
        self.assertEqual((status, result["decision"]), (200, "written"))
        raw = inner.memories[result["memory_id"]].text
        self.assertTrue(raw.startswith("LAR1:"))
        self.assertNotIn("oolong", raw)


class ToolCorrectTests(unittest.TestCase):
    """A correction supersedes, so it waits for a person like the write tool."""

    def setUp(self):
        self.app, self.character = make_app()
        self.addCleanup(self.app.repo.close)
        add_turn(self.app, self.character)
        self._principal = set_principal({"tenant_id": "default", "roles": ["admin"]})
        self.addCleanup(reset_principal, self._principal)
        self.written = self.app.memory_tool_write(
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
        self.assertEqual(self.written["decision"], "written")

    def _correct(self, text="I prefer oolong tea"):
        return self.app.memory_tool_correct(
            {"memory_id": self.written["memory_id"], "text": text}
        )

    def _resolve(self, approval_id, status="approved"):
        return self.app.dispatch(
            "POST", "/v1/tools/approvals/" + approval_id, {"status": status}
        )

    def test_a_correction_waits_for_a_person_then_supersedes(self):
        pending = self._correct()
        self.assertEqual(pending["decision"], "pending_approval")
        self.assertEqual(pending["reason"], "supersedes:1")
        self.assertEqual(
            len(self.app.repo.list_memory_approvals(tenant_id="default")), 1
        )
        # Nothing moves until the approval is answered.
        untouched = self.app.repo.get_memory(
            self.written["memory_id"], tenant_id="default"
        )
        self.assertEqual(untouched.status, "active")

        status, result = self._resolve(pending["approval_id"])
        self.assertEqual((status, result["decision"]), (200, "written"))
        self.assertNotEqual(result["memory_id"], self.written["memory_id"])
        self.assertEqual(
            result["provenance"]["corrected_from"], self.written["memory_id"]
        )
        self.assertEqual(result["provenance"]["source_turn"], 1)
        old = self.app.repo.get_memory(self.written["memory_id"], tenant_id="default")
        self.assertEqual(old.status, "superseded")
        new = self.app.repo.get_memory(result["memory_id"], tenant_id="default")
        self.assertEqual(new.meta["corrected_from"], self.written["memory_id"])

    def test_a_pii_correction_names_the_pii_and_denial_writes_nothing(self):
        pending = self._correct("My email is ada@example.com.")
        self.assertEqual(pending["decision"], "pending_approval")
        self.assertIn("pii:email", pending["reason"])
        self.assertIn("supersedes:1", pending["reason"])
        status, result = self._resolve(pending["approval_id"], "denied")
        self.assertEqual((status, result["decision"]), (200, "not_written"))
        self.assertEqual(result["approval_status"], "denied")
        old = self.app.repo.get_memory(self.written["memory_id"], tenant_id="default")
        self.assertEqual(old.status, "active")

    def test_a_correction_is_refused_at_the_cap(self):
        app, character = make_app(tool_writes_per_turn=1)
        self.addCleanup(app.repo.close)
        add_turn(app, character)
        body = {
            "character_id": character["id"],
            "kind": "fact",
            "text": "I keep a ledger",
            "source_turn": 1,
            "evidence": {
                "turn": 1, "start": 0, "end": 15, "text": "I keep a ledger",
            },
        }
        written = app.memory_tool_write(body)
        self.assertEqual(written["decision"], "written")
        result = app.memory_tool_correct(
            {"memory_id": written["memory_id"], "text": "I keep two ledgers"}
        )
        self.assertEqual(result["decision"], "capped")
        self.assertEqual(result["writes_this_turn"], 1)

    def test_an_approved_correction_is_charged_to_the_turn(self):
        app, character = make_app(tool_writes_per_turn=2)
        self.addCleanup(app.repo.close)
        add_turn(app, character)
        first = app.memory_tool_write(
            {
                "character_id": character["id"],
                "kind": "fact",
                "text": "I keep a ledger",
                "source_turn": 1,
                "evidence": {
                    "turn": 1, "start": 0, "end": 15, "text": "I keep a ledger",
                },
            }
        )
        self.assertEqual(first["decision"], "written")
        pending = app.memory_tool_correct(
            {"memory_id": first["memory_id"], "text": "I keep two ledgers"}
        )
        self.assertEqual(pending["decision"], "pending_approval")
        status, result = app.dispatch(
            "POST", "/v1/tools/approvals/" + pending["approval_id"],
            {"status": "approved"},
        )
        self.assertEqual((status, result["decision"]), (200, "written"))
        refused = app.memory_tool_write(
            {
                "character_id": character["id"],
                "kind": "fact",
                "text": "I keep three ledgers",
                "source_turn": 1,
                "evidence": {
                    "turn": 1, "start": 0, "end": 20, "text": "I keep three ledgers",
                },
            }
        )
        self.assertEqual(refused["decision"], "capped")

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

    def test_a_capped_turn_cannot_keep_deleting(self):
        app, character = make_app(tool_writes_per_turn=1)
        self.addCleanup(app.repo.close)
        add_turn(app, character)
        text = "I keep a ledger"
        memory_id = app.memory_tool_write(
            {
                "character_id": character["id"],
                "kind": "fact",
                "text": text,
                "source_turn": 1,
                "evidence": {"turn": 1, "start": 0, "end": len(text), "text": text},
            }
        )["memory_id"]
        token = set_principal({"tenant_id": "default", "roles": ["admin"]})
        try:
            # The write already spent the only slot of turn 1.
            result = app.memory_tool_forget({"memory_id": memory_id, "confirm": True})
            self.assertEqual(result["decision"], "capped")
            self.assertEqual(result["writes_this_turn"], 1)
            pending = app.memory_tool_forget({"memory_id": memory_id})
            self.assertEqual(pending["decision"], "capped")
        finally:
            reset_principal(token)
        self.assertEqual(
            app.repo.get_memory(memory_id, tenant_id="default").status, "active"
        )

    def test_a_forget_spends_the_turn_and_blocks_the_next_write(self):
        app, character = make_app(tool_writes_per_turn=2)
        self.addCleanup(app.repo.close)
        add_turn(app, character)
        first = "I keep a ledger"
        memory_id = app.memory_tool_write(
            {
                "character_id": character["id"],
                "kind": "fact",
                "text": first,
                "source_turn": 1,
                "evidence": {"turn": 1, "start": 0, "end": len(first), "text": first},
            }
        )["memory_id"]
        token = set_principal({"tenant_id": "default", "roles": ["admin"]})
        try:
            result = app.memory_tool_forget({"memory_id": memory_id, "confirm": True})
        finally:
            reset_principal(token)
        self.assertEqual(result["decision"], "written")
        self.assertEqual(result["writes_this_turn"], 2)
        next_text = "I keep two ledgers"
        refused = app.memory_tool_write(
            {
                "character_id": character["id"],
                "kind": "fact",
                "text": next_text,
                "source_turn": 1,
                "evidence": {
                    "turn": 1, "start": 0, "end": len(next_text), "text": next_text,
                },
            }
        )
        self.assertEqual(refused["decision"], "capped")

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

    def test_the_replay_runs_inside_the_write_lock(self):
        seen = []
        original = self.app._apply_plan

        def spy(plan, record):
            seen.append(self.app._tool_write_lock.locked())
            return original(plan, record)

        self.app._apply_plan = spy
        status, result = self._resolve()
        self.assertEqual((status, result["decision"]), (200, "written"))
        self.assertEqual(seen, [True])

    def test_the_replay_is_audited_with_the_slot_it_reserved(self):
        self._resolve()
        written = [
            event for event in self.app.repo.list_events(limit=50)
            if event["type"] == tools.TOOL_EVENT_TYPE
            and event["payload"]["decision"] == "written"
        ]
        self.assertEqual(written[-1]["payload"]["writes_this_turn"], 1)
        self.assertEqual(len(written[-1]["payload"]["memory_ids"]), 1)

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
