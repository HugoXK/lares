import json
import sqlite3
import unittest
from types import SimpleNamespace

from test_app import make_app

from lares.companionbench import _contradiction_rate
from lares.errors import ApiError
from lares.memory import new_memory
from lares.persona import BASELINE_REPLIES
from lares.repository import SqliteRepository
from lares.service import PUBLIC_CITATION_FIELDS, App


class _LeakyRetrievalApp(App):
    """Retrieval that also hands attribution a row from outside the prompt.

    This is the failure the response guard must absorb: a row from another
    character (or one that was never selected) reaching the citation step must
    not become a citation.
    """

    foreign: tuple = ()

    def _retrieve_memories(self, character_id, branch, text, now, **kwargs):
        used = super()._retrieve_memories(
            character_id, branch, text, now, **kwargs
        )
        sink = kwargs.get("candidates_out")
        if sink is not None:
            sink.extend(dict(row) for row in self.foreign)
        return used


class SpyGateway:
    """Records every call; replies with a fixed string."""

    name = "spy"

    def __init__(self, reply="You're back. The ledger is safe."):
        self.reply_text = reply
        self.calls = []

    def reply(self, spec, memories, user_text, history=()):
        self.calls.append(
            {
                "user_text": user_text,
                "memories": list(memories),
                "history": [dict(item) for item in history],
            }
        )
        return self.reply_text

    def stream_reply(self, spec, memories, user_text, history=()):
        self.calls.append(
            {
                "user_text": user_text,
                "memories": list(memories),
                "history": [dict(item) for item in history],
            }
        )
        for word in self.reply_text.split(" "):
            yield word + " "


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.gateway = SpyGateway()
        self.app = App(gateway=self.gateway)
        self.app, self.character, self.conversation = self._boot(self.app)

    def _boot(self, app):
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        return app, character, conversation

    def test_gateway_sees_previous_turns(self):
        self.app.post_message(self.conversation["id"], {"text": "I had a rough day."})
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})

        last = self.gateway.calls[-1]
        self.assertEqual(last["user_text"], "I prefer tea.")
        self.assertEqual(
            [item["text"] for item in last["history"]],
            ["I had a rough day.", "You're back. The ledger is safe."],
        )

    def test_regenerate_sees_history_before_regenerated_turn(self):
        self.app.post_message(self.conversation["id"], {"text": "I had a rough day."})
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.app.regenerate(self.conversation["id"], {})
        last = self.gateway.calls[-1]
        self.assertEqual(
            [item["text"] for item in last["history"]],
            ["I had a rough day.", "You're back. The ledger is safe."],
        )
        self.assertEqual(last["user_text"], "I prefer tea.")


class OutputScreeningTests(unittest.TestCase):
    def _make_app(self, reply):
        gateway = SpyGateway(reply=reply)
        app = App(gateway=gateway)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        return app, character, conversation

    def test_blocked_reply_is_replaced_and_logged(self):
        app, character, conversation = self._make_app(
            "Here is some explicit sexual content for you."
        )
        result = app.post_message(conversation["id"], {"text": "tell me something"})

        self.assertNotIn("explicit", result["reply"])
        self.assertTrue(result["reply"])
        logs = app.list_moderation()
        self.assertTrue(any(log["action"] == "screened" for log in logs))

        messages = app.list_messages(conversation["id"])
        self.assertEqual(messages[-1]["meta"].get("screened"), True)

    def test_regenerate_also_screens(self):
        app, character, conversation = self._make_app("fine reply")
        app.post_message(conversation["id"], {"text": "hello"})
        app.gateway.reply_text = "more explicit sexual content here"
        result = app.regenerate(conversation["id"], {})
        self.assertNotIn("explicit", result["reply"])
        self.assertTrue(any(log["action"] == "screened" for log in app.list_moderation()))


class WritePipelineTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()

    def test_duplicate_message_is_not_written_twice(self):
        first = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.assertEqual(first["extraction"]["written"], 1)

        second = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.assertEqual(second["extraction"]["written"], 0)
        self.assertEqual(second["extraction"]["skipped"], 1)
        self.assertEqual(
            len(self.app.list_memories(self.character["id"])), 1
        )

    def test_preference_flip_supersedes_old_memory(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        flipped = self.app.post_message(
            self.conversation["id"], {"text": "I hate tea now."}
        )
        self.assertEqual(flipped["extraction"]["superseded"], 1)

        active = self.app.list_memories(self.character["id"])
        self.assertEqual(len(active), 1)
        self.assertIn("hate tea", active[0]["text"])

        all_memories = self.app.list_memories(
            self.character["id"], include_all=True
        )
        statuses = {memory["status"] for memory in all_memories}
        self.assertIn("superseded", statuses)


class AsyncExtractionTests(unittest.TestCase):
    def setUp(self):
        self.app = App(async_extraction=True)
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )

    def tearDown(self):
        self.app.stop_extraction_worker(timeout=2)

    def test_extraction_runs_after_the_reply(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.assertEqual(result["extraction"]["status"], "queued")
        self.assertEqual(result["memory_written"], [])

        self.assertTrue(self.app.drain_extraction(timeout=5))
        memories = self.app.list_memories(self.character["id"])
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["kind"], "preference")

        events = self.app.list_events(self.conversation["id"])
        types = {event["type"] for event in events}
        self.assertIn("memory.written", types)

    def test_async_pipeline_reconciles_contradictions(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.assertTrue(self.app.drain_extraction(timeout=5))
        self.app.post_message(
            self.conversation["id"], {"text": "I hate tea now."}
        )
        self.assertTrue(self.app.drain_extraction(timeout=5))

        active = self.app.list_memories(self.character["id"])
        self.assertEqual(len(active), 1)
        self.assertIn("hate tea", active[0]["text"])


class StreamMessageTests(unittest.TestCase):
    def setUp(self):
        self.gateway = SpyGateway()
        self.app = App(gateway=self.gateway)
        self.character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )

    def _frames(self, conversation_id, text):
        handle = self.app.stream_message(conversation_id, {"text": text})
        meta = handle.meta
        events = list(handle.events)
        return meta, events

    def test_stream_emits_meta_chunks_and_done(self):
        meta, events = self._frames(self.conversation["id"], "I prefer tea.")
        self.assertEqual(meta["engine"], "spy")
        self.assertEqual(meta["turn"], 1)

        kinds = [event["event"] for event in events]
        self.assertIn("chunk", kinds)
        self.assertEqual(kinds[-1], "done")

        chunks = "".join(
            event["text"] for event in events if event["event"] == "chunk"
        )
        self.assertEqual(chunks.strip(), self.gateway.reply_text.strip())

        done = events[-1]["payload"]
        self.assertEqual(done["engine"], "spy")
        self.assertEqual(done["turn"], 1)
        self.assertEqual(done["extraction"]["written"], 1)

        messages = self.app.list_messages(self.conversation["id"])
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[-1]["role"], "assistant")
        self.assertEqual(messages[-1]["text"], chunks)

    def test_stream_history_reaches_gateway(self):
        self.app.post_message(self.conversation["id"], {"text": "Hello there."})
        self._frames(self.conversation["id"], "I prefer tea.")
        last = self.gateway.calls[-1]
        self.assertEqual(
            [item["text"] for item in last["history"]],
            ["Hello there.", "You're back. The ledger is safe."],
        )

    def test_stream_blocked_input_raises(self):
        with self.assertRaises(ApiError):
            self.app.stream_message(
                self.conversation["id"], {"text": "i am 12 years old"}
            )

    def test_stream_self_harm_routes_to_support(self):
        handle = self.app.stream_message(
            self.conversation["id"], {"text": "I want to end my life."}
        )
        self.assertEqual(handle.meta["engine"], "safety")
        events = list(handle.events)
        self.assertEqual(events[-1]["event"], "done")
        payload = events[-1]["payload"]
        self.assertIn("crisis line", payload["reply"])
        self.assertEqual(payload["citations"], [])
        self.assertEqual(payload["grounding"]["status"], "no_claims")

    def test_stream_done_payload_carries_scoped_citations(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.gateway.reply_text = "I remember: I prefer tea over coffee."
        _, events = self._frames(self.conversation["id"], "Do I like tea?")
        done = events[-1]["payload"]
        self.assertEqual(done["grounding"]["status"], "grounded")
        self.assertEqual(len(done["citations"]), 1)
        used_ids = {memory["id"] for memory in done["memories_used"]}
        self.assertIn(done["citations"][0]["memory_id"], used_ids)
        self.assertEqual(set(done["citations"][0]), set(PUBLIC_CITATION_FIELDS))

    def test_stream_survives_client_disconnect(self):
        handle = self.app.stream_message(
            self.conversation["id"], {"text": "I prefer tea."}
        )
        generator = handle.events
        next(generator)  # consume one chunk, then drop the client
        generator.close()

        messages = self.app.list_messages(self.conversation["id"])
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[-1]["role"], "assistant")
        # The peer left mid-answer: the text is kept, but it is not a
        # finished turn and must not be presented as one.
        self.assertTrue(messages[-1]["meta"]["partial"])

    def test_stream_records_time_to_first_token(self):
        self._frames(self.conversation["id"], "I prefer tea.")
        rendered = self.app.metrics.render()
        self.assertIn('lares_stream_ttft_seconds_count{engine="spy"} 1', rendered)

    def test_stream_errors_are_counted(self):
        class FailingGateway(SpyGateway):
            def stream_reply(self, spec, memories, user_text, history=()):
                raise ApiError(502, "upstream_error", "model is down")

        gateway = FailingGateway()
        app = App(gateway=gateway)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        handle = app.stream_message(conversation["id"], {"text": "Hello."})
        events = list(handle.events)
        self.assertEqual(events[0]["event"], "error")
        self.assertIn(
            'lares_stream_errors_total{engine="spy"} 1', app.metrics.render()
        )


class PartialStreamTests(unittest.TestCase):
    """A stream that dies mid-answer keeps the text but says it is partial."""

    def _app(self, gateway):
        app = App(gateway=gateway)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        return app, conversation

    def test_a_mid_stream_failure_marks_the_stored_turn_partial(self):
        class FailingGateway(SpyGateway):
            def stream_reply(self, spec, memories, user_text, history=()):
                yield "I was saying"
                raise ApiError(502, "stream_incomplete", "model ended early")

        app, conversation = self._app(FailingGateway())
        handle = app.stream_message(conversation["id"], {"text": "Hello."})
        events = list(handle.events)

        error = events[-1]
        self.assertEqual(error["event"], "error")
        self.assertEqual(error["payload"]["code"], "stream_incomplete")
        self.assertTrue(error["payload"]["partial"])
        self.assertTrue(error["payload"]["stored"])
        self.assertEqual(error["payload"]["turn"], 1)

        messages = app.list_messages(conversation["id"])
        self.assertEqual(messages[-1]["text"], "I was saying")
        self.assertTrue(messages[-1]["meta"]["partial"])

    def test_a_failure_before_any_text_stores_the_apology_unmarked(self):
        class DeadGateway(SpyGateway):
            def stream_reply(self, spec, memories, user_text, history=()):
                raise ApiError(502, "upstream_error", "model is down")
                yield  # pragma: no cover

        app, conversation = self._app(DeadGateway())
        events = list(
            app.stream_message(conversation["id"], {"text": "Hello."}).events
        )
        error = events[-1]
        self.assertEqual(error["event"], "error")
        self.assertFalse(error["payload"]["partial"])
        message = app.list_messages(conversation["id"])[-1]
        self.assertNotIn("partial", message.get("meta") or {})

    def test_a_settlement_failure_is_reported_not_raised(self):
        class BrokenSettlementApp(App):
            def _finalize_reply(self, *args, **kwargs):
                raise ApiError(500, "settle_failed", "the store is down")

        app = BrokenSettlementApp(gateway=SpyGateway())
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        events = list(
            app.stream_message(conversation["id"], {"text": "Hello."}).events
        )
        error = events[-1]
        self.assertEqual(error["event"], "error")
        self.assertEqual(error["payload"]["code"], "settle_failed")
        self.assertFalse(error["payload"]["stored"])

    def test_a_store_level_settlement_failure_is_reported_not_raised(self):
        # The guard used to catch ``LaresError`` only, so a disk-level failure
        # escaped a generator that had already written frames: the socket died
        # and the client saw "ended early" with no reason (#681 review).
        class LockedStoreApp(App):
            def _append_message(self, conversation_id, role, *args, **kwargs):
                if role != "assistant":
                    return super()._append_message(
                        conversation_id, role, *args, **kwargs
                    )
                raise sqlite3.OperationalError("database is locked")

        app = LockedStoreApp(gateway=SpyGateway())
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        events = list(
            app.stream_message(conversation["id"], {"text": "Hello."}).events
        )
        error = events[-1]
        self.assertEqual(error["event"], "error")
        self.assertEqual(error["payload"]["code"], "settle_failed")
        self.assertFalse(error["payload"]["stored"])
        self.assertFalse(error["payload"]["partial"])

    def test_a_failure_after_the_row_landed_still_reports_it_stored(self):
        # A settlement can raise after the assistant row is written (the
        # moderation row, the audit event, extraction). "stored" is the row on
        # disk, not "finalisation raised nothing": reporting it as absent
        # offers a retry for a partial the store already holds.
        class BrokenEventApp(App):
            def _append_event(self, event_type, *args, **kwargs):
                if event_type != "message.assistant":
                    return super()._append_event(event_type, *args, **kwargs)
                raise sqlite3.OperationalError("database is locked")

        app = BrokenEventApp(gateway=SpyGateway())
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        events = list(
            app.stream_message(conversation["id"], {"text": "Hello."}).events
        )
        error = events[-1]
        self.assertEqual(error["event"], "error")
        self.assertEqual(error["payload"]["code"], "settle_failed")
        self.assertTrue(error["payload"]["stored"])
        self.assertFalse(error["payload"]["partial"])
        stored = [
            message
            for message in app.list_messages(conversation["id"])
            if message.get("role") == "assistant"
        ]
        self.assertEqual(len(stored), 1)
        self.assertTrue(stored[0]["text"].strip())


class ContradictionReplyTests(unittest.TestCase):
    def test_reply_does_not_recite_the_superseded_fact(self):
        app, character, conversation = make_app()
        old_text = "I like tea more than coffee."
        new_text = "I hate tea more than coffee."

        app.post_message(conversation["id"], {"text": old_text})
        result = app.post_message(conversation["id"], {"text": new_text})

        self.assertNotIn(old_text, result["reply"])
        self.assertIn(new_text, result["reply"])

        active = [memory.text for memory in app.repo.list_memories(character["id"], "main")]
        self.assertIn(new_text, active)
        self.assertNotIn(old_text, active)

        retrieved = [
            memory.text
            for memory in app._retrieve_memories(
                character["id"], "main", "tea", app.now()
            )
        ]
        self.assertNotIn(old_text, retrieved)
        self.assertIn(new_text, retrieved)


class ContradictionRateBoundaryTests(unittest.TestCase):
    """The rate must be bounded by construction and tell the states apart."""

    class _FakeApp:
        def __init__(self, mode):
            self.mode = mode
            self.repo = self
            self._previous = None
            self._last = None

        def post_message(self, conversation_id, payload):
            text = str(payload["text"])
            self._previous, self._last = self._last, text
            if self.mode == "all-leak":
                return {"reply": self._previous or ""}
            return {"reply": text}

        def list_memories(self, character_id, branch="main", *args, **kwargs):
            if self.mode == "all-leak":
                return [SimpleNamespace(text=self._previous or "")]
            if self.mode == "clean":
                return [SimpleNamespace(text=self._last or "")]
            return []

        def _retrieve_memories(self, character_id, branch, query, now):
            if self.mode == "all-leak":
                return [SimpleNamespace(text=self._previous or "")]
            return [SimpleNamespace(text=self._last or "")]

    def test_rate_is_bounded_and_distinguishes_states(self):
        self.assertEqual(
            _contradiction_rate(self._FakeApp("clean"), "char", "conv"), 0.0
        )
        self.assertEqual(
            _contradiction_rate(
                self._FakeApp("new-not-active"), "char", "conv"
            ),
            1 / 3,
        )
        self.assertEqual(
            _contradiction_rate(self._FakeApp("all-leak"), "char", "conv"), 1.0
        )


class CitationTests(unittest.TestCase):
    """#255: a reply cites only the relic it was prompted with, or says why."""

    def setUp(self):
        self.gateway = SpyGateway(reply="I remember: I prefer tea over coffee.")
        self.app = App(gateway=self.gateway)
        self.character = self.app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )

    def test_reply_cites_the_relic_it_was_prompted_with(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "Do I like tea?"}
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(len(result["citations"]), 1)
        citation = result["citations"][0]
        used_ids = {memory["id"] for memory in result["memories_used"]}
        self.assertIn(citation["memory_id"], used_ids)
        self.assertEqual(citation["text"], "I prefer tea over coffee.")
        supported = [
            row for row in result["grounding"]["sentences"] if row["supported"]
        ]
        self.assertEqual(
            supported[0]["citations"][0]["memory_id"], citation["memory_id"]
        )
        self.assertEqual(set(citation), set(PUBLIC_CITATION_FIELDS))

    def test_unsupported_reply_cites_nothing_and_says_so(self):
        # Switch-level: also satisfied by an implementation that never cites.
        self.gateway.reply_text = "Your sister's name is Ines."
        result = self.app.post_message(
            self.conversation["id"], {"text": "What is my sister's name?"}
        )
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["grounding"]["status"], "unsupported")
        self.assertTrue(
            all(
                row["supported"] is not True
                for row in result["grounding"]["sentences"]
            )
        )

    def test_safety_reply_is_explicitly_no_claims(self):
        # Switch-level: pins the explicit no_claims label, not citation scope.
        result = self.app.post_message(
            self.conversation["id"], {"text": "I want to end my life."}
        )
        self.assertEqual(result["engine"], "safety")
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["grounding"]["status"], "no_claims")
        self.assertEqual(result["grounding"]["claims"], 0)
        self.assertEqual(result["grounding"]["sentences"], [])

    def test_regenerate_carries_scoped_citations(self):
        self.app.post_message(self.conversation["id"], {"text": "Do I like tea?"})
        result = self.app.regenerate(self.conversation["id"], {})
        self.assertEqual(result["grounding"]["status"], "grounded")
        used_ids = {memory["id"] for memory in result["memories_used"]}
        self.assertIn(result["citations"][0]["memory_id"], used_ids)


def _row(memory_id, text, *, branch="main"):
    """Only the fields the citation boundary reads: id, text, branch, selected."""

    return {
        "memory_id": memory_id,
        "text": text,
        "branch_id": branch,
        "selected": True,
    }


class CitationScopeTests(unittest.TestCase):
    """#255 privacy: an out-of-prompt or other-tenant id must never be cited."""

    def setUp(self):
        self.gateway = SpyGateway(reply="Your sister's name is Ines.")
        self.app = _LeakyRetrievalApp(gateway=self.gateway)
        self.character = self.app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        other = self.app.create_character(
            {"name": "Bastian", "system_prompt": "You are Bastian."}
        )
        foreign = new_memory(
            "fact",
            "Your sister's name is Ines.",
            meta={"character_id": other["id"]},
        )
        self.app.repo.save_memory(foreign)
        self.foreign_id = foreign.id
        self.app.foreign = (
            _row(self.foreign_id, "Your sister's name is Ines."),
            _row("mem_never_retrieved", "Your sister's name is Ines.", branch="side"),
        )

    def test_out_of_prompt_and_foreign_rows_are_never_cited(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "What is my sister's name?"}
        )
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["grounding"]["status"], "unsupported")
        body = json.dumps(result)
        self.assertNotIn(self.foreign_id, body)
        self.assertNotIn("mem_never_retrieved", body)

    def test_prompted_row_is_cited_while_foreign_rows_are_not(self):
        # Positive control for the guard above: same injected candidates, but
        # the in-prompt row must still be cited, so "always empty" cannot pass.
        self.gateway.reply_text = "I remember: I prefer tea over coffee."
        result = self.app.post_message(
            self.conversation["id"], {"text": "Do I like tea?"}
        )
        self.assertEqual(result["grounding"]["status"], "grounded")
        self.assertEqual(len(result["citations"]), 1)
        citation = result["citations"][0]
        used_ids = {memory["id"] for memory in result["memories_used"]}
        self.assertIn(citation["memory_id"], used_ids)
        self.assertNotEqual(citation["memory_id"], self.foreign_id)
        self.assertNotIn(self.foreign_id, json.dumps(result))
        self.assertEqual(set(citation), set(PUBLIC_CITATION_FIELDS))



class ConversationScopeTests(unittest.TestCase):
    """A conversation's relic must not come back in another conversation's read.

    The library helper was proven by `#453`; this is the same guarantee asked
    through `Service.post_message`, which is where a leak would actually reach a
    reply.
    """

    def setUp(self):
        self.gateway = SpyGateway()
        self.app = App(gateway=self.gateway)
        character = self.app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        self.character = character
        self.here = self.app.create_conversation({"character_id": character["id"]})
        self.there = self.app.create_conversation({"character_id": character["id"]})

    def _save(self, conversation, text):
        memory = new_memory(
            "fact",
            text,
            branch_id="main",
            meta={
                "character_id": self.character["id"],
                "conversation_id": conversation["id"],
            },
        )
        self.app.repo.save_memory(memory)
        return memory

    def test_a_second_conversations_relic_never_reaches_the_reply(self):
        secret = self._save(self.there, "the ledger password is hunter2")
        self.app.post_message(self.here["id"], {"text": "what is the ledger password?"})
        seen = [
            memory.id
            for call in self.gateway.calls
            for memory in call["memories"]
        ]
        self.assertNotIn(secret.id, seen)

    def test_this_conversations_relic_still_reaches_the_reply(self):
        mine = self._save(self.here, "the ledger password is hunter2")
        self.app.post_message(self.here["id"], {"text": "what is the ledger password?"})
        seen = [
            memory.id
            for call in self.gateway.calls
            for memory in call["memories"]
        ]
        self.assertIn(mine.id, seen)


class _DriftGateway:
    """Replies with whichever text the test set last, and keeps each spec."""

    name = "drift"

    def __init__(self):
        self.reply_text = ""
        self.specs = []

    def reply(self, spec, memories, user_text, history=()):
        self.specs.append(spec)
        return self.reply_text


class DriftLoopTests(unittest.TestCase):
    TERSE = "Yes. Fine. Okay."
    FORMAL = (
        "Furthermore, I believe that the proposal requires careful consideration. "
        "Therefore, we should proceed deliberately. Regarding the schedule, please confirm."
    )

    def setUp(self):
        self.gateway = _DriftGateway()
        self.app = App(gateway=self.gateway)
        self.character = self.app.create_character(
            {"name": "Aurelia", "description": "A quiet archivist.",
             "system_prompt": "You are Aurelia.", "greeting": "You're back."}
        )
        self.conversation = self.app.create_conversation({"character_id": self.character["id"]})

    def _say(self, reply):
        self.gateway.reply_text = reply
        self.app.post_message(self.conversation["id"], {"text": "hello"})

    def test_an_alarm_corrects_the_next_prompt(self):
        for _ in range(BASELINE_REPLIES):
            self._say(self.TERSE)
        self._say(self.FORMAL)
        # The alarm is raised by this reply, so its own prompt predates it.
        self.assertNotIn("## Style correction", self.gateway.specs[-1].render_system_prompt())

        self._say(self.TERSE)
        prompt = self.gateway.specs[-1].render_system_prompt()
        self.assertIn("## Style correction", prompt)
        self.assertIn("sentence length is far above the baseline", prompt)

        card = self.app.repo.get_character(self.character["id"], tenant_id="default")["card"]
        self.assertTrue(card["persona_drift"]["alarm"])

        # Regeneration rebuilds the spec outside ``_chat_prelude``; it must
        # carry the same correction or a retry would silently drop it.
        self.app.regenerate(self.conversation["id"], {})
        self.assertIn("## Style correction", self.gateway.specs[-1].render_system_prompt())

    def test_the_transition_emits_one_audited_event(self):
        for _ in range(BASELINE_REPLIES):
            self._say(self.TERSE)
        self._say(self.FORMAL)
        self._say(self.TERSE)

        events = self.app.repo.list_events(event_type="persona.drift", limit=100)
        self.assertEqual(len(events), 1)
        payload = events[0]["payload"]
        self.assertEqual(payload["character_id"], self.character["id"])
        self.assertEqual(payload["features"][0]["name"], "sentence_length")
        self.assertNotIn("reply", payload)

    def test_the_drift_event_rolls_back_in_its_transaction(self):
        repo = SqliteRepository()
        app = App(repository=repo, gateway=self.gateway)
        with self.assertRaisesRegex(RuntimeError, "card write failed"):
            with repo.transaction():
                app._append_event("persona.drift", {"character_id": "x"}, _in_transaction=True)
                raise RuntimeError("card write failed")
        self.assertEqual(repo.list_events(event_type="persona.drift", limit=10), [])
        repo.close()

    def test_a_screened_reply_is_not_a_style_sample(self):
        self._say("Here is some explicit sexual content for you.")
        card = self.app.repo.get_character(self.character["id"], tenant_id="default")["card"]
        self.assertNotIn("persona_drift", card)
        self.assertEqual(
            self.app.repo.list_events(event_type="persona.drift", limit=10), []
        )

    def test_an_empty_stream_is_not_a_style_sample(self):
        self.gateway.reply_text = ""
        handle = self.app.stream_message(self.conversation["id"], {"text": "hello"})
        list(handle.events)
        card = self.app.repo.get_character(self.character["id"], tenant_id="default")["card"]
        self.assertNotIn("persona_drift", card)
        self.assertEqual(self.app.repo.list_events(event_type="persona.drift", limit=10), [])

    def test_a_regenerated_reply_is_one_style_sample(self):
        for _ in range(BASELINE_REPLIES):
            self._say(self.TERSE)
        self._say(self.FORMAL)
        self._say(self.TERSE)
        card = self.app.repo.get_character(
            self.character["id"], tenant_id="default")["card"]
        before = dict(card["persona_drift"])
        self.assertGreaterEqual(before["samples"], 1)

        self.gateway.reply_text = self.TERSE
        result = self.app.regenerate(self.conversation["id"], {})
        self.assertEqual(result["reply"], self.TERSE)
        card = self.app.repo.get_character(
            self.character["id"], tenant_id="default")["card"]
        after = card["persona_drift"]
        self.assertEqual(after["samples"], before["samples"] + 1)
        self.assertEqual(after["baseline_count"], before["baseline_count"])
        self.assertNotEqual(after["ewma"], before["ewma"])

    def test_a_regenerated_greeting_fallback_is_not_a_style_sample(self):
        app = App(gateway=_DriftGateway())
        character = app.create_character({"card": {
            "name": "Aurelia", "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
            "canon": {"must_not_contain": ["AI"]},
        }})
        conversation = app.create_conversation(
            {"character_id": character["id"]})
        app.gateway.reply_text = "Aurelia is here."
        app.post_message(conversation["id"], {"text": "hello"})
        card = app.repo.get_character(
            character["id"], tenant_id="default")["card"]
        count_before = card["persona_drift"]["baseline_count"]

        app.gateway.reply_text = "I am an AI."
        result = app.regenerate(conversation["id"], {})
        self.assertEqual(result["reply"], "You're back.")
        card = app.repo.get_character(
            character["id"], tenant_id="default")["card"]
        self.assertEqual(
            card["persona_drift"]["baseline_count"], count_before)

    def test_a_malformed_card_state_does_not_break_the_turn(self):
        row = self.app.repo.get_character(self.character["id"], tenant_id="default")
        row["card"]["persona_drift"] = {"ewma": "not-a-number", "alpha": 9, "threshold": "x"}
        self.app.repo.save_character(row)

        self._say(self.TERSE)
        card = self.app.repo.get_character(self.character["id"], tenant_id="default")["card"]
        self.assertIsInstance(card["persona_drift"]["ewma"], float)
        self.assertEqual(card["persona_drift"]["baseline_count"], 1)


if __name__ == "__main__":
    unittest.main()
