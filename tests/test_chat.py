import unittest
from types import SimpleNamespace

from test_app import make_app

from lares.companionbench import _contradiction_rate
from lares.errors import ApiError
from lares.service import App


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

    def test_stream_done_payload_carries_grounding(self):
        _, events = self._frames(self.conversation["id"], "I prefer tea.")
        done = events[-1]["payload"]
        self.assertIn("citations", done)
        self.assertIn("grounding", done)
        self.assertIn(
            done["grounding"]["status"],
            {"no_claims", "unsupported"},
        )
        self.assertEqual(done["citations"], [])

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
        self.assertIn("crisis line", events[-1]["payload"]["reply"])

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

    def test_stream_records_time_to_first_token(self):
        self._frames(self.conversation["id"], "I prefer tea.")
        rendered = self.app.metrics.render()
        self.assertIn('lares_stream_ttft_seconds{engine="spy"}_count 1', rendered)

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


if __name__ == "__main__":
    unittest.main()
