"""#56: every settled model turn leaves one replayable record.

The storage port is covered in ``test_repository``; these tests are the
producer: the exact prompt that was assembled, the reply the user saw, the
selected relics, and the usage of the leaf calls. A turn with no assembled
prompt (a safety reply) writes nothing.
"""

import json
import unittest

from lares.llm import (
    DEFAULT_MAX_HISTORY_CHARS,
    DeterministicGateway,
    OpenAICompatibleGateway,
)
from lares.repository import InMemoryRepository
from lares.tracing import capture_trace, record_prompt, start_turn_trace
from lares.usage import publish_leaf_usage
from tests.test_app import make_app
from tests.test_llm import SPEC


class TurnRecordWriteTests(unittest.TestCase):
    def test_a_chat_turn_records_its_prompt_reply_and_relics(self):
        app, _character, conversation = make_app()
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        result = app.post_message(conversation["id"], {"text": "What do I drink?"})

        record = app.repo.get_turn_record(conversation["id"], result["turn"])
        messages = json.loads(record["prompt_text"])
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(
            messages[-1], {"role": "user", "content": "What do I drink?"}
        )
        self.assertEqual(
            [item["role"] for item in messages[1:-1]], ["user", "assistant"]
        )
        self.assertEqual(record["output_text"], result["reply"])
        self.assertEqual(record["character_id"], _character["id"])
        self.assertEqual(
            [item["memory_id"] for item in record["retrieval"]],
            [memory["id"] for memory in result["memories_used"]],
        )

    def test_the_per_turn_canary_is_redacted_from_the_stored_prompt(self):
        app, _character, conversation = make_app()
        result = app.post_message(conversation["id"], {"text": "hello"})

        record = app.repo.get_turn_record(conversation["id"], result["turn"])
        self.assertTrue(record["redacted"])
        self.assertIn("## System marker\\n[canary]", record["prompt_text"])

    def test_a_streamed_turn_is_recorded_even_with_tracing_off(self):
        for trace_enabled in (True, False):
            with self.subTest(trace_enabled=trace_enabled):
                app, _character, conversation = make_app(
                    trace_enabled=trace_enabled
                )
                handle = app.stream_message(conversation["id"], {"text": "hello"})
                frames = list(handle.events)
                turn = [f for f in frames if f["event"] == "done"][-1][
                    "payload"
                ]["turn"]
                record = app.repo.get_turn_record(conversation["id"], turn)
                self.assertIsNotNone(record)
                self.assertEqual(
                    json.loads(record["prompt_text"])[-1]["content"], "hello"
                )

    def test_regenerate_replaces_the_recorded_output(self):
        app, _character, conversation = make_app()
        first = app.post_message(conversation["id"], {"text": "hello"})
        app.regenerate(conversation["id"], {})
        record = app.repo.get_turn_record(conversation["id"], first["turn"])
        assistant = app.repo.list_messages(conversation["id"])[-1]
        self.assertEqual(record["output_text"], assistant["text"])

    def test_a_turn_with_no_model_prompt_writes_no_record(self):
        app, character, conversation = make_app()
        app._save_turn_record(
            conversation_id=conversation["id"],
            character_id=character["id"],
            user_id="u1",
            turn=1,
            output="fixed reply",
        )
        self.assertIsNone(app.repo.get_turn_record(conversation["id"], 1))


class ReplayCaptureTests(unittest.TestCase):
    def test_a_disabled_trace_still_keeps_the_replay_prompt(self):
        trace = start_turn_trace(
            InMemoryRepository(),
            conversation_id="conv_1",
            turn=1,
            tenant_id="t1",
            enabled=False,
        )
        with capture_trace(trace):
            record_prompt(
                [{"role": "user", "content": "hello"}],
                params={"temperature": 0.2},
                model="m1",
            )
        self.assertEqual(
            trace.replay_prompt, [{"role": "user", "content": "hello"}]
        )
        self.assertEqual(
            trace.replay_params, {"temperature": 0.2, "model": "m1"}
        )
        self.assertIsNone(trace.prompt_hash)
        self.assertIsNone(trace.finish())

    def test_leaf_assembly_publishes_the_request_knobs(self):
        trace = start_turn_trace(
            InMemoryRepository(),
            conversation_id="conv_1",
            turn=1,
            tenant_id="t1",
        )
        gateway = OpenAICompatibleGateway(
            "https://example.test/v1",
            "key",
            "m1",
            temperature=0.2,
            max_tokens=64,
        )
        with capture_trace(trace):
            messages = gateway._messages(SPEC, [], "hello")
        self.assertEqual(trace.replay_prompt, messages)
        self.assertEqual(
            trace.replay_params,
            {
                "temperature": 0.2,
                "max_tokens": 64,
                "model": "m1",
                # The record explains its own assembly: without these a
                # verifier would fill in today's configuration and call an
                # operator's config change drift (#700 CR).
                "budget_tokens": None,
                "max_history_chars": DEFAULT_MAX_HISTORY_CHARS,
            },
        )

    def test_usage_accumulates_across_the_turns_leaf_calls(self):
        trace = start_turn_trace(
            InMemoryRepository(),
            conversation_id="conv_1",
            turn=1,
            tenant_id="t1",
        )
        gateway = DeterministicGateway()
        with capture_trace(trace):
            publish_leaf_usage(
                gateway, "m1", {"prompt_tokens": 3, "completion_tokens": 2}
            )
            publish_leaf_usage(gateway, "m2", {"prompt_tokens": 1})
        self.assertEqual(
            trace.replay_usage,
            {"model": "m2", "calls": 2, "prompt_tokens": 4, "completion_tokens": 2},
        )


if __name__ == "__main__":
    unittest.main()
