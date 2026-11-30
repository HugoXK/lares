import json
import os
import unittest
from unittest.mock import patch

from lares.config import Config
from lares.errors import UpstreamError
from lares.llm import (
    DeterministicGateway,
    FallbackGateway,
    OpenAICompatibleGateway,
    RetryingGateway,
    build_gateway,
)
from lares.memory import new_memory
from lares.persona import PersonaSpec
from lares.repository import InMemoryRepository
from lares.service import App
from lares.usage import (
    PRICE_BOOK_VERSION,
    ModelPrice,
    ObservedGateway,
    PriceBook,
    UsageRecorder,
    attempt_context,
    cost_micros,
    estimate_tokens,
    publish_leaf_usage,
    usage_context,
)

SPEC = PersonaSpec.from_card({"name": "Aurelia", "system_prompt": "Stay in character."})
MEMORY = new_memory("fact", "I prefer tea.")


class PriceBookTests(unittest.TestCase):
    def test_known_model_prices_are_integer_micros(self):
        version, price = PriceBook().price("deepseek-chat")
        self.assertEqual(version, PRICE_BOOK_VERSION)
        self.assertEqual(price.input_per_mtok, 270_000)
        self.assertEqual(
            cost_micros(1_000_000, 1_000_000, price, cached_tokens=0),
            1_370_000,
        )

    def test_cached_tokens_use_the_cached_rate(self):
        _, price = PriceBook().price("deepseek-chat")
        full = cost_micros(1_000_000, 0, price)
        cached = cost_micros(1_000_000, 0, price, cached_tokens=1_000_000)
        self.assertEqual(full, 270_000)
        self.assertEqual(cached, 27_000)
        self.assertLess(cached, full)

    def test_unknown_model_is_zero_priced_but_present(self):
        version, price = PriceBook().price("local/unknown-model")
        self.assertEqual(version, PRICE_BOOK_VERSION)
        self.assertEqual(price, ModelPrice(0, 0, 0))

    def test_routed_name_falls_back_to_the_tail(self):
        _, price = PriceBook().price("deepseek/deepseek-chat")
        self.assertEqual(price.input_per_mtok, 270_000)

    def test_estimate_is_character_based_and_bounded(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcde"), 2)


class RecordingGateway:
    name = "recording"
    provider = "recording"

    def __init__(self, model="deepseek-chat", failures=0):
        self.model = model
        self.failures = failures
        self.calls = 0
        self.last_usage = None
        self.last_model = model

    def reply(self, spec, memories, user_text, history=()):
        self.calls += 1
        if self.calls <= self.failures:
            raise UpstreamError("transient failure")
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cached_tokens": 40,
            "reasoning_tokens": 0,
            "model": self.model,
        }
        # A leaf publishes the usage of this call to the caller's context sink;
        # the instance fields are only a convenience mirror.
        publish_leaf_usage(self, self.model, usage)
        return "answer"


class UsageRecorderTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.recorder = UsageRecorder(self.repo, clock=lambda: 100.0)

    def test_attempt_rows_keep_tenant_and_turn_context(self):
        with usage_context(
            tenant_id="tenant-a",
            user_id="u1",
            character_id="c1",
            conversation_id="conv-1",
            turn_id="7",
        ):
            with attempt_context(2):
                record = self.recorder.record_attempt(
                    provider="openai-compatible",
                    model="deepseek-chat",
                    prompt_tokens=1_000,
                    completion_tokens=10,
                )
        self.assertIsNotNone(record)
        self.assertEqual(record["tenant_id"], "tenant-a")
        self.assertEqual(record["user_id"], "u1")
        self.assertEqual(record["conversation_id"], "conv-1")
        self.assertEqual(record["turn_id"], "7")
        self.assertEqual(record["attempt"], 2)
        self.assertEqual(record["price_version"], PRICE_BOOK_VERSION)
        self.assertEqual(record["cost_micros"], 281)

    def test_error_attempt_is_recorded_at_zero_cost(self):
        record = self.recorder.record_attempt(
            provider="openai-compatible",
            model="deepseek-chat",
            status="error",
            error_class="UpstreamError",
            prompt_tokens=1_000,
        )
        self.assertEqual(record["cost_micros"], 0)
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["error_class"], "UpstreamError")

    def test_ledger_failure_does_not_break_the_turn(self):
        class BrokenRepository:
            def append_usage_record(self, record):
                raise RuntimeError("database down")

        recorder = UsageRecorder(BrokenRepository())
        with self.assertLogs("lares.usage", level="INFO") as captured:
            self.assertIsNone(
                recorder.record_attempt(provider="p", model="m", prompt_tokens=1)
            )
        self.assertIn("usage ledger write failed", captured.output[0])


class AttemptObservationTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.recorder = UsageRecorder(self.repo, clock=lambda: 100.0)

    def _rows(self):
        return self.repo.list_usage_records(limit=100)

    def test_retry_records_every_attempt_and_bills_only_success(self):
        leaf = RecordingGateway(failures=2)
        gateway = RetryingGateway(
            ObservedGateway(leaf, self.recorder),
            retries=2,
            backoff=0.0,
            sleep=lambda _: None,
        )
        with usage_context(tenant_id="t", user_id="u", conversation_id="c", turn_id="1"):
            self.assertEqual(gateway.reply(SPEC, [MEMORY], "hello"), "answer")

        rows = sorted(self._rows(), key=lambda row: row["attempt"])
        self.assertEqual([row["attempt"] for row in rows], [1, 2, 3])
        self.assertEqual([row["status"] for row in rows], ["error", "error", "ok"])
        self.assertEqual([row["cost_micros"] for row in rows], [0, 0, 41])
        self.assertTrue(all(row["model"] == "deepseek-chat" for row in rows))
        self.assertTrue(all(row["user_id"] == "u" for row in rows))
        self.assertEqual([row["estimated"] for row in rows], [1, 1, 0])

    def test_fallback_prices_the_model_that_answered(self):
        primary = RecordingGateway(model="primary-model", failures=99)
        secondary = RecordingGateway(model="deepseek-chat")
        gateway = FallbackGateway(
            ObservedGateway(primary, self.recorder),
            ObservedGateway(secondary, self.recorder),
        )
        with usage_context(tenant_id="t", conversation_id="c"):
            self.assertEqual(gateway.reply(SPEC, [], "hello"), "answer")

        rows = sorted(self._rows(), key=lambda row: row["attempt"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["status"], "error")
        self.assertEqual(rows[0]["model"], "primary-model")
        self.assertEqual(rows[1]["status"], "ok")
        self.assertEqual(rows[1]["model"], "deepseek-chat")
        self.assertEqual(rows[1]["attempt"], 2)
        self.assertEqual(sum(row["cost_micros"] for row in rows), 41)

    def test_stream_records_one_estimated_row(self):
        class StreamGateway(RecordingGateway):
            def stream_reply(self, spec, memories, user_text, history=()):
                yield "one "
                yield "two"

        gateway = ObservedGateway(StreamGateway(), self.recorder)
        with usage_context(tenant_id="t", conversation_id="c"):
            self.assertEqual(
                "".join(gateway.stream_reply(SPEC, [], "hello")), "one two"
            )
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[0]["estimated"], 1)
        self.assertGreater(rows[0]["completion_tokens"], 0)

    def test_stream_disconnect_bills_only_the_delivered_lower_bound(self):
        class TrickleGateway(RecordingGateway):
            def stream_reply(self, spec, memories, user_text, history=()):
                yield "one "
                yield "two "
                yield "three"

        gateway = ObservedGateway(TrickleGateway(), self.recorder)
        with usage_context(tenant_id="t", conversation_id="c"):
            stream = gateway.stream_reply(SPEC, [], "hello")
            self.assertEqual(next(stream), "one ")
            stream.close()

        rows = self._rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["estimated"], 1)
        self.assertEqual(row["error_class"], "client_disconnect")
        self.assertEqual(row["completion_tokens"], estimate_tokens("one "))
        self.assertLess(
            row["completion_tokens"], estimate_tokens("one two three")
        )

    def test_build_gateway_observes_the_leaf(self):
        recorder = UsageRecorder(self.repo)
        gateway = build_gateway(
            Config(model_retries=0, usage_ledger=True),
            usage_recorder=recorder,
        )
        self.assertIsInstance(gateway, ObservedGateway)
        with usage_context(tenant_id="t", conversation_id="c"):
            gateway.reply(SPEC, [], "hello")
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["provider"], "reference")
        self.assertEqual(rows[0]["status"], "ok")

    def test_default_build_gateway_does_not_meter(self):
        gateway = build_gateway(Config(model_retries=0))
        self.assertIsInstance(gateway, DeterministicGateway)
        self.assertEqual(self._rows(), [])


class StreamCostParityTests(unittest.TestCase):
    def test_include_usage_stream_and_non_stream_cost_match(self):
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 40},
        }

        class JsonResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, size=-1):
                return json.dumps(
                    {
                        "model": "deepseek-chat",
                        "choices": [{"message": {"content": "answer"}}],
                        "usage": usage,
                    }
                ).encode("utf-8")

        stream_lines = [
            'data: {"model":"deepseek-chat","choices":'
            '[{"delta":{"content":"answer"}}]}\n\n',
            'data: {"model":"deepseek-chat","choices":[],"usage":'
            + json.dumps(usage)
            + "}\n\n",
            "data: [DONE]\n\n",
        ]

        class StreamResponse:
            def __init__(self):
                self.data = "".join(stream_lines).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, size=-1):
                chunk, self.data = self.data[:size], self.data[size:]
                return chunk

        rows = []
        for response, streamed in (
            (JsonResponse(), False),
            (StreamResponse(), True),
        ):
            repo = InMemoryRepository()
            recorder = UsageRecorder(repo, clock=lambda: 100.0)
            gateway = ObservedGateway(
                OpenAICompatibleGateway(
                    "https://example.test/v1", "key", "deepseek-chat"
                ),
                recorder,
            )
            with patch(
                "lares.llm.urllib.request.urlopen", return_value=response
            ):
                with usage_context(tenant_id="t", conversation_id="c"):
                    if streamed:
                        "".join(gateway.stream_reply(SPEC, [], "hello"))
                    else:
                        gateway.reply(SPEC, [], "hello")
            ledger = repo.list_usage_records(tenant_id="t")
            self.assertEqual(len(ledger), 1)
            rows.append(ledger[0])

        non_stream, stream = rows
        self.assertEqual(stream["cost_micros"], non_stream["cost_micros"])
        self.assertEqual(stream["prompt_tokens"], non_stream["prompt_tokens"])
        self.assertEqual(
            stream["completion_tokens"], non_stream["completion_tokens"]
        )
        self.assertEqual(stream["cached_tokens"], non_stream["cached_tokens"])
        self.assertEqual(stream["estimated"], 0)
        self.assertEqual(stream["model"], "deepseek-chat")


class StreamDisconnectServiceTests(unittest.TestCase):
    def test_closing_the_handle_bills_the_partial_turn(self):
        class Streamer:
            name = "streamer"

            def stream_reply(self, spec, memories, user_text, history=()):
                yield "one "
                yield "two "
                yield "three"

        repo = InMemoryRepository()
        recorder = UsageRecorder(repo, clock=lambda: 100.0)
        app = App(
            repository=repo,
            gateway=ObservedGateway(Streamer(), recorder),
            clock=lambda: 100.0,
        )
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "keeper"}
        )

        handle = app.stream_message(conversation["id"], {"text": "hello"})
        self.assertEqual(next(handle.events)["text"], "one ")
        handle.events.close()

        rows = repo.list_usage_records(tenant_id="default")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[0]["estimated"], 1)
        self.assertEqual(rows[0]["error_class"], "client_disconnect")
        self.assertEqual(rows[0]["completion_tokens"], estimate_tokens("one "))
        self.assertEqual(rows[0]["conversation_id"], conversation["id"])
        self.assertEqual(rows[0]["turn_id"], "1")
        self.assertEqual(rows[0]["user_id"], "keeper")
        self.assertEqual(rows[0]["character_id"], character["id"])


class UsageConfigTests(unittest.TestCase):
    def test_ledger_is_opt_in(self):
        self.assertFalse(Config().usage_ledger)

    def test_env_flag_enables_the_ledger(self):
        with patch.dict(os.environ, {"LARES_USAGE_LEDGER": "1"}):
            self.assertTrue(Config.from_env().usage_ledger)

    def test_build_app_records_a_real_chat_turn(self):
        from lares.factory import build_app

        app = build_app(
            Config(
                database_url="memory",
                usage_ledger=True,
                model_retries=0,
            )
        )
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "Stay in character.",
                "greeting": "You're back.",
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        rows = app.repo.list_usage_records(conversation_id=conversation["id"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["user_id"], "u1")
        self.assertEqual(rows[0]["character_id"], character["id"])
        self.assertEqual(rows[0]["turn_id"], "1")
        self.assertEqual(rows[0]["provider"], "reference")
        self.assertEqual(rows[0]["attempt"], 1)
        self.assertEqual(rows[0]["estimated"], 1)
        self.assertGreater(rows[0]["prompt_tokens"], 0)

        rendered = app.metrics.render()
        self.assertIn("lares_tokens_total", rendered)
        self.assertIn("lares_cost_micros_total", rendered)
        self.assertIn("lares_usage_estimated_total", rendered)


if __name__ == "__main__":
    unittest.main()
