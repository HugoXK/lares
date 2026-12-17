import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from lares.config import Config
from lares.errors import ModelTruncated, StreamIncomplete, UpstreamError
from lares.llm import (
    CONTINUE_PROMPT,
    DEFAULT_MAX_HISTORY_CHARS,
    ContinuingGateway,
    DeterministicGateway,
    FallbackGateway,
    OpenAICompatibleGateway,
    RetryingGateway,
    as_messages,
    build_gateway,
    fit_history,
)
from lares.memory import new_memory
from lares.observability import Metrics
from lares.persona import PersonaSpec
from lares.repository import InMemoryRepository
from lares.tracing import capture_trace, record_prompt, start_turn_trace
from lares.usage import leaf_usage

SPEC = PersonaSpec.from_card(
    {
        "name": "Aurelia",
        "description": "An archivist.",
        "personality": "Warm.",
        "system_prompt": "Stay in character.",
        "greeting": "You are back.",
        "canon": ["ledger"],
    }
)
MEMORY = new_memory("fact", "I prefer tea.")
HISTORY = [
    {"role": "user", "text": "I had a rough day."},
    {"role": "assistant", "text": "I kept the ledger for you."},
    {"role": "system", "text": "ignored"},
    {"role": "user", "text": "Thanks."},
]


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class FakeStreamResponse:
    def __init__(self, lines):
        self.data = b"".join(line.encode("utf-8") for line in lines)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        chunk, self.data = self.data[:size], self.data[size:]
        return chunk


class HistoryTests(unittest.TestCase):
    def test_fit_history_keeps_recent_turns_within_budget(self):
        history = [
            {"role": "user", "text": "old " * 50},
            {"role": "assistant", "text": "reply"},
            {"role": "user", "text": "newest"},
        ]
        fitted = fit_history(history, max_chars=60)
        self.assertEqual([item["content"] for item in fitted], ["reply", "newest"])

    def test_fit_history_drops_system_roles(self):
        fitted = fit_history([{"role": "system", "text": "nope"}])
        self.assertEqual(fitted, [])

    def test_as_messages_includes_history_before_user(self):
        messages = as_messages(SPEC, [MEMORY], "hello", HISTORY)
        self.assertEqual(messages[-1], {"role": "user", "content": "hello"})
        self.assertEqual(messages[-2], {"role": "user", "content": "Thanks."})
        self.assertEqual(len(messages), 2 + len(HISTORY) - 1)

    def test_default_history_budget_is_bounded(self):
        self.assertGreater(DEFAULT_MAX_HISTORY_CHARS, 0)


class LLMTests(unittest.TestCase):
    def test_deterministic_gateway_includes_memory(self):
        reply = DeterministicGateway().reply(SPEC, [MEMORY], "hello")
        self.assertIn("tea", reply)
        self.assertEqual(DeterministicGateway.name, "reference")

    def test_deterministic_stream_reconstructs_reply(self):
        gateway = DeterministicGateway()
        reply = gateway.reply(SPEC, [MEMORY], "hello")
        streamed = "".join(gateway.stream_reply(SPEC, [MEMORY], "hello"))
        self.assertEqual(streamed, reply)

    def test_as_messages(self):
        messages = as_messages(SPEC, [MEMORY], "hello")
        self.assertEqual(messages[1], {"role": "user", "content": "hello"})
        self.assertIn("Relevant memories", messages[0]["content"])

    def test_build_gateway_defaults_to_deterministic(self):
        self.assertIsInstance(build_gateway(), DeterministicGateway)

    def test_build_gateway_with_model_config(self):
        config = Config(
            model_base_url="https://example.test/v1",
            model_api_key="key",
            model_name="model",
        )
        gateway = build_gateway(config)
        # The provider gateway is wrapped for retry; the provider is inside.
        self.assertIsInstance(gateway, RetryingGateway)
        self.assertIsInstance(gateway.inner, OpenAICompatibleGateway)
        self.assertEqual(gateway.inner.name, "openai-compatible")
        plain = build_gateway(
            Config(
                model_base_url="https://example.test/v1",
                model_api_key="key",
                model_name="model",
                model_retries=0,
            )
        )
        self.assertEqual(plain.name, "openai-compatible")

    def test_openai_success(self):
        response = FakeResponse({"choices": [{"message": {"content": " hi "}}]})
        with patch("lares.llm.urllib.request.urlopen", return_value=response):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            self.assertEqual(gateway.reply(SPEC, [MEMORY], "hello"), "hi")

    def test_openai_receives_history(self):
        captured = {}

        class CapturingResponse(FakeResponse):
            def __init__(self, request):
                captured.update(json.loads(request.data.decode("utf-8")))
                super().__init__({"choices": [{"message": {"content": "ok"}}]})

        def capture(request, timeout=None):
            return CapturingResponse(request)

        with patch("lares.llm.urllib.request.urlopen", side_effect=capture):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            gateway.reply(SPEC, [MEMORY], "hello", HISTORY)

        roles = [message["role"] for message in captured["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "user"])
        self.assertEqual(captured["messages"][1]["content"], "I had a rough day.")

    def test_openai_stream_yields_deltas(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"You"}}]}\n',
            "\n",
            'data: {"choices":[{"delta":{"content":" are back."}}]}\n',
            "\n",
            "data: [DONE]\n",
            "\n",
        ]
        with patch(
            "lares.llm.urllib.request.urlopen",
            return_value=FakeStreamResponse(lines),
        ):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            deltas = list(gateway.stream_reply(SPEC, [MEMORY], "hello"))

        self.assertEqual("".join(deltas), "You are back.")

    def test_openai_stream_requests_and_publishes_include_usage(self):
        captured = {}
        lines = [
            'data: {"model":"deepseek-chat","choices":[{"delta":{"content":"You"}}]}\n',
            "\n",
            'data: {"model":"deepseek-chat","choices":[],"usage":'
            '{"prompt_tokens":7,"completion_tokens":2,'
            '"prompt_tokens_details":{"cached_tokens":1}}}\n',
            "\n",
            "data: [DONE]\n",
            "\n",
        ]

        class CapturingStreamResponse(FakeStreamResponse):
            def __init__(self, request):
                captured.update(json.loads(request.data.decode("utf-8")))
                super().__init__(lines)

        with patch(
            "lares.llm.urllib.request.urlopen",
            side_effect=lambda request, timeout=None: CapturingStreamResponse(request),
        ):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            with leaf_usage() as observed:
                deltas = list(gateway.stream_reply(SPEC, [MEMORY], "hello"))

        self.assertEqual(captured["stream_options"], {"include_usage": True})
        self.assertEqual("".join(deltas), "You")
        self.assertEqual(observed["model"], "deepseek-chat")
        self.assertEqual(observed["prompt_tokens"], 7)
        self.assertEqual(observed["completion_tokens"], 2)
        self.assertEqual(observed["cached_tokens"], 1)

    def test_openai_stream_can_disable_include_usage(self):
        captured = {}
        lines = [
            'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
            "data: [DONE]\n\n",
        ]

        class CapturingStreamResponse(FakeStreamResponse):
            def __init__(self, request):
                captured.update(json.loads(request.data.decode("utf-8")))
                super().__init__(lines)

        with patch(
            "lares.llm.urllib.request.urlopen",
            side_effect=lambda request, timeout=None: CapturingStreamResponse(request),
        ):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1",
                "key",
                "model",
                stream_include_usage=False,
            )
            self.assertEqual(
                "".join(gateway.stream_reply(SPEC, [MEMORY], "hello")), "ok"
            )

        self.assertNotIn("stream_options", captured)

    def test_stream_falls_back_when_provider_rejects_stream_options(self):
        bodies = []
        lines = [
            'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
        error = urllib.error.HTTPError(
            "https://example.test",
            400,
            "bad request",
            {},
            io.BytesIO(b'unknown field "stream_options"'),
        )
        responses = [error, FakeStreamResponse(lines)]

        def open_url(request, timeout=None):
            bodies.append(json.loads(request.data.decode("utf-8")))
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with patch("lares.llm.urllib.request.urlopen", side_effect=open_url):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            with self.assertLogs("lares.llm", level="WARNING") as captured:
                deltas = list(gateway.stream_reply(SPEC, [MEMORY], "hello"))

        self.assertIn("rejected stream_options.include_usage", captured.output[0])

        self.assertEqual("".join(deltas), "ok")
        self.assertEqual(bodies[0]["stream_options"], {"include_usage": True})
        self.assertNotIn("stream_options", bodies[1])
        self.assertFalse(gateway.stream_include_usage)

    def test_stream_does_not_retry_unrelated_http_errors(self):
        calls = []

        def open_url(request, timeout=None):
            calls.append(1)
            raise urllib.error.HTTPError(
                "https://example.test",
                400,
                "bad request",
                {},
                io.BytesIO(b"invalid model"),
            )

        with patch("lares.llm.urllib.request.urlopen", side_effect=open_url):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            with self.assertRaises(UpstreamError):
                list(gateway.stream_reply(SPEC, [MEMORY], "hello"))

        self.assertEqual(len(calls), 1)

    def test_openai_stream_requires_content(self):
        lines = ['data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n', "data: [DONE]\n\n"]
        with patch(
            "lares.llm.urllib.request.urlopen",
            return_value=FakeStreamResponse(lines),
        ):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            with self.assertRaises(UpstreamError):
                list(gateway.stream_reply(SPEC, [MEMORY], "hello"))

    def test_openai_http_error(self):
        error = urllib.error.HTTPError(
            "https://example.test", 500, "boom", {}, io.BytesIO(b"bad")
        )
        with patch("lares.llm.urllib.request.urlopen", side_effect=error):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            with self.assertRaises(UpstreamError) as context:
                gateway.reply(SPEC, [MEMORY], "hello")
        self.assertEqual(context.exception.status, 502)

    def test_openai_invalid_payload(self):
        response = FakeResponse({"unexpected": True})
        with patch("lares.llm.urllib.request.urlopen", return_value=response):
            gateway = OpenAICompatibleGateway(
                "https://example.test/v1", "key", "model"
            )
            with self.assertRaises(UpstreamError):
                gateway.reply(SPEC, [MEMORY], "hello")

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleGateway("", "key", "model")
        with self.assertRaises(ValueError):
            OpenAICompatibleGateway("https://x", "", "model")


class OutputBudgetTests(unittest.TestCase):
    """A reply that stops early is an error, never a finished turn (#681)."""

    def _gateway(self, **kwargs):
        return OpenAICompatibleGateway(
            "https://example.test/v1", "key", "model", **kwargs
        )

    def _stream(self, lines):
        return patch(
            "lares.llm.urllib.request.urlopen",
            return_value=FakeStreamResponse(lines),
        )

    def test_stream_requires_a_terminator(self):
        lines = ['data: {"choices":[{"delta":{"content":"half"}}]}\n\n']
        with self._stream(lines):
            stream = self._gateway().stream_reply(SPEC, [MEMORY], "hello")
            self.assertEqual(next(stream), "half")
            with self.assertRaises(StreamIncomplete):
                next(stream)

    def test_stream_accepts_finish_reason_without_done(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"fine"}}]}\n\n',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        ]
        with self._stream(lines):
            deltas = list(self._gateway().stream_reply(SPEC, [MEMORY], "hello"))
        self.assertEqual("".join(deltas), "fine")

    def test_stream_reports_a_length_cut(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"half"}}]}\n\n',
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n',
            "data: [DONE]\n\n",
        ]
        with self._stream(lines):
            stream = self._gateway(max_tokens=16).stream_reply(
                SPEC, [MEMORY], "hello"
            )
            self.assertEqual(next(stream), "half")
            with self.assertRaises(ModelTruncated) as context:
                next(stream)
        self.assertEqual(context.exception.code, "model_truncated")
        self.assertEqual(context.exception.extra["max_tokens"], 16)
        self.assertFalse(context.exception.retryable)

    def test_reply_reports_a_length_cut(self):
        response = FakeResponse(
            {
                "choices": [
                    {"message": {"content": "half"}, "finish_reason": "length"}
                ]
            }
        )
        with patch("lares.llm.urllib.request.urlopen", return_value=response):
            with self.assertRaises(ModelTruncated):
                self._gateway().reply(SPEC, [MEMORY], "hello")

    def test_reply_without_finish_reason_still_works(self):
        response = FakeResponse({"choices": [{"message": {"content": "hi"}}]})
        with patch("lares.llm.urllib.request.urlopen", return_value=response):
            self.assertEqual(
                self._gateway().reply(SPEC, [MEMORY], "hello"), "hi"
            )

    def test_the_configured_budget_reaches_both_gateways(self):
        config = Config(
            model_base_url="https://primary.test/v1",
            model_api_key="key",
            model_name="model",
            model_retries=0,
            model_max_tokens=4096,
            model_fallback_base_url="https://secondary.test/v1",
            model_fallback_api_key="key2",
            model_fallback_name="fallback",
        )
        gateway = build_gateway(config)
        self.assertIsInstance(gateway, FallbackGateway)
        self.assertEqual(gateway.primary.max_tokens, 4096)
        self.assertEqual(gateway.secondary.max_tokens, 4096)

    def test_an_explicit_budget_overrides_the_config(self):
        config = Config(
            model_base_url="https://example.test/v1",
            model_api_key="key",
            model_name="model",
            model_retries=0,
            model_max_tokens=4096,
        )
        self.assertEqual(build_gateway(config, max_tokens=64).max_tokens, 64)

    def test_an_impossible_budget_is_refused(self):
        for value in (0, -1, 131073):
            with self.assertRaises(ValueError):
                self._gateway(max_tokens=value)

    def test_a_deterministic_cut_is_not_retried(self):
        class Truncating:
            name = "truncating"
            attempts = 1

            def __init__(self):
                self.calls = 0

            def reply(self, spec, memories, user_text, history=()):
                self.calls += 1
                raise ModelTruncated("cut")

            def stream_reply(self, spec, memories, user_text, history=()):
                self.calls += 1
                raise ModelTruncated("cut")
                yield  # pragma: no cover

        inner = Truncating()
        gateway = RetryingGateway(
            inner, retries=3, backoff=0.0, sleep=lambda _s: None
        )
        with self.assertRaises(ModelTruncated):
            gateway.reply(SPEC, [MEMORY], "hello")
        self.assertEqual(inner.calls, 1)


class FlakyGateway:
    """Fails the first ``failures`` calls, then succeeds."""

    name = "flaky"

    def __init__(self, failures=0, marker="ok", fail_after_first_delta=False):
        self.failures = failures
        self.calls = 0
        self.marker = marker
        self.fail_after_first_delta = fail_after_first_delta

    def _maybe_raise(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise UpstreamError("flaky failure")

    def reply(self, spec, memories, user_text, history=()):
        self._maybe_raise()
        return self.marker

    def stream_reply(self, spec, memories, user_text, history=()):
        self._maybe_raise()
        yield self.marker + "-0"
        if self.fail_after_first_delta:
            raise UpstreamError("mid-stream failure")
        yield self.marker + "-1"


class ProviderRequirementTests(unittest.TestCase):
    """A production deploy cannot silently answer with the demo (#681)."""

    def test_the_default_is_the_local_demo(self):
        gateway = build_gateway(Config(model_retries=0))
        self.assertIsInstance(gateway, DeterministicGateway)

    def test_required_without_a_provider_refuses_to_build(self):
        config = Config(model_required=True, model_retries=0)
        with self.assertRaises(ValueError) as context:
            build_gateway(config)
        self.assertIn("LARES_MODEL_REQUIRED", str(context.exception))

    def test_required_allows_a_configured_provider(self):
        config = Config(
            model_required=True,
            model_base_url="https://provider.test/v1",
            model_api_key="key",
            model_retries=0,
        )
        self.assertIsInstance(build_gateway(config), OpenAICompatibleGateway)

    def test_replay_fixtures_are_a_provider(self):
        config = Config(
            model_required=True,
            model_retries=0,
            fixture_mode="replay",
            fixture_dir="tests/fixtures/chat",
        )
        gateway = build_gateway(config)
        self.assertNotIsInstance(gateway, DeterministicGateway)
        if isinstance(gateway, RetryingGateway):
            self.assertNotIsInstance(gateway.inner, DeterministicGateway)

    def test_a_half_configured_provider_is_refused(self):
        with self.assertRaises(ValueError) as context:
            build_gateway(
                Config(model_base_url="https://provider.test/v1")
            )
        self.assertIn("must be set together", str(context.exception))

    def test_a_half_configured_fallback_is_refused(self):
        config = Config(
            model_base_url="https://provider.test/v1",
            model_api_key="key",
            model_fallback_base_url="https://secondary.test/v1",
        )
        with self.assertRaises(ValueError) as context:
            build_gateway(config)
        self.assertIn("FALLBACK", str(context.exception))


class ContinuationTests(unittest.TestCase):
    """A bounded second call finishes a cut reply instead of shipping it."""

    class TruncatingOnce:
        name = "truncating"

        def __init__(self):
            self.calls = []

        def reply(self, spec, memories, user_text, history=()):
            self.calls.append((user_text, list(history)))
            if len(self.calls) == 1:
                raise ModelTruncated("cut", extra={"partial": "half"})
            return " rest"

        def stream_reply(self, spec, memories, user_text, history=()):
            self.calls.append((user_text, list(history)))
            if len(self.calls) == 1:
                yield "half"
                raise ModelTruncated("cut")
            yield " rest"

    def test_a_cut_reply_is_finished_by_one_more_call(self):
        inner = self.TruncatingOnce()
        gateway = ContinuingGateway(inner, continuations=1)
        self.assertEqual(gateway.reply(SPEC, [MEMORY], "hello"), "half rest")
        self.assertEqual(inner.calls[1][0], CONTINUE_PROMPT)
        roles = [item["role"] for item in inner.calls[1][1]]
        self.assertEqual(roles, ["user", "assistant"])
        self.assertEqual(inner.calls[1][1][0]["text"], "hello")
        self.assertEqual(inner.calls[1][1][1]["text"], "half")

    def test_a_cut_stream_is_finished_without_duplicating_the_prefix(self):
        inner = self.TruncatingOnce()
        gateway = ContinuingGateway(inner, continuations=1)
        deltas = list(gateway.stream_reply(SPEC, [MEMORY], "hello"))
        self.assertEqual(deltas, ["half", " rest"])

    def test_zero_continuations_keeps_the_honest_failure(self):
        gateway = ContinuingGateway(self.TruncatingOnce(), continuations=0)
        with self.assertRaises(ModelTruncated) as context:
            gateway.reply(SPEC, [MEMORY], "hello")
        self.assertEqual(context.exception.extra["partial"], "half")

    def test_an_exhausted_budget_reports_the_whole_partial(self):
        # Distinct segments, so accumulation is distinguishable from a
        # duplicated prefix: "abc" can only come from appending three calls.
        class AlwaysCut:
            name = "always"

            def __init__(self):
                self.segments = ["a", "b", "c"]
                self.calls = []

            def reply(self, spec, memories, user_text, history=()):
                self.calls.append((user_text, list(history)))
                segment = self.segments[len(self.calls) - 1]
                raise ModelTruncated("cut", extra={"partial": segment})

            def stream_reply(self, spec, memories, user_text, history=()):
                self.calls.append((user_text, list(history)))
                yield self.segments[len(self.calls) - 1]
                raise ModelTruncated("cut")

        inner = AlwaysCut()
        gateway = ContinuingGateway(inner, continuations=2)
        with self.assertRaises(ModelTruncated) as context:
            gateway.reply(SPEC, [MEMORY], "hello")
        self.assertEqual(context.exception.extra["partial"], "abc")
        self.assertEqual([len(history) for _text, history in inner.calls], [0, 2, 4])
        self.assertEqual(
            [item["text"] for item in inner.calls[1][1]], ["hello", "a"]
        )
        self.assertEqual(
            [item["text"] for item in inner.calls[2][1]],
            ["hello", "a", CONTINUE_PROMPT, "b"],
        )
        streamed = AlwaysCut()
        gateway = ContinuingGateway(streamed, continuations=2)
        with self.assertRaises(ModelTruncated) as streamed_error:
            list(gateway.stream_reply(SPEC, [MEMORY], "hello"))
        self.assertEqual(streamed_error.exception.extra["partial"], "abc")

    def test_a_continued_turn_keeps_the_turn_prompt_for_replay(self):
        class RecordingCut:
            """A leaf that publishes its prompt, the way a real one does."""

            name = "recording"
            model = "cut-model"

            def __init__(self):
                self.calls = 0

            def reply(self, spec, memories, user_text, history=()):
                record_prompt(
                    [{"role": "user", "content": user_text}], model=self.model
                )
                self.calls += 1
                if self.calls == 1:
                    raise ModelTruncated("cut", extra={"partial": "half "})
                return "finished."

        trace = start_turn_trace(
            InMemoryRepository(),
            conversation_id="conv_1",
            turn=1,
            tenant_id="t1",
            enabled=False,
        )
        gateway = ContinuingGateway(RecordingCut(), continuations=1)
        with capture_trace(trace):
            reply = gateway.reply(SPEC, [MEMORY], "hello")
        self.assertEqual(reply, "half finished.")
        # The durable record describes the turn, not the helper call: replay
        # re-asking "Continue the previous reply…" would explain nothing.
        self.assertEqual(
            trace.replay_prompt, [{"role": "user", "content": "hello"}]
        )
        self.assertEqual(trace.replay_params.get("model"), "cut-model")

    def test_the_wrapper_forwards_the_leaf_model_and_its_metrics(self):
        class Leaf:
            name = "leaf"
            model = "leaf-model"

            def __init__(self):
                self.metrics = None

            def attach_metrics(self, metrics):
                self.metrics = metrics

        inner = Leaf()
        gateway = ContinuingGateway(inner, continuations=1)
        self.assertEqual(gateway.model, "leaf-model")
        metrics = Metrics()
        gateway.attach_metrics(metrics)
        self.assertIs(inner.metrics, metrics)

    def test_an_empty_cut_is_not_continued(self):
        class EmptyCut:
            name = "empty"

            def reply(self, spec, memories, user_text, history=()):
                raise ModelTruncated("cut", extra={"partial": ""})

            def stream_reply(self, spec, memories, user_text, history=()):
                raise ModelTruncated("cut")
                yield  # pragma: no cover

        gateway = ContinuingGateway(EmptyCut(), continuations=2)
        with self.assertRaises(ModelTruncated):
            gateway.reply(SPEC, [MEMORY], "hello")

    def test_the_configured_continuations_reach_the_gateway(self):
        config = Config(
            model_base_url="https://provider.test/v1",
            model_api_key="key",
            model_retries=0,
            model_continuations=2,
        )
        gateway = build_gateway(config)
        self.assertIsInstance(gateway, ContinuingGateway)
        self.assertEqual(gateway.continuations, 2)

    def test_a_continuation_survives_the_context_budget(self):
        # The re-ask carries the partial as the last history turn. Under a
        # budget that turn used to be auctioned away, so the model read
        # "continue from where you stopped" with nothing to continue, restarted,
        # and the caller got partial + a whole new answer - worse than the
        # truncation it replaced (CR at a82b17dd).
        partial = "half of a long answer " * 150
        history = [
            {"role": "user", "text": "question"},
            {"role": "assistant", "text": partial},
        ]
        gateway = OpenAICompatibleGateway(
            "https://provider.invalid/v1", "key", "model", budget_tokens=300
        )
        messages = gateway._messages(SPEC, [MEMORY], CONTINUE_PROMPT, history)
        self.assertEqual(messages[-1]["content"], CONTINUE_PROMPT)
        self.assertTrue(
            any(partial.strip() in message["content"] for message in messages),
            [message["role"] for message in messages],
        )
        # Without a budget the same history already kept the partial, so the
        # budgeted path is the only one that could regress here.
        plain = OpenAICompatibleGateway("https://provider.invalid/v1", "key", "model")
        self.assertTrue(
            any(
                partial.strip() in message["content"]
                for message in plain._messages(
                    SPEC, [MEMORY], CONTINUE_PROMPT, history
                )
            )
        )


class ResilienceTests(unittest.TestCase):
    def _spec_memories(self):
        return SPEC, [MEMORY]

    def test_retry_succeeds_after_transient_failures(self):
        sleeps = []
        inner = FlakyGateway(failures=2)
        gateway = RetryingGateway(inner, retries=3, backoff=0.1, sleep=sleeps.append)

        reply = gateway.reply(*self._spec_memories(), "hello")
        self.assertEqual(reply, "ok")
        self.assertEqual(inner.calls, 3)
        self.assertEqual(sleeps, [0.1, 0.2])

    def test_retry_exhausts_and_raises(self):
        inner = FlakyGateway(failures=10)
        gateway = RetryingGateway(inner, retries=2, backoff=0.0, sleep=lambda _s: None)

        with self.assertRaises(UpstreamError):
            gateway.reply(*self._spec_memories(), "hello")
        self.assertEqual(inner.calls, 3)  # 1 attempt + 2 retries

    def test_retry_stream_before_first_delta(self):
        inner = FlakyGateway(failures=2)
        gateway = RetryingGateway(inner, retries=3, backoff=0.0, sleep=lambda _s: None)

        deltas = list(gateway.stream_reply(*self._spec_memories(), "hello"))
        self.assertEqual("".join(deltas), "ok-0ok-1")
        self.assertEqual(inner.calls, 3)

    def test_retry_stream_does_not_duplicate_after_first_delta(self):
        inner = FlakyGateway(fail_after_first_delta=True)
        gateway = RetryingGateway(inner, retries=3, backoff=0.0, sleep=lambda _s: None)

        with self.assertRaises(UpstreamError):
            list(gateway.stream_reply(*self._spec_memories(), "hello"))
        self.assertEqual(inner.calls, 1)  # mid-stream failures are not retried

    def test_fallback_uses_secondary_on_failure(self):
        primary = FlakyGateway(failures=10)
        secondary = FlakyGateway(marker="rescued")
        gateway = FallbackGateway(primary, secondary)

        self.assertEqual(gateway.reply(*self._spec_memories(), "hello"), "rescued")
        deltas = list(gateway.stream_reply(*self._spec_memories(), "hello"))
        self.assertEqual("".join(deltas), "rescued-0rescued-1")

    def test_fallback_prefers_primary_when_healthy(self):
        primary = FlakyGateway(marker="primary")
        secondary = FlakyGateway(marker="secondary")
        gateway = FallbackGateway(primary, secondary)

        self.assertEqual(gateway.reply(*self._spec_memories(), "hello"), "primary")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(secondary.calls, 0)

    def test_build_gateway_composes_retry_and_fallback(self):
        config = Config(
            model_base_url="https://primary.test/v1",
            model_api_key="key",
            model_name="model",
            model_retries=2,
            model_fallback_base_url="https://secondary.test/v1",
            model_fallback_api_key="key2",
            model_fallback_name="fallback-model",
        )
        gateway = build_gateway(config)
        self.assertIsInstance(gateway, FallbackGateway)
        self.assertIsInstance(gateway.primary, RetryingGateway)
        self.assertIn("retry(", gateway.primary.name)

    def test_retry_records_failures_and_retries(self):
        metrics = Metrics()
        inner = FlakyGateway(failures=2)
        gateway = RetryingGateway(
            inner,
            retries=3,
            backoff=0.0,
            sleep=lambda _s: None,
            metrics=metrics,
        )
        gateway.reply(*self._spec_memories(), "hello")
        rendered = metrics.render()
        self.assertIn("lares_model_failures_total 2", rendered)
        self.assertIn("lares_model_retries_total 2", rendered)

    def test_exhausted_retries_record_every_failure(self):
        metrics = Metrics()
        gateway = RetryingGateway(
            FlakyGateway(failures=10),
            retries=2,
            backoff=0.0,
            sleep=lambda _s: None,
            metrics=metrics,
        )
        with self.assertRaises(UpstreamError):
            gateway.reply(*self._spec_memories(), "hello")
        self.assertIn("lares_model_failures_total 3", metrics.render())

    def test_fallback_counts_failover_and_propagates_metrics(self):
        metrics = Metrics()
        primary = FlakyGateway(failures=10)
        secondary = FlakyGateway(marker="rescued")
        gateway = FallbackGateway(primary, secondary)
        gateway.attach_metrics(metrics)
        retry = RetryingGateway(
            FlakyGateway(failures=10), retries=1, sleep=lambda _s: None
        )
        gateway.primary = retry
        gateway.attach_metrics(metrics)

        self.assertEqual(
            gateway.reply(*self._spec_memories(), "hello"), "rescued"
        )
        rendered = metrics.render()
        self.assertIn("lares_model_fallback_total 1", rendered)
        self.assertIn("lares_model_failures_total 2", rendered)

    def test_fallback_streams_secondary_after_empty_primary(self):
        primary = FlakyGateway(marker="primary", fail_after_first_delta=False)
        primary.reply = lambda *args, **kwargs: ""
        primary.stream_reply = lambda *args, **kwargs: iter(())
        secondary = FlakyGateway(marker="rescued")
        gateway = FallbackGateway(primary, secondary)

        deltas = list(gateway.stream_reply(*self._spec_memories(), "hello"))
        self.assertEqual("".join(deltas), "rescued-0rescued-1")

    def test_fallback_counts_one_handoff_per_stream(self):
        metrics = Metrics()
        primary = FlakyGateway(failures=10)
        secondary = FlakyGateway(marker="rescued")
        gateway = FallbackGateway(primary, secondary, metrics=metrics)

        deltas = list(gateway.stream_reply(*self._spec_memories(), "hello"))
        self.assertEqual("".join(deltas), "rescued-0rescued-1")
        self.assertIn("lares_model_fallback_total 1", metrics.render())


if __name__ == "__main__":
    unittest.main()
