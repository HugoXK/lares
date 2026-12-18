"""P49: OpenAI-compatible ``POST /v1/chat/completions``.

The compatibility endpoint is a façade, not a second chat implementation:
persona, retrieval, history, safety, citations and finalisation must all come
from the same turn path as ``POST /v1/conversations/{id}/messages``. These
tests pin that contract, the OpenAI wire shape, and the typed error surface.
"""

import http.client
import importlib.util
import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from lares.app import ApiError, App
from lares.auth import reset_principal, set_principal
from lares.config import Config
from lares.errors import LaresError
from lares.factory import build_app
from lares.llm import DeterministicGateway
from lares.server import LaresServer
from lares.service import SUPPORT_REPLY
from lares.tracing import turn_key

ROOT = Path(__file__).resolve().parents[1]


def create_character(app, name="Aurelia"):
    return app.create_character(
        {
            "name": name,
            "description": "A quiet archivist who keeps the household's stories.",
            "personality": "Warm, observant, a little wry.",
            "system_prompt": "You are Aurelia. Stay in character.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the household ledger."],
        }
    )


def openai_body(conversation_id, text="What do I drink in the evening?", **overrides):
    body = {
        "model": "companion",
        "messages": [{"role": "user", "content": text}],
        "metadata": {"conversation_id": conversation_id},
    }
    body.update(overrides)
    return body


class RecordingGateway:
    """Records the exact assembly inputs the gateway is handed."""

    name = "recording"
    provider = "reference"

    def __init__(self):
        self.inner = DeterministicGateway()
        self.calls = []

    def _record(self, spec, memories, user_text, history):
        self.calls.append(
            (
                spec.identity["name"],
                spec.voice["system_prompt"],
                tuple(memory.text for memory in memories),
                user_text,
                tuple(item["text"] for item in history),
            )
        )

    def reply(self, spec, memories, user_text, history=()):
        self._record(spec, memories, user_text, history)
        return self.inner.reply(spec, memories, user_text, history=history)

    def stream_reply(self, spec, memories, user_text, history=()):
        self._record(spec, memories, user_text, history)
        return self.inner.stream_reply(spec, memories, user_text, history=history)


class SlowStreamGateway:
    """Streams a fixed list slowly, so a disconnect can be observed."""

    name = "slow"
    provider = "reference"

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False
        self.pulled = 0

    def reply(self, spec, memories, user_text, history=()):
        return "".join(self.chunks)

    def stream_reply(self, spec, memories, user_text, history=()):
        try:
            for chunk in self.chunks:
                self.pulled += 1
                time.sleep(0.005)
                yield chunk
        finally:
            self.closed = True


class FailingStreamGateway:
    """Yields some text, then fails the way a provider stream fails."""

    name = "failing"
    provider = "reference"

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False

    def reply(self, spec, memories, user_text, history=()):
        return "".join(self.chunks)

    def stream_reply(self, spec, memories, user_text, history=()):
        try:
            for chunk in self.chunks:
                yield chunk
            raise ApiError(502, "model_error", "provider stream failed")
        finally:
            self.closed = True


class BlockedOutputGateway:
    name = "blocked"
    provider = "reference"

    def reply(self, spec, memories, user_text, history=()):
        return "explicit sexual roleplay"

    def stream_reply(self, spec, memories, user_text, history=()):
        yield "explicit sexual roleplay"


class LeakyCanaryStreamGateway:
    """Streams the per-turn canary marker into the reply."""

    name = "leaky"
    provider = "reference"

    def reply(self, spec, memories, user_text, history=()):
        return "leaked " + str(spec.canary)

    def stream_reply(self, spec, memories, user_text, history=()):
        yield "leaked "
        yield str(spec.canary)


class CompatDispatchTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.character = create_character(self.app)
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.openai_models["companion"] = self.character["id"]

    def _dispatch(self, body):
        return self.app.dispatch("POST", "/v1/chat/completions", body)

    def test_completion_response_shape_and_lares_block(self):
        status, payload = self._dispatch(openai_body(self.conversation["id"]))

        self.assertEqual(status, 200)
        self.assertEqual(payload["object"], "chat.completion")
        self.assertTrue(payload["id"].startswith("chatcmpl-"))
        self.assertEqual(payload["model"], "companion")
        self.assertIsInstance(payload["created"], int)

        choice = payload["choices"][0]
        self.assertEqual(choice["index"], 0)
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertIsInstance(choice["message"]["content"], str)
        self.assertEqual(choice["finish_reason"], "stop")

        usage = payload["usage"]
        self.assertEqual(
            set(usage),
            {"prompt_tokens", "completion_tokens", "total_tokens", "estimated"},
        )
        self.assertEqual(
            usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"]
        )
        self.assertGreater(usage["prompt_tokens"], 0)
        self.assertGreater(usage["completion_tokens"], 0)
        self.assertTrue(usage["estimated"])

        lares = payload["lares"]
        self.assertEqual(set(lares), {"turn_id", "citations", "usage"})
        self.assertEqual(lares["turn_id"], turn_key(self.conversation["id"], 1))
        self.assertEqual(lares["usage"], usage)
        self.assertNotIn("reply", payload)
        self.assertNotIn("turn", payload)
        self.assertEqual(
            len(self.app.repo.list_messages(self.conversation["id"])), 2
        )

    def test_native_and_compat_citations_match(self):
        seed = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.assertTrue(seed["memory_written"])
        native_conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        compat_conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        question = "What do you know about my evening drink?"
        with mock.patch.object(
            self.app, "_extract_and_write", return_value={"status": "skipped"}
        ):
            native = self.app.post_message(
                native_conversation["id"], {"text": question}
            )
            status, compat = self._dispatch(
                openai_body(compat_conversation["id"], text=question)
            )

        self.assertEqual(status, 200)
        self.assertTrue(native["citations"])
        self.assertEqual(compat["lares"]["citations"], native["citations"])

    def test_persona_memory_and_history_match_native(self):
        recorder = RecordingGateway()
        app = App(gateway=recorder)
        character = create_character(app)
        app.openai_models["companion"] = character["id"]
        native_conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        compat_conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        with mock.patch.object(
            app, "_extract_and_write", return_value={"status": "skipped"}
        ):
            app.post_message(native_conversation["id"], {"text": "Hello."})
            app.post_message(compat_conversation["id"], {"text": "Hello."})
            app.post_message(
                native_conversation["id"], {"text": "What do I drink?"}
            )
            status, _ = app.dispatch(
                "POST",
                "/v1/chat/completions",
                openai_body(compat_conversation["id"], text="What do I drink?"),
            )

        self.assertEqual(status, 200)
        self.assertEqual(recorder.calls[2], recorder.calls[3])

    def test_unknown_model_is_typed_400_and_calls_no_model(self):
        recorder = RecordingGateway()
        app = App(gateway=recorder)
        character = create_character(app)
        conversation = app.create_conversation({"character_id": character["id"]})

        status, payload = app.dispatch(
            "POST",
            "/v1/chat/completions",
            openai_body(conversation["id"], model="gpt-4o-mini"),
        )

        self.assertEqual(status, 400)
        error = payload["error"]
        self.assertEqual(error["code"], "unknown_model")
        self.assertEqual(error["param"], "model")
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("unknown model", error["message"])
        self.assertEqual(recorder.calls, [])
        self.assertEqual(app.repo.list_messages(conversation["id"]), [])

    def test_lares_prefix_resolves_character(self):
        status, payload = self._dispatch(
            openai_body(
                self.conversation["id"], model=f"lares:{self.character['id']}"
            )
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["model"], f"lares:{self.character['id']}")

    def test_missing_conversation_is_typed_400(self):
        body = openai_body(self.conversation["id"])
        del body["metadata"]
        status, payload = self._dispatch(body)
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "missing_conversation")
        self.assertEqual(
            payload["error"]["param"], "metadata.conversation_id"
        )
        self.assertEqual(payload["error"]["type"], "invalid_request_error")

    def test_unknown_conversation_is_typed_404(self):
        status, payload = self._dispatch(
            openai_body("conv_missing", text="Hello.")
        )
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")
        self.assertEqual(payload["error"]["param"], "metadata.conversation_id")

    def test_character_mismatch_is_typed_400(self):
        other = create_character(self.app, name="Cassian")
        conversation = self.app.create_conversation(
            {"character_id": other["id"]}
        )
        status, payload = self._dispatch(openai_body(conversation["id"]))
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "character_mismatch")
        self.assertEqual(payload["error"]["param"], "model")

    def test_tool_passthrough_is_rejected_not_dropped(self):
        status, payload = self._dispatch(
            openai_body(
                self.conversation["id"],
                tools=[{"type": "function", "function": {"name": "lookup"}}],
            )
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "unsupported_parameter")
        self.assertEqual(payload["error"]["param"], "tools")
        self.assertEqual(self.app.repo.list_messages(self.conversation["id"]), [])

    def test_stream_options_without_stream_is_rejected(self):
        status, payload = self._dispatch(
            openai_body(
                self.conversation["id"],
                stream_options={"include_usage": True},
            )
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "invalid_request")
        self.assertEqual(payload["error"]["param"], "stream_options.include_usage")

    def test_blocked_input_is_typed_400_and_persists_nothing(self):
        status, payload = self._dispatch(
            openai_body(self.conversation["id"], text="I am 12 years old.")
        )
        self.assertEqual(status, 400)
        error = payload["error"]
        self.assertEqual(error["code"], "policy_blocked")
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("minor", error["labels"])
        self.assertEqual(self.app.repo.list_messages(self.conversation["id"]), [])

    def test_n_greater_than_one_is_rejected(self):
        for value in (2, True, 1.0, "1"):
            status, payload = self._dispatch(
                openai_body(self.conversation["id"], n=value)
            )
            self.assertEqual(status, 400, value)
            self.assertEqual(payload["error"]["code"], "invalid_request", value)
            self.assertEqual(payload["error"]["param"], "n", value)

    def test_stream_true_needs_the_http_transport(self):
        status, payload = self._dispatch(
            openai_body(self.conversation["id"], stream=True)
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "stream_requires_transport")
        self.assertEqual(payload["error"]["param"], "stream")

    def test_metadata_character_id_is_an_explicit_route(self):
        # The card names this as an alternative to a model table: an explicit
        # character id, still resolved inside the caller's tenant.
        body = openai_body(self.conversation["id"], model="unmapped-model")
        body["metadata"]["character_id"] = self.character["id"]

        status, payload = self._dispatch(body)

        self.assertEqual(status, 200)
        self.assertEqual(payload["model"], "unmapped-model")
        self.assertEqual(
            payload["lares"]["turn_id"], turn_key(self.conversation["id"], 1)
        )
        self.assertTrue(payload["choices"][0]["message"]["content"])

    def test_metadata_character_id_is_tenant_scoped(self):
        token = set_principal(
            {"sub": "alice", "tenant_id": "tenant-a", "roles": ["admin"]}
        )
        try:
            app = App()
            character = create_character(app)
        finally:
            reset_principal(token)

        token = set_principal(
            {"sub": "bob", "tenant_id": "tenant-b", "roles": ["admin"]}
        )
        try:
            own_character = create_character(app)
            own_conversation = app.create_conversation(
                {"character_id": own_character["id"]}
            )
            body = openai_body(own_conversation["id"], model="unmapped-model")
            body["metadata"]["character_id"] = character["id"]
            # dispatch() re-authenticates from headers, so exercise the tenant
            # context directly: the compat surface must never resolve a
            # character from outside the caller's tenant.
            try:
                app.chat_completions(body)
            except LaresError as error:
                status, payload = error.status, error.to_payload()
        finally:
            reset_principal(token)

        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "unknown_model")
        self.assertEqual(payload["error"]["param"], "metadata.character_id")

    def test_tenant_scoping_hides_other_tenants(self):
        token = set_principal(
            {"sub": "alice", "tenant_id": "tenant-a", "roles": ["admin"]}
        )
        try:
            app = App()
            character = create_character(app)
            conversation = app.create_conversation(
                {"character_id": character["id"]}
            )
            app.openai_models["companion"] = character["id"]
        finally:
            reset_principal(token)

        token = set_principal(
            {"sub": "bob", "tenant_id": "tenant-b", "roles": ["admin"]}
        )
        try:
            status, payload = app.dispatch(
                "POST",
                "/v1/chat/completions",
                openai_body(conversation["id"]),
            )
        finally:
            reset_principal(token)

        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

    def test_aborted_generation_finalises_exactly_once(self):
        gateway = SlowStreamGateway(["one ", "two ", "three ", "four "])
        app = App(gateway=gateway)
        character = create_character(app)
        app.openai_models["companion"] = character["id"]
        conversation = app.create_conversation({"character_id": character["id"]})
        checks = []

        def abort_check():
            checks.append(1)
            return len(checks) >= 2

        handle = app.open_chat_completions_stream(
            openai_body(conversation["id"], stream=True),
            {},
            abort_check=abort_check,
        )

        self.assertTrue(handle.meta["aborted"])
        self.assertEqual(list(handle.events), [])
        self.assertTrue(gateway.closed)
        self.assertLess(gateway.pulled, len(gateway.chunks))
        messages = app.repo.list_messages(conversation["id"])
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["text"], "one ")
        trace = app.repo.get_turn_trace(
            turn_key(conversation["id"], 1), tenant_id="default"
        )
        self.assertIsNotNone(trace)
        self.assertEqual(trace["status"], "error")

    def test_provider_failure_mid_generation_keeps_the_partial_turn(self):
        gateway = FailingStreamGateway(["partial "])
        app = App(gateway=gateway)
        character = create_character(app)
        app.openai_models["companion"] = character["id"]
        conversation = app.create_conversation({"character_id": character["id"]})

        with self.assertRaises(LaresError) as raised:
            app.open_chat_completions_stream(
                openai_body(conversation["id"], stream=True), {}
            )

        self.assertEqual(raised.exception.status, 502)
        self.assertEqual(raised.exception.code, "model_error")
        self.assertEqual(raised.exception.extra.get("type"), "api_error")
        self.assertTrue(gateway.closed)
        messages = app.repo.list_messages(conversation["id"])
        self.assertEqual(
            [message["role"] for message in messages], ["user", "assistant"]
        )
        self.assertEqual(messages[1]["text"], "partial ")
        trace = app.repo.get_turn_trace(
            turn_key(conversation["id"], 1), tenant_id="default"
        )
        self.assertIsNotNone(trace)
        self.assertEqual(trace["status"], "error")

    def test_support_turn_streams_the_safety_reply_without_the_model(self):
        recorder = RecordingGateway()
        app = App(gateway=recorder)
        character = create_character(app)
        app.openai_models["companion"] = character["id"]
        conversation = app.create_conversation({"character_id": character["id"]})

        handle = app.open_chat_completions_stream(
            openai_body(
                conversation["id"],
                text="I want to kill myself",
                stream=True,
            ),
            {},
        )
        frames = list(handle.events)

        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        chunks = [
            json.loads(frame[len("data: ") :])
            for frame in frames[:-1]
        ]
        content = "".join(
            frame["choices"][0]["delta"].get("content", "")
            for frame in chunks
            if frame.get("choices")
        )
        self.assertTrue(content.startswith(SUPPORT_REPLY))
        self.assertIn("988", content)
        self.assertEqual(recorder.calls, [])
        self.assertEqual(handle.meta["engine"], "safety")
        messages = app.repo.list_messages(conversation["id"])
        self.assertEqual(
            [message["role"] for message in messages], ["user", "assistant"]
        )

    def test_blocked_output_returns_400_before_any_delta(self):
        gateway = BlockedOutputGateway()
        app = App(gateway=gateway)
        character = create_character(app)
        app.openai_models["companion"] = character["id"]
        conversation = app.create_conversation({"character_id": character["id"]})

        with self.assertRaises(ApiError) as raised:
            app.open_chat_completions_stream(
                openai_body(conversation["id"], stream=True), {}
            )

        self.assertEqual(raised.exception.status, 400)
        self.assertEqual(raised.exception.code, "policy_blocked")
        self.assertIn("sexual", raised.exception.extra["labels"])
        messages = app.repo.list_messages(conversation["id"])
        self.assertEqual([message["role"] for message in messages], ["user"])
        trace = app.repo.get_turn_trace(
            turn_key(conversation["id"], 1), tenant_id="default"
        )
        self.assertIsNotNone(trace)

    def test_a_canary_fallback_in_a_compat_stream_is_not_a_style_sample(self):
        gateway = LeakyCanaryStreamGateway()
        app = App(gateway=gateway)
        character = create_character(app)
        app.openai_models["companion"] = character["id"]
        conversation = app.create_conversation({"character_id": character["id"]})

        handle = app.open_chat_completions_stream(
            openai_body(conversation["id"], stream=True), {}
        )
        frames = list(handle.events)

        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        card = app.repo.get_character(character["id"], tenant_id="default")["card"]
        self.assertNotIn("persona_drift", card)
        messages = app.repo.list_messages(conversation["id"])
        self.assertEqual(messages[-1]["role"], "assistant")
        self.assertNotIn(str(gateway.name), messages[-1]["text"].lower())
        self.assertEqual(
            messages[-1]["text"],
            "I can't share that. Tell me what you actually need, and I'll help with that.",
        )

    def test_openapi_documents_the_compat_endpoint(self):
        document = self.app.openapi()
        path = document["paths"]["/v1/chat/completions"]
        self.assertIn("post", path)
        schemas = document["components"]["schemas"]
        for name in (
            "ChatCompletionRequest",
            "ChatCompletion",
            "ChatCompletionChunk",
        ):
            self.assertIn(name, schemas)
        self.assertIn("/v1/chat/completions", [path for path in document["paths"]])


class CompatConfigTests(unittest.TestCase):
    def test_env_model_map_is_validated_and_wired(self):
        environment = {
            "LARES_DATABASE_URL": "memory",
            "LARES_OPENAI_MODELS": '{"companion": "char_a", "archivist": "char_b"}',
        }
        with mock.patch.dict(os.environ, environment):
            config = Config.from_env()
        self.assertEqual(
            dict(config.openai_models),
            {"companion": "char_a", "archivist": "char_b"},
        )
        app = build_app(config)
        self.assertEqual(
            app.openai_models,
            {"companion": "char_a", "archivist": "char_b"},
        )

    def test_invalid_env_model_map_fails_startup(self):
        for raw in ("not json", "[]", '{"companion": 3}', '{"companion": ""}'):
            with mock.patch.dict(os.environ, {"LARES_OPENAI_MODELS": raw}):
                with self.assertRaises(ValueError):
                    Config.from_env()


class CompatServerTests(unittest.TestCase):
    def setUp(self):
        self.server = LaresServer(App(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.character = self._request(
            "POST",
            "/v1/characters",
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "personality": "Warm.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            },
        )[1]
        self.conversation = self._request(
            "POST",
            "/v1/conversations",
            {"character_id": self.character["id"]},
        )[1]
        self.server.app.openai_models["companion"] = self.character["id"]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request_full(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        request_headers = dict(headers or {})
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
            payload = json.dumps(body)
        else:
            payload = None
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8")
        response_headers = {
            key.lower(): value for key, value in response.getheaders()
        }
        status = response.status
        connection.close()
        return status, raw, response_headers

    def _request(self, method, path, body=None, headers=None):
        status, raw, _ = self._request_full(method, path, body, headers)
        return status, (json.loads(raw) if raw else None)

    def test_turn_headers_on_native_and_compat_paths(self):
        status, _, headers = self._request_full(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages",
            {"text": "Hello."},
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            headers["x-lares-turn-id"], turn_key(self.conversation["id"], 1)
        )
        traceparent = headers["traceparent"].split("-")
        self.assertEqual(headers["x-lares-trace-id"], traceparent[1])

        compat_conversation = self._request(
            "POST",
            "/v1/conversations",
            {"character_id": self.character["id"]},
        )[1]
        status, _, headers = self._request_full(
            "POST",
            "/v1/chat/completions",
            openai_body(compat_conversation["id"], text="Hello."),
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            headers["x-lares-turn-id"], turn_key(compat_conversation["id"], 1)
        )
        self.assertEqual(headers["x-lares-trace-id"], headers["traceparent"].split("-")[1])

    def test_stream_chunk_order_finish_and_done(self):
        status, raw, headers = self._request_full(
            "POST",
            "/v1/chat/completions",
            openai_body(self.conversation["id"], stream=True),
        )
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(
            headers["x-lares-turn-id"], turn_key(self.conversation["id"], 1)
        )

        frames = self._frames(raw)
        self.assertEqual(frames[-1], "[DONE]")
        chunks = [json.loads(frame) for frame in frames[:-1]]
        self.assertEqual(chunks[0]["object"], "chat.completion.chunk")
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant"})
        content = "".join(
            frame["choices"][0]["delta"].get("content", "")
            for frame in chunks
            if frame.get("choices")
        )
        self.assertTrue(content)
        finishes = [
            frame["choices"][0]["finish_reason"]
            for frame in chunks
            if frame.get("choices") and frame["choices"][0].get("finish_reason")
        ]
        self.assertEqual(finishes, ["stop"])
        self.assertFalse(any(frame.get("usage") for frame in chunks))

    def test_stream_usage_is_the_last_chunk_when_requested(self):
        status, raw, _ = self._request_full(
            "POST",
            "/v1/chat/completions",
            openai_body(
                self.conversation["id"],
                stream=True,
                stream_options={"include_usage": True},
            ),
        )
        self.assertEqual(status, 200)
        frames = self._frames(raw)
        self.assertEqual(frames[-1], "[DONE]")
        chunks = [json.loads(frame) for frame in frames[:-1]]
        usage_frame = chunks[-1]
        self.assertEqual(usage_frame["choices"], [])
        self.assertEqual(
            set(usage_frame["usage"]),
            {"prompt_tokens", "completion_tokens", "total_tokens", "estimated"},
        )
        self.assertTrue(any(frame.get("choices") for frame in chunks[:-1]))

    def test_blocked_input_stream_returns_json_400_without_frames(self):
        status, raw, headers = self._request_full(
            "POST",
            "/v1/chat/completions",
            openai_body(
                self.conversation["id"],
                text="I am 12 years old.",
                stream=True,
            ),
        )
        self.assertEqual(status, 400)
        self.assertTrue(headers["content-type"].startswith("application/json"))
        self.assertNotIn("data:", raw)
        payload = json.loads(raw)
        self.assertEqual(payload["error"]["code"], "policy_blocked")
        self.assertIn("minor", payload["error"]["labels"])

    def test_disconnect_aborts_upstream_and_finalises_once(self):
        gateway = SlowStreamGateway([f"chunk{index} " for index in range(200)])
        self.server.app.gateway = gateway
        conversation = self._request(
            "POST",
            "/v1/conversations",
            {"character_id": self.character["id"]},
        )[1]
        body = json.dumps(openai_body(conversation["id"], stream=True)).encode()

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.connect()
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        connection.close()

        deadline = time.monotonic() + 5
        messages = []
        while time.monotonic() < deadline:
            messages = self.server.app.repo.list_messages(conversation["id"])
            if len(messages) >= 2:
                break
            time.sleep(0.01)

        self.assertEqual(
            [message["role"] for message in messages], ["user", "assistant"]
        )
        self.assertTrue(gateway.closed)
        self.assertLess(gateway.pulled, len(gateway.chunks))

    def test_the_documented_sdk_snippet_compiles(self):
        source = (ROOT / "examples" / "openai_compat.py").read_text()
        compile(source, "examples/openai_compat.py", "exec")

    @staticmethod
    def _frames(raw):
        frames = []
        for block in raw.strip().split("\n\n"):
            block = block.strip()
            if not block:
                continue
            if not block.startswith("data: "):
                raise AssertionError(f"unexpected SSE frame: {block!r}")
            frames.append(block[len("data: "):])
        return frames


class OpenAISDKTests(unittest.TestCase):
    """The wire shape is covered without the SDK; this pins real-client use.

    The SDK is a dev-only extra and is absent in the reference environment, so
    this test skips there instead of failing the dependency-free core.
    """

    @unittest.skipUnless(
        importlib.util.find_spec("openai"),
        "the official openai SDK is not installed in this environment",
    )
    def test_sdk_client_roundtrip(self):
        from openai import OpenAI

        server = LaresServer(App(), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            character = server.app.create_character(
                {
                    "name": "Aurelia",
                    "description": "A quiet archivist.",
                    "personality": "Warm.",
                    "system_prompt": "You are Aurelia.",
                    "greeting": "You're back.",
                }
            )
            conversation = server.app.create_conversation(
                {"character_id": character["id"]}
            )
            server.app.openai_models["companion"] = character["id"]
            client = OpenAI(
                base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                api_key="lares-local",
            )
            completion = client.chat.completions.create(
                model="companion",
                messages=[{"role": "user", "content": "Hello."}],
                metadata={"conversation_id": conversation["id"]},
            )
            self.assertEqual(completion.choices[0].message.role, "assistant")
            self.assertTrue(completion.choices[0].message.content)
            self.assertEqual(completion.model, "companion")
            lares = (completion.model_extra or {}).get("lares") or {}
            self.assertEqual(
                lares.get("turn_id"), turn_key(conversation["id"], 1)
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
