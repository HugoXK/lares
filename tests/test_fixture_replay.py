"""#231: fixtures replay offline, redact before writing, and never touch a socket."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from lares.config import Config
from lares.fixtures import (
    ChatRequest,
    Fixture,
    FixtureError,
    FixtureStore,
    MissingFixture,
)
from lares.llm import FallbackGateway, FixtureGateway, RetryingGateway, build_gateway
from lares.memory import Memory
from lares.persona import PersonaSpec

CHAT_DIR = os.path.join(os.path.dirname(__file__), "fixtures", "chat")
SECRETS = r"sk-[A-Za-z0-9_-]{8,}|Authorization\s*:|@[A-Za-z0-9.-]+\.(com|cn)"


def _request(text="I had a long day. Can we talk?", **overrides):
    fields = {
        "model": "gpt-4o-mini",
        "messages": (
            {"role": "system", "content": "You are Miso."},
            {"role": "user", "content": text},
        ),
        "temperature": 0.85,
        "params": {"max_tokens": 512},
    }
    fields.update(overrides)
    return ChatRequest(**fields)


class FixtureReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = FixtureStore(self.tmp.name)

    def test_record_then_replay_is_byte_identical(self):
        request = _request()
        recorded = self.store.record(request, "I'm here. Tell me how today felt.")

        first = self.store.replay(request)
        second = FixtureStore(self.tmp.name).replay(request)
        self.assertEqual(first.encode("utf-8"), second.encode("utf-8"))
        self.assertEqual(first, recorded.reply)

    def test_streaming_chunks_replay_byte_identical(self):
        chunks = ["You made it ", "through today. ", "That counts."]
        request = _request(params={"max_tokens": 128, "stream": True})
        self.store.record(request, "".join(chunks), chunks=chunks)

        first = list(self.store.replay_stream(request))
        second = list(self.store.replay_stream(request))
        self.assertEqual(first, chunks)
        self.assertEqual("".join(first).encode("utf-8"), "".join(second).encode("utf-8"))

    def test_missing_fixture_raises_and_never_calls_transport(self):
        calls = []
        store = FixtureStore(self.tmp.name, transport=lambda request: calls.append(request))
        request = _request()

        with self.assertRaises(MissingFixture):
            store.replay(request)
        with self.assertRaises(MissingFixture):
            list(store.replay_stream(request))
        self.assertEqual(calls, [])

    def test_redaction_rewrites_secrets_before_writing(self):
        reply = "Authorization: Bearer sk-live-ABCDEFGH1234; api_key=SECRET123"
        request = _request(text="mail alice@example.com or key sk-test-QWERTY1234")

        recorded = self.store.record(request, reply)
        on_disk = self.store.path_for(request).read_text(encoding="utf-8")

        for secret in ("alice@example.com", "sk-test-QWERTY1234", "SECRET123",
                       "sk-live-ABCDEFGH1234", "Bearer"):
            self.assertNotIn(secret, on_disk)
        self.assertEqual(recorded.redaction_manifest["redactions"]["email"], 1)
        self.assertGreaterEqual(
            recorded.redaction_manifest["redactions"]["api_key"], 2
        )
        self.assertGreaterEqual(
            recorded.redaction_manifest["redactions"]["authorization"], 1
        )
        self.assertNotIn("sk-live", self.store.replay(request))
        self.assertIn("Authorization: [redacted]", self.store.replay(request))

    def test_committed_fixture_directory_is_clean(self):
        names = sorted(os.listdir(CHAT_DIR))
        self.assertEqual(len([name for name in names if name.endswith(".json")]), 2)
        for name in names:
            with open(os.path.join(CHAT_DIR, name), encoding="utf-8") as handle:
                text = handle.read()
            self.assertIsNone(re.search(SECRETS, text), name)
            document = json.loads(text)
            for key in ("schema_version", "model", "temperature",
                        "redaction_manifest", "reply"):
                self.assertIn(key, document, name)

    def test_committed_fixtures_replay(self):
        for name in sorted(os.listdir(CHAT_DIR)):
            with open(os.path.join(CHAT_DIR, name), encoding="utf-8") as handle:
                document = json.load(handle)
            fixture = Fixture.from_document(document)
            request = ChatRequest(
                model=document["request"]["model"],
                messages=document["request"]["messages"],
                temperature=document["request"]["temperature"],
                params=document["request"]["params"],
            )
            replay = FixtureStore(CHAT_DIR)
            self.assertEqual(replay.replay(request), fixture.reply, name)
            if fixture.chunks:
                self.assertEqual(list(replay.replay_stream(request)), list(fixture.chunks))

    def test_replay_performs_zero_tcp_connects(self):
        request = _request(params={"stream": True})
        self.store.record(request, "ok", chunks=["o", "k"])
        with mock.patch.object(
            socket.socket, "connect", side_effect=AssertionError("tcp connect")
        ):
            self.assertEqual(self.store.replay(request), "ok")
            self.assertEqual(list(self.store.replay_stream(request)), ["o", "k"])

    def test_canonical_hash_covers_every_request_field(self):
        base = _request()
        self.assertEqual(base.digest(), _request().digest())
        self.assertEqual(base.digest(), _request(temperature=0.85).digest())
        self.assertNotEqual(base.digest(), _request(model="gpt-4o").digest())
        self.assertNotEqual(base.digest(), _request(text="different").digest())
        self.assertNotEqual(base.digest(), _request(temperature=0.1).digest())
        self.assertNotEqual(base.digest(), _request(params={"max_tokens": 1}).digest())
        swapped = ChatRequest(
            model="gpt-4o-mini",
            messages=[
                {"content": "You are Miso.", "role": "system"},
                {"role": "user", "content": "I had a long day. Can we talk?"},
            ],
            temperature=0.85,
            params={"max_tokens": 512},
        )
        self.assertEqual(base.digest(), swapped.digest())

    def test_unknown_schema_version_is_rejected(self):
        request = _request()
        self.store.record(request, "ok")
        path = self.store.path_for(request)
        document = json.loads(path.read_text(encoding="utf-8"))
        document["schema_version"] = 99
        path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(FixtureError):
            self.store.replay(request)


class _RecordingLeaf:
    """A leaf that counts entries; ``reply`` raises so a call is undeniable."""

    name = "recording-leaf"
    provider = "test"

    def __init__(self):
        self.reply_calls = 0
        self.stream_calls = 0

    def reply(self, spec, memories, user_text, history=()):
        self.reply_calls += 1
        raise AssertionError("the leaf must not be entered in replay mode")

    def stream_reply(self, spec, memories, user_text, history=()):
        self.stream_calls += 1
        raise AssertionError("the leaf must not be entered in replay mode")


class _AnsweringLeaf:
    """A leaf that answers and counts; used to prove record mode writes once."""

    name = "answering-leaf"
    provider = "test"

    def __init__(self, text="I'm here. Tell me how today felt."):
        self.text = text
        self.reply_calls = 0

    def reply(self, spec, memories, user_text, history=()):
        self.reply_calls += 1
        return self.text

    def stream_reply(self, spec, memories, user_text, history=()):
        self.reply_calls += 1
        # Keep the spaces: a chunk boundary is not a licence to drop them.
        yield from re.findall(r"\S+\s*", self.text)


class FixtureGatewayTests(unittest.TestCase):
    """Slice b: the gateway is the one production call site (#69)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = FixtureStore(self.tmp.name)
        self.spec = PersonaSpec(name="Miso", greeting="I'm here.")
        self.memories = [Memory(id="m1", kind="preference", text="I prefer tea.")]

    def _gateway(self, store, mode, inner=None):
        return FixtureGateway(store, mode=mode, inner=inner, model="gpt-4o-mini")

    def test_replay_answers_from_the_fixture_without_entering_the_leaf(self):
        leaf = _RecordingLeaf()
        gateway = self._gateway(self.store, "replay", inner=leaf)
        self.store.record(
            gateway.request_for(self.spec, self.memories, "hi"), "recorded answer"
        )

        self.assertEqual(gateway.reply(self.spec, self.memories, "hi"), "recorded answer")
        self.assertEqual(leaf.reply_calls, 0)

    def test_replay_of_an_empty_directory_raises_missing_fixture(self):
        leaf = _RecordingLeaf()
        empty = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, empty)
        gateway = self._gateway(FixtureStore(empty), "replay", inner=leaf)

        with self.assertRaises(MissingFixture):
            gateway.reply(self.spec, self.memories, "hi")
        with self.assertRaises(MissingFixture):
            list(gateway.stream_reply(self.spec, self.memories, "hi"))
        self.assertEqual((leaf.reply_calls, leaf.stream_calls), (0, 0))

    def test_replay_never_holds_a_leaf_even_when_the_composite_has_one(self):
        config = Config(fixture_mode="replay", fixture_dir=self.tmp.name,
                        model_base_url="http://127.0.0.1:9", model_api_key="k")
        gateway = build_gateway(config, fixture_store=self.store)

        self.assertIsInstance(gateway, FixtureGateway)
        self.assertIsNone(gateway.inner, "replay must not keep a network-capable leaf")
        with self.assertRaises(MissingFixture):
            gateway.reply(self.spec, self.memories, "hi")

    def test_the_fixture_wrapper_sits_outside_retry_and_fallback(self):
        config = Config(
            fixture_mode="record",
            fixture_dir=self.tmp.name,
            model_retries=2,
            model_base_url="http://127.0.0.1:9",
            model_api_key="k",
            model_fallback_base_url="http://127.0.0.1:8",
            model_fallback_api_key="k2",
        )
        gateway = build_gateway(config, fixture_store=self.store)

        self.assertIsInstance(gateway, FixtureGateway)
        # FallbackGateway is applied last, so it is the outermost leaf wrapper;
        # both of its arms carry their own RetryingGateway. The fixture wrapper
        # must still sit above all of it.
        self.assertIsInstance(gateway.inner, FallbackGateway)
        self.assertIsInstance(gateway.inner.primary, RetryingGateway)
        self.assertIsInstance(gateway.inner.secondary, RetryingGateway)

    def test_record_writes_exactly_one_fixture_per_logical_call(self):
        leaf = _AnsweringLeaf()
        gateway = self._gateway(self.store, "record", inner=leaf)

        self.assertEqual(gateway.reply(self.spec, self.memories, "hi"), leaf.text)
        self.assertEqual(leaf.reply_calls, 1)
        names = [name for name in os.listdir(self.tmp.name) if name.endswith(".json")]
        self.assertEqual(len(names), 1)

        # Replaying the same logical call reads that row back: no second write.
        replay = self._gateway(FixtureStore(self.tmp.name), "replay")
        self.assertEqual(replay.reply(self.spec, self.memories, "hi"), leaf.text)
        self.assertEqual(
            len([n for n in os.listdir(self.tmp.name) if n.endswith(".json")]), 1
        )

    def test_record_streams_the_chunks_and_stores_them(self):
        leaf = _AnsweringLeaf("I'm here. Tell me how today felt.")
        gateway = self._gateway(self.store, "record", inner=leaf)

        chunks = list(gateway.stream_reply(self.spec, self.memories, "hi"))
        self.assertEqual("".join(chunks), leaf.text)
        request = gateway.request_for(self.spec, self.memories, "hi", ())
        self.assertEqual(self.store.load(request).chunks, tuple(chunks))


class FixtureConfigTests(unittest.TestCase):
    """The mode is config, not an env read at the call site (#69)."""

    def test_defaults_are_off_and_the_shipped_fixture_directory(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            config = Config.from_env()
        self.assertEqual(config.fixture_mode, "off")
        self.assertEqual(config.fixture_dir, "tests/fixtures/chat")

    def test_unknown_mode_fails_at_startup_not_on_the_first_chat_call(self):
        with mock.patch.dict(
            os.environ, {"LARES_FIXTURE_MODE": "replayy"}, clear=True
        ):
            with self.assertRaises(ValueError) as caught:
                Config.from_env()
        self.assertIn("LARES_FIXTURE_MODE", str(caught.exception))

    def test_replay_mode_is_read_from_the_environment(self):
        with mock.patch.dict(
            os.environ,
            {"LARES_FIXTURE_MODE": "Replay", "LARES_FIXTURE_DIR": "/tmp/x"},
            clear=True,
        ):
            config = Config.from_env()
        self.assertEqual(config.fixture_mode, "replay")
        self.assertEqual(config.fixture_dir, "/tmp/x")


class DemoStaysDeterministicTests(unittest.TestCase):
    """Acceptance 3: `lares demo` runs on the reference path, fixture mode off."""

    def test_demo_ignores_fixture_configuration_entirely(self):
        env = dict(os.environ)
        env.pop("LARES_MODEL_BASE_URL", None)
        env.pop("LARES_MODEL_API_KEY", None)
        # Replay pointed at a directory that does not exist: any call through
        # FixtureGateway would raise MissingFixture and fail the demo.
        env["LARES_FIXTURE_MODE"] = "replay"
        env["LARES_FIXTURE_DIR"] = os.path.join(env["TMPDIR"] if "TMPDIR" in env else "/tmp",
                                                "lares-no-fixtures-here")
        run = subprocess.run(
            [sys.executable, "-m", "lares", "demo"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("Lares reference demo", run.stdout)
        self.assertNotIn("MissingFixture", run.stdout + run.stderr)
        self.assertFalse(os.path.isdir(env["LARES_FIXTURE_DIR"]))
