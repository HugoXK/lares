"""#231: fixtures replay offline, redact before writing, and never touch a socket."""

import json
import os
import re
import socket
import tempfile
import unittest
from unittest import mock

from lares.fixtures import (
    ChatRequest,
    Fixture,
    FixtureError,
    FixtureStore,
    MissingFixture,
)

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
