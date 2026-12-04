"""SSE event ids and ``Last-Event-ID`` resume (P07b / #9)."""

import json
import threading
import unittest

from lares.errors import ApiError
from lares.server import LaresServer
from lares.service import App, StreamBuffer


class TokenGateway:
    """A deterministic gateway that streams several tokens."""

    name = "test-chunks"
    provider = "test"

    def reply(self, spec, memories, user_text, history=()):
        return "one two three four"

    def stream_reply(self, spec, memories, user_text, history=()):
        for word in ("one ", "two ", "three ", "four"):
            yield word


class BlockingGateway(TokenGateway):
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def stream_reply(self, spec, memories, user_text, history=()):
        self.started.set()
        self.release.wait(5)
        yield from super().stream_reply(spec, memories, user_text, history=())


def _app(**kwargs):
    app = App(gateway=kwargs.pop("gateway", TokenGateway()), **kwargs)
    character = app.create_character(
        {"name": "Aurelia", "system_prompt": "You are Aurelia."}
    )
    conversation = app.create_conversation(
        {"character_id": character["id"], "user_id": "u1"}
    )
    return app, conversation


def _chunks(frames):
    return "".join(frame.get("text", "") for frame in frames if frame.get("event") == "chunk")


class StreamIdTests(unittest.TestCase):
    def test_every_frame_has_a_monotonic_turn_seq_id(self):
        app, conversation = _app()
        handle = app.stream_message(conversation["id"], {"text": "hello"})
        frames = list(handle.events)

        ids = [frame.get("id") for frame in frames]
        self.assertTrue(all(ids), ids)
        turns = {str(value).split("-")[0] for value in ids}
        self.assertEqual(turns, {"1"})
        seqs = [int(value.split("-")[1]) for value in ids]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len(seqs), len(set(seqs)))
        self.assertEqual(frames[-1]["event"], "done")

    def test_resume_replays_from_the_next_sequence(self):
        app, conversation = _app()
        first = list(app.stream_message(conversation["id"], {"text": "hello"}).events)
        full = _chunks(first)
        self.assertTrue(full.strip())

        last = first[1]["id"]  # skip meta/seq 0 and the first chunk
        resumed = list(
            app.open_stream(
                conversation["id"], {"text": "ignored"}, {"Last-Event-ID": last}
            ).events
        )
        prefix = "".join(
            frame.get("text", "")
            for frame in first
            if frame.get("event") == "chunk"
            and int(frame["id"].split("-")[1]) <= int(last.split("-")[1])
        )
        self.assertEqual(prefix + _chunks(resumed), full)
        self.assertEqual(resumed[-1]["event"], "done")

    def test_an_evicted_range_yields_stream_gap_and_the_message_is_fetchable(self):
        app, conversation = _app(stream_buffer=StreamBuffer(max_events=2))
        list(app.stream_message(conversation["id"], {"text": "hello"}).events)

        resumed = list(
            app.open_stream(
                conversation["id"], {}, {"Last-Event-ID": "1-0"}
            ).events
        )
        self.assertEqual(resumed[0]["event"], "stream_gap")
        self.assertEqual(resumed[0]["payload"]["reason"], "buffer_evicted")
        self.assertEqual(resumed[-1]["event"], "done")

        status, payload = app.dispatch(
            "GET", f"/v1/conversations/{conversation['id']}/messages"
        )
        self.assertEqual(status, 200)
        messages = payload.get("messages") or payload.get("items") or []
        assistant = [item for item in messages if item["role"] == "assistant"]
        self.assertEqual(len(assistant), 1)
        self.assertEqual(resumed[0]["payload"]["message_id"], assistant[0]["id"])

    def test_an_expired_buffer_is_reported_as_gap(self):
        clock = [1000.0]
        buffer = StreamBuffer(ttl=5.0, clock=lambda: clock[0])
        app, conversation = _app(stream_buffer=buffer)
        list(app.stream_message(conversation["id"], {"text": "hello"}).events)

        clock[0] += 6.0
        resumed = list(
            app.open_stream(
                conversation["id"], {}, {"Last-Event-ID": "1-0"}
            ).events
        )
        self.assertEqual(resumed[0]["event"], "stream_gap")

    def test_a_malformed_last_event_id_is_a_400(self):
        app, conversation = _app()
        with self.assertRaises(ApiError) as context:
            app.open_stream(
                conversation["id"], {}, {"Last-Event-ID": "not-an-id"}
            )
        self.assertEqual(context.exception.status, 400)

    def test_resume_does_not_create_a_second_turn(self):
        app, conversation = _app()
        first = list(app.stream_message(conversation["id"], {"text": "hello"}).events)
        list(
            app.open_stream(
                conversation["id"], {}, {"Last-Event-ID": first[0]["id"]}
            ).events
        )
        messages = app.repo.list_messages(conversation["id"])
        self.assertEqual(len([m for m in messages if m["role"] == "assistant"]), 1)


class StreamServerTests(unittest.TestCase):
    def setUp(self):
        self.gateway = BlockingGateway()
        self.app = App(gateway=self.gateway)
        self.character = self.app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )
        from lares.config import Config

        self.server = LaresServer(
            self.app, Config(allowed_origins=("*",)), port=0
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.gateway.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, headers=None, body=None, path=None):
        import http.client

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        payload = json.dumps(body or {"text": "hello"})
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(headers or {})
        connection.request(
            "POST",
            path
            or f"/v1/conversations/{self.conversation['id']}/messages?stream=1",
            body=payload,
            headers=request_headers,
        )
        response = connection.getresponse()
        raw = response.read()
        status = response.status
        response_headers = dict(response.getheaders())
        connection.close()
        return status, raw.decode("utf-8"), response_headers

    def test_sse_frames_carry_ids_and_the_cors_header_lists_last_event_id(self):
        self.gateway.release.set()
        status, raw, headers = self._request(
            {"Origin": "https://example.test"}
        )
        self.assertEqual(status, 200)
        self.assertIn("id: 1-0", raw)  # meta
        self.assertRegex(raw, r"id: 1-1\nevent: chunk")
        self.assertIn("Last-Event-ID", headers.get("Access-Control-Allow-Headers", ""))

    def test_concurrent_same_key_streams_one_turn_and_one_409(self):
        headers = {"Idempotency-Key": "stream-key"}
        first_result = {}

        def first():
            first_result["response"] = self._request(headers)

        worker = threading.Thread(target=first)
        worker.start()
        self.assertTrue(self.gateway.started.wait(5))
        status, body, _ = self._request(headers)
        self.assertEqual(status, 409)
        self.assertEqual(json.loads(body)["error"]["code"], "idempotency_in_progress")
        self.gateway.release.set()
        worker.join(timeout=10)

        # A later retry replays the stored summary and does not run a second turn.
        status, body, headers_out = self._request(headers)
        self.assertEqual(status, 200)
        self.assertEqual(headers_out.get("Idempotent-Replayed"), "true")
        messages = self.app.repo.list_messages(self.conversation["id"])
        self.assertEqual(len([m for m in messages if m["role"] == "user"]), 1)


if __name__ == "__main__":
    unittest.main()
