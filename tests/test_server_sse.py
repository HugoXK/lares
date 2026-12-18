"""P07b (#519): SSE frames carry a turn-scoped id, and a reconnect replays.

A dropped connection used to leave a streaming client with no cursor, so the
only recovery was to re-POST and generate a second turn. These tests pin the
cursor and the bounded process-local window that turns a reconnect into a
replay.
"""

import http.client
import json
import threading
import time
import unittest

from lares.app import App
from lares.config import Config
from lares.server import LaresServer
from lares.tracing import turn_key

CHARACTER = {
    "name": "Aurelia",
    "description": "A quiet archivist.",
    "personality": "Warm.",
    "system_prompt": "You are Aurelia.",
    "greeting": "You're back.",
}


def parse_frames(body):
    """Split an SSE body into ``{id, event, data, raw_lines}`` frames."""

    frames = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        frame = {"id": None, "event": None, "data": None, "raw_lines": []}
        for line in block.splitlines():
            frame["raw_lines"].append(line)
            if line.startswith("id: "):
                frame["id"] = line[4:]
            elif line.startswith("event: "):
                frame["event"] = line[7:]
            elif line.startswith("data: "):
                frame["data"] = json.loads(line[6:])
        frames.append(frame)
    return frames


class StreamIdTests(unittest.TestCase):
    def setUp(self):
        self.server = LaresServer(App(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.character = json.loads(
            self._request("POST", "/v1/characters", CHARACTER)[1]
        )
        self.conversation = json.loads(
            self._request(
                "POST",
                "/v1/conversations",
                {"character_id": self.character["id"]},
            )[1]
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, body=None, headers=None, port=None):
        connection = http.client.HTTPConnection(
            "127.0.0.1", port or self.port, timeout=10
        )
        request_headers = dict(headers or {})
        payload = None
        if body is not None:
            request_headers.setdefault("Content-Type", "application/json")
            payload = json.dumps(body)
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8")
        status = response.status
        response_headers = {
            key.lower(): value for key, value in response.getheaders()
        }
        connection.close()
        return status, raw, response_headers

    def _stream(self, text, headers=None, port=None, conversation_id=None):
        conversation = conversation_id or self.conversation["id"]
        return self._request(
            "POST",
            f"/v1/conversations/{conversation}/messages?stream=1",
            {"text": text},
            headers=headers,
            port=port,
        )

    def _messages(self):
        return self.server.app.repo.list_messages(self.conversation["id"])

    def test_frames_carry_a_turn_scoped_id(self):
        status, body, headers = self._stream("I prefer tea.")
        self.assertEqual(status, 200)
        frames = parse_frames(body)
        self.assertGreaterEqual(len(frames), 3)
        self.assertEqual(frames[0]["event"], "meta")
        self.assertEqual(frames[-1]["event"], "done")

        turn_id = turn_key(self.conversation["id"], 1)
        self.assertEqual(headers["x-lares-turn-id"], turn_id)
        self.assertEqual(
            [frame["id"] for frame in frames],
            [f"{turn_id}:{seq}" for seq in range(1, len(frames) + 1)],
        )
        # ``id:`` is the cursor, so it has to be readable before the event it
        # names: a client that dies mid-frame must not lose it.
        for frame in frames:
            self.assertTrue(frame["raw_lines"][0].startswith("id: "))

    def test_resume_replays_frames_after_the_last_event_id(self):
        status, body, _ = self._stream("I prefer tea.")
        self.assertEqual(status, 200)
        frames = parse_frames(body)
        self.assertGreaterEqual(len(frames), 3)
        self.assertEqual(len(self._messages()), 2)

        status, replay_body, headers = self._stream(
            "a different question that must be ignored",
            headers={"Last-Event-ID": frames[1]["id"]},
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["content-type"])
        replayed = parse_frames(replay_body)
        self.assertEqual(
            [frame["id"] for frame in replayed],
            [frame["id"] for frame in frames[2:]],
        )
        self.assertEqual(
            [frame["event"] for frame in replayed],
            [frame["event"] for frame in frames[2:]],
        )
        self.assertEqual(replayed[-1]["event"], "done")
        # A replay is not a turn: the ignored body wrote nothing and no second
        # turn was numbered.
        self.assertEqual(len(self._messages()), 2)
        self.assertEqual(
            self.server.app.get_conversation(self.conversation["id"])["turn"], 1
        )

    def test_an_evicted_id_emits_stream_gap(self):
        from lares.server import StreamReplay

        self.server.stream_replay = StreamReplay(max_turns=1)
        first_status, first_body, _ = self._stream("I prefer tea.")
        self.assertEqual(first_status, 200)
        first = parse_frames(first_body)
        second_status, _, _ = self._stream("And coffee too.")
        self.assertEqual(second_status, 200)

        status, body, headers = self._stream(
            "ignored", headers={"Last-Event-ID": first[-1]["id"]}
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["content-type"])
        frames = parse_frames(body)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["event"], "stream_gap")
        self.assertEqual(
            frames[0]["data"],
            {
                "turn_id": turn_key(self.conversation["id"], 1),
                "last_seq": len(first),
                "reason": "evicted",
            },
        )
        self.assertNotIn("event: done", body)
        self.assertEqual(len(self._messages()), 4)

    def test_configured_frame_cap_reaches_the_server_and_shared_window(self):
        server = LaresServer(
            App(), config=Config(stream_replay_max_frames=1), port=0
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        character = json.loads(
            self._request("POST", "/v1/characters", CHARACTER, port=port)[1]
        )
        conversation = json.loads(
            self._request(
                "POST",
                "/v1/conversations",
                {"character_id": character["id"]},
                port=port,
            )[1]
        )
        status, body, _ = self._stream(
            "I prefer tea.",
            port=port,
            conversation_id=conversation["id"],
        )
        self.assertEqual(status, 200)
        frames = parse_frames(body)
        self.assertGreaterEqual(len(frames), 3)
        self.assertEqual(server.stream_replay.max_frames, 1)
        turn_id = turn_key(conversation["id"], 1)
        self.assertEqual(
            [
                row["seq"]
                for row in server.app.repo.list_stream_frames("default", turn_id)
            ],
            [len(frames)],
        )

        status, replay_body, _ = self._stream(
            "ignored",
            headers={"Last-Event-ID": frames[0]["id"]},
            port=port,
            conversation_id=conversation["id"],
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            [frame["event"] for frame in parse_frames(replay_body)],
            ["stream_gap"],
        )

    def test_a_resume_without_a_token_is_404(self):
        self.server.app.token = "s3cret"
        self.addCleanup(setattr, self.server.app, "token", None)
        status, body, _ = self._stream(
            "I prefer tea.", headers={"Authorization": "Bearer s3cret"}
        )
        self.assertEqual(status, 200)
        first = parse_frames(body)

        status, replay, _ = self._stream(
            "ignored", headers={"Last-Event-ID": first[-1]["id"]}
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(replay)["error"]["code"], "unknown_turn")
        self.assertNotIn("event:", replay)

    def test_a_resume_from_another_tenant_is_404(self):
        from lares import apikeys

        status, body, _ = self._stream("I prefer tea.")
        self.assertEqual(status, 200)
        first = parse_frames(body)
        plaintext, record = apikeys.mint_key("t2", "probe", ["chat:write"])
        self.server.app.api_key_store = {record["key_prefix"]: record}
        self.addCleanup(setattr, self.server.app, "api_key_store", None)

        status, replay, _ = self._stream(
            "ignored",
            headers={
                "Last-Event-ID": first[-1]["id"],
                "Authorization": f"Bearer {plaintext}",
            },
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(replay)["error"]["code"], "unknown_turn")
        self.assertNotIn("event:", replay)

    def test_a_resume_for_an_erased_conversation_is_404(self):
        status, body, _ = self._stream("I prefer tea.")
        self.assertEqual(status, 200)
        first = parse_frames(body)
        status, _, _ = self._request(
            "POST", f"/v1/dsar/{self.conversation['user_id']}/erase", {}
        )
        self.assertEqual(status, 200)

        status, replay, _ = self._stream(
            "ignored", headers={"Last-Event-ID": first[-1]["id"]}
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(replay)["error"]["code"], "unknown_turn")
        self.assertNotIn("event:", replay)

    def test_an_erased_conversation_leaves_no_frames_in_the_window(self):
        status, body, _ = self._stream("I prefer tea.")
        self.assertEqual(status, 200)
        frames = parse_frames(body)
        turn_id = turn_key(self.conversation["id"], 1)
        replay = self.server.stream_replay
        # Until the erase the window still holds the ended turn.
        self.assertEqual(replay.resume("default", turn_id, 0)["status"], "frames")

        status, _, _ = self._request(
            "POST", f"/v1/dsar/{self.conversation['user_id']}/erase", {}
        )
        self.assertEqual(status, 200)

        # The bytes are gone, not merely unreachable: "unknown" means nothing is
        # held. "evicted" would be a tombstone still naming the erased turn.
        self.assertEqual(replay.resume("default", turn_id, 0)["status"], "unknown")
        # And the route still refuses, for the load reason (asserted apart).
        status, replay_body, _ = self._stream(
            "ignored", headers={"Last-Event-ID": frames[1]["id"]}
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(replay_body)["error"]["code"], "unknown_turn")

    def test_a_dropped_window_answers_404_before_the_conversation_is_gone(self):
        status, body, _ = self._stream("I prefer tea.")
        self.assertEqual(status, 200)
        frames = parse_frames(body)

        dropped = self.server.stream_replay.drop(
            "default", self.conversation["id"]
        )
        self.assertEqual(dropped, 1)
        # The conversation still loads, so a 404 here can only come from the
        # window: "nothing held" is pinned apart from "cannot load".
        self.assertIsNotNone(
            self.server.app.repo.get_conversation(self.conversation["id"])
        )
        status, replay_body, _ = self._stream(
            "ignored", headers={"Last-Event-ID": frames[1]["id"]}
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(replay_body)["error"]["code"], "unknown_turn")

    def test_a_drop_clears_one_tenant_and_conversation_only(self):
        from lares.server import StreamReplay

        replay = StreamReplay(max_turns=2)
        replay.open("default", "conv_a:1")
        replay.append("default", "conv_a:1", "meta", {})
        replay.open("default", "conv_b:1")
        replay.append("default", "conv_b:1", "meta", {})
        # Evicts ``conv_a:1`` into the tombstones, so the drop has to clear
        # ``_gone`` as well as ``_turns``.
        replay.open("t2", "conv_a:1")
        self.assertEqual(
            replay.resume("default", "conv_a:1", 0)["status"], "evicted"
        )

        self.assertEqual(replay.drop("default", "conv_a"), 1)
        self.assertEqual(
            replay.resume("default", "conv_a:1", 0)["status"], "unknown"
        )
        self.assertEqual(
            replay.resume("default", "conv_b:1", 0)["status"], "frames"
        )
        # The same turn id under another tenant is a different turn.
        self.assertEqual(replay.resume("t2", "conv_a:1", 0)["status"], "frames")

    def test_an_unknown_turn_id_is_404(self):
        ghost = f"{self.conversation['id']}:7"
        status, body, _ = self._stream(
            "ignored", headers={"Last-Event-ID": f"{ghost}:3"}
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error"]["code"], "unknown_turn")
        self.assertEqual(self._messages(), [])


class SlowGateway:
    """A provider that thinks for a while before its first token."""

    name = "slow"
    provider = "reference"

    def __init__(self, delay=0.3):
        self.delay = delay

    def reply(self, spec, memories, user_text, history=()):
        time.sleep(self.delay)
        return "A slow but finished answer."

    def stream_reply(self, spec, memories, user_text, history=()):
        time.sleep(self.delay)
        yield "A slow "
        yield "answer."


class KeepaliveTests(unittest.TestCase):
    """P07d-4: silence while the provider thinks is not a dead stream."""

    def setUp(self):
        import lares.server as server_module

        self.module = server_module
        self.original_interval = server_module.SSE_KEEPALIVE_SECONDS
        server_module.SSE_KEEPALIVE_SECONDS = 0.05
        self.addCleanup(
            setattr, server_module, "SSE_KEEPALIVE_SECONDS", self.original_interval
        )
        self.server = LaresServer(App(gateway=SlowGateway()), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.character = json.loads(
            self._request("POST", "/v1/characters", CHARACTER)[1]
        )
        self.server.app.openai_models["companion"] = self.character["id"]
        self.conversation = json.loads(
            self._request(
                "POST",
                "/v1/conversations",
                {"character_id": self.character["id"]},
            )[1]
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request(
            method,
            path,
            body=json.dumps(body) if body is not None else None,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        response = connection.getresponse()
        raw = response.read().decode("utf-8")
        status = response.status
        connection.close()
        return status, raw

    def _stream_text(self, path, body):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        connection.request(
            "POST",
            path,
            body=json.dumps(body),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        response = connection.getresponse()
        chunks = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            line = response.fp.readline().decode("utf-8")
            if not line:
                break
            chunks.append(line)
        connection.close()
        return response.status, "".join(chunks)

    def test_the_native_stream_keeps_the_socket_alive(self):
        status, text = self._stream_text(
            f"/v1/conversations/{self.conversation['id']}/messages?stream=1",
            {"text": "Hello."},
        )
        self.assertEqual(status, 200)
        self.assertIn(": keepalive\n", text)
        self.assertIn("event: chunk", text)
        self.assertIn("event: done", text)

    def test_the_compat_stream_still_finishes(self):
        # The compat arm buffers the reply for screening before the first
        # frame, so there is no provider wait after the headers; the keepalive
        # thread must not corrupt the payload it does write.
        status, text = self._stream_text(
            "/v1/chat/completions",
            {
                "model": "companion",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello."}],
                "metadata": {"conversation_id": self.conversation["id"]},
            },
        )
        self.assertEqual(status, 200)
        self.assertIn('"finish_reason": "stop"', text)
        self.assertIn("data: [DONE]", text)
        self.assertNotIn("\x00", text)


if __name__ == "__main__":
    unittest.main()
