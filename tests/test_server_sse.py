"""P07b (#519): SSE frames carry a turn-scoped id, and a reconnect replays.

A dropped connection used to leave a streaming client with no cursor, so the
only recovery was to re-POST and generate a second turn. These tests pin the
cursor and the bounded process-local window that turns a reconnect into a
replay.
"""

import http.client
import json
import threading
import unittest

from lares.app import App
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

    def _request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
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

    def _stream(self, text, headers=None):
        return self._request(
            "POST",
            f"/v1/conversations/{self.conversation['id']}/messages?stream=1",
            {"text": text},
            headers=headers,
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

    def test_an_unknown_turn_id_is_404(self):
        ghost = f"{self.conversation['id']}:7"
        status, body, _ = self._stream(
            "ignored", headers={"Last-Event-ID": f"{ghost}:3"}
        )
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error"]["code"], "unknown_turn")
        self.assertEqual(self._messages(), [])


if __name__ == "__main__":
    unittest.main()
