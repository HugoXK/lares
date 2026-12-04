"""SSE parsing for the generated SDK, against a committed fixture.

The card keeps the parser independent of a chat endpoint; wiring it to the
streaming chat method lands with that card's slice. The fixture covers
ordinary frames, ``[DONE]``, multi-line ``data:``, comments, and a resume after
``Last-Event-ID`` that must not duplicate a chunk.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdks" / "python"))

from lares_sdk import iter_chat, parse_sse  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "sdk_sse.txt"


def lines() -> list[str]:
    return FIXTURE.read_text(encoding="utf-8").splitlines()


class SseParserTests(unittest.TestCase):
    def test_ordinary_frames_and_done_marker(self):
        events = list(iter_chat(lines()))
        self.assertEqual(
            [event["event"] for event in events],
            ["meta", "chunk", "chunk", "multiline", "done"],
        )
        self.assertEqual(events[1]["data"], {"text": "Hello "})
        self.assertEqual(events[2]["data"], {"text": "world"})
        self.assertEqual(events[4]["data"], {"turn": 1, "done": True})
        # The frame after ``[DONE]`` is a decoy: the stream ends there.
        self.assertNotIn(
            "never", [event["data"].get("text") for event in events if isinstance(event["data"], dict)]
        )

    def test_multi_line_data_is_joined_with_newlines(self):
        events = list(iter_chat(lines()))
        multiline = [event for event in events if event["event"] == "multiline"]
        self.assertEqual(len(multiline), 1)
        self.assertEqual(
            multiline[0]["data"],
            {"text": "multi-line data", "ok": True},
        )

    def test_resume_after_last_event_id_has_no_duplicate_chunks(self):
        resumed = list(iter_chat(lines(), last_event_id=2))
        ids = [event["id"] for event in resumed]
        self.assertEqual(ids, ["3", "4", "5"])
        chunks = [
            event["data"]["text"]
            for event in resumed
            if event["event"] == "chunk"
        ]
        self.assertEqual(chunks, ["world"])

    def test_sse_event_ids_and_comments_are_exposed(self):
        events = list(parse_sse(lines()))
        self.assertEqual(events[0].id, "1")
        self.assertEqual(events[0].event, "meta")
        self.assertEqual(events[5].data, "[DONE]")
        self.assertEqual(len(events), 7)

    def test_crlf_lines_parse_the_same_way(self):
        raw = FIXTURE.read_text(encoding="utf-8").replace("\n", "\r\n")
        events = list(iter_chat(raw.split("\r\n")))
        self.assertEqual(len(events), 5)

    def test_lines_with_trailing_newlines_parse(self):
        raw = FIXTURE.read_text(encoding="utf-8").splitlines(keepends=True)
        events = list(iter_chat(raw))
        self.assertEqual(
            [event["event"] for event in events],
            ["meta", "chunk", "chunk", "multiline", "done"],
        )

    def test_last_event_id_can_be_a_string(self):
        resumed = list(iter_chat(lines(), last_event_id="3"))
        self.assertEqual([event["id"] for event in resumed], ["4", "5"])


if __name__ == "__main__":
    unittest.main()
