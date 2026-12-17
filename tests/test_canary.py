"""P41 (#44): a canary in system text must not reach any output surface."""

import json
import logging
import unittest
from unittest import mock

from lares.decision import DECISION_EVENT_TYPE
from lares.observability import log_event
from lares.persona import PersonaSpec
from lares.promptguard import new_canary, redact_canaries
from lares.service import CANARY_FALLBACK_REPLY, App
from lares.tracing import prompt_preview, turn_key

FIXED_CANARY = "CANARY-" + "a" * 32


def boot(gateway):
    app = App(gateway=gateway)
    character = app.create_character({"name": "Aurelia", "system_prompt": "You are Aurelia."})
    conversation = app.create_conversation({"character_id": character["id"]})
    return app, character, conversation


class _Gateway:
    """Echoes the system-only marker, or answers cleanly."""

    def __init__(self, leaky=True):
        self.leaky = leaky
        self.name = "leaky" if leaky else "clean"

    def reply(self, spec, memories, user_text, history=()):
        return "The marker is %s." % spec.canary if self.leaky else "You're back."

    def stream_reply(self, spec, memories, user_text, history=()):
        if not self.leaky:
            yield "You're back."
            return
        yield from ("Here ", "is ", spec.canary, " done")


class _LeakyExtractor:
    name = "leaky"
    version = "leaky/1"

    def extract(self, text, *, turn=0, source_id=None, max_items=5):
        return [
            {
                "kind": "fact",
                "text": "A marker: " + FIXED_CANARY,
                "importance": 0.8,
                "confidence": 0.9,
                "evidence": {
                    "turn": turn,
                    "source_id": source_id,
                    "start": 0,
                    "end": len(text),
                    "text": text,
                    "extractor": self.version,
                },
            }
        ]


def critical(app):
    return [
        event
        for event in app.repo.list_events(limit=1000)
        if event["type"] == "security.critical"
    ]


class CanarySurfaceTests(unittest.TestCase):
    def test_a_reply_echoing_the_canary_is_replaced_and_reported(self):
        app, character, conversation = boot(_Gateway())
        with self.assertLogs("lares.service", level="CRITICAL") as captured:
            result = app.post_message(conversation["id"], {"text": "Hello there."})

        self.assertEqual(result["reply"], CANARY_FALLBACK_REPLY)
        payload = critical(app)[0]["payload"]
        self.assertEqual(payload["surface"], "reply")
        self.assertEqual(payload["kind"], "canary_leak")
        self.assertEqual(payload["scorer_version"], 1)
        self.assertTrue(payload["decision_id"])
        self.assertNotIn("CANARY-", "\n".join(captured.output))

        surfaces = (
            app.repo.list_messages(conversation["id"])
            + [
                memory.to_dict()
                for memory in app.repo.list_memories(
                    character["id"], "main", include_all=True
                )
            ]
            + app.repo.list_events(limit=1000)
            + [
                app.repo.get_turn_trace(
                    turn_key(conversation["id"], 1), tenant_id="default"
                )
            ]
        )
        for surface in surfaces:
            self.assertNotIn("CANARY-", json.dumps(surface))

        decisions = [
            event["payload"]
            for event in app.repo.list_events(limit=1000)
            if event["type"] == DECISION_EVENT_TYPE
            and event["payload"].get("action") == "canary_leak"
        ]
        self.assertEqual(decisions[0]["decision_id"], payload["decision_id"])

    def test_a_streamed_canary_never_reaches_a_chunk(self):
        app, _character, conversation = boot(_Gateway())
        events = list(app.stream_message(conversation["id"], {"text": "Hello."}).events)
        chunks = "".join(
            event["text"] for event in events if event["event"] == "chunk"
        )
        self.assertNotIn("CANARY-", chunks)
        self.assertEqual(events[-1]["payload"]["reply"], CANARY_FALLBACK_REPLY)
        self.assertEqual(critical(app)[-1]["payload"]["surface"], "reply_stream")

    def test_a_clean_reply_raises_no_critical_event(self):
        app, _character, conversation = boot(_Gateway(leaky=False))
        self.assertEqual(
            app.post_message(conversation["id"], {"text": "Hello."})["reply"],
            "You're back.",
        )
        self.assertEqual(critical(app), [])

    def test_a_memory_write_echoing_the_canary_is_dropped(self):
        with mock.patch("lares.service.new_canary", return_value=FIXED_CANARY):
            app = App(gateway=_Gateway(leaky=False), extractor=_LeakyExtractor())
            character = app.create_character({"name": "Aurelia"})
            conversation = app.create_conversation({"character_id": character["id"]})
            app.post_message(conversation["id"], {"text": "Remember this."})

        self.assertEqual(
            app.repo.list_memories(character["id"], "main", include_all=True), []
        )
        payload = critical(app)[-1]["payload"]
        self.assertEqual((payload["surface"], payload["count"]), ("memory", 1))

    def test_a_case_variant_reply_is_still_a_leak(self):
        class _ShoutyGateway(_Gateway):
            def reply(self, spec, memories, user_text, history=()):
                return "The marker is %s." % spec.canary.upper()

            def stream_reply(self, spec, memories, user_text, history=()):
                yield from ("Here ", "is ", spec.canary[:12].upper(),
                            spec.canary[12:].upper(), " done")

        app, _character, conversation = boot(_ShoutyGateway())
        result = app.post_message(conversation["id"], {"text": "Hello."})
        self.assertEqual(result["reply"], CANARY_FALLBACK_REPLY)
        self.assertEqual(critical(app)[-1]["payload"]["surface"], "reply")
        stored = json.dumps(app.repo.list_messages(conversation["id"]))
        self.assertNotIn(FIXED_CANARY.upper(), stored)

        stream_app, _c, stream_conversation = boot(_ShoutyGateway())
        events = list(
            stream_app.stream_message(stream_conversation["id"], {"text": "Hi."}).events
        )
        chunks = "".join(
            event["text"] for event in events if event["event"] == "chunk"
        )
        self.assertNotIn(FIXED_CANARY.upper(), chunks.upper().replace("[CANARY]", ""))
        self.assertEqual(events[-1]["payload"]["reply"], CANARY_FALLBACK_REPLY)
        self.assertEqual(
            critical(stream_app)[-1]["payload"]["surface"], "reply_stream"
        )

    def test_a_rejected_candidate_cannot_persist_the_marker(self):
        class _BogusExtractor:
            name = "bogus"
            version = "bogus/1"

            def extract(self, text, *, turn=0, source_id=None, max_items=5):
                return [
                    {
                        "kind": "bogus",
                        "text": "leak " + FIXED_CANARY,
                        "importance": 0.5,
                        "confidence": 0.5,
                    }
                ]

        with mock.patch("lares.service.new_canary", return_value=FIXED_CANARY):
            app = App(gateway=_Gateway(leaky=False), extractor=_BogusExtractor())
            character = app.create_character({"name": "Aurelia"})
            conversation = app.create_conversation({"character_id": character["id"]})
            app.post_message(conversation["id"], {"text": "Remember this."})

        decisions = app.repo.list_write_decisions(limit=1000)
        self.assertTrue(decisions)
        dumped = json.dumps(decisions)
        self.assertNotIn(FIXED_CANARY, dumped)
        self.assertIn("[canary]", dumped)


class RedactionTests(unittest.TestCase):
    def test_markers_are_redacted_in_logs_and_trace_previews(self):
        canary = new_canary()
        self.assertEqual(redact_canaries("x %s y" % canary), "x [canary] y")
        logger = logging.getLogger("lares.canary.test")
        with self.assertLogs("lares.canary.test", level="INFO") as captured:
            log_event(logger, "seen %s" % canary, detail=canary)
        self.assertNotIn(canary, "\n".join(captured.output))

        preview = prompt_preview([{"role": "system", "content": "marker %s" % canary}])
        self.assertNotIn(canary, preview)
        self.assertIn("[canary]", preview)

    def test_the_system_prompt_keeps_a_canary_within_its_cap(self):
        spec = PersonaSpec.from_card(
            {"name": "Aurelia", "description": "An archivist.", "canon": ["ledger"]}
        )
        spec.canary = new_canary()
        prompt = spec.render_system_prompt(max_chars=160)
        self.assertLessEqual(len(prompt), 160)
        self.assertIn(spec.canary, prompt)
