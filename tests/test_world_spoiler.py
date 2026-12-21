"""The output-side knowledge guard on the generation paths (#30 P27g).

The detector and the hidden-fact read are pinned elsewhere; this pins the
wiring: which replies are scanned, what a hit does in each mode, what the
decision record carries, and that a blocked turn leaves nothing behind.
"""

import json
import unittest

from lares.app import ApiError, App
from lares.decision import DECISION_EVENT_TYPE
from lares.errors import LaresError

SECRET_TEXT = "The duke is dead."
FACTION_TEXT = "The guild paid the toll."
PRIVATE_TEXT = "Aurelia keeps a ledger under the floorboards."
PUBLIC_TEXT = "The river is frozen."


class _Gateway:
    """Answers with a fixed line, so the test decides what the reply states."""

    name = "fixed"

    def __init__(self, reply):
        self._reply = reply

    def reply(self, spec, memories, user_text, history=()):
        return self._reply

    def stream_reply(self, spec, memories, user_text, history=()):
        yield self._reply


class _DeltaGateway:
    """Streams a reply in pieces, so a leak can land in a later delta."""

    name = "delta"

    def __init__(self, deltas):
        self._deltas = list(deltas)

    def reply(self, spec, memories, user_text, history=()):
        return "".join(self._deltas)

    def stream_reply(self, spec, memories, user_text, history=()):
        yield from self._deltas


def boot(reply, *, guard="block", max_facts=500, know_secret=False):
    app = App(
        gateway=_Gateway(reply),
        world_spoiler_guard=guard,
        world_spoiler_max_facts=max_facts,
    )
    character = app.create_character(
        {"name": "Aurelia", "system_prompt": "You are Aurelia."}
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    app.repo.save_world({"id": "wld_a", "tenant_id": "default", "name": "Ashfall"})
    for fact_id, text, visibility in (
        ("f_public", PUBLIC_TEXT, "public"),
        ("f_faction", FACTION_TEXT, "faction"),
        ("f_private", PRIVATE_TEXT, "private"),
        ("f_secret", SECRET_TEXT, "secret"),
    ):
        app.repo.save_world_fact(
            {"id": fact_id, "world_id": "wld_a", "fact": text,
             "visibility": visibility, "valid_from": 0.0, "valid_to": None},
            tenant_id="default",
        )
    if know_secret:
        app.repo.save_character_knowledge({
            "character_id": character["id"], "fact_id": "f_secret",
            "knows": True, "source": "turn:1",
        })
    return app, character, conversation


def decisions(app):
    return [
        event["payload"]
        for event in app.repo.list_events(event_type=DECISION_EVENT_TYPE, limit=200)
        if event["payload"]["action"] == "world_spoiler"
    ]


def send(app, conversation):
    return app.post_message(conversation["id"], {"text": "What happened today?"})


class BlockTests(unittest.TestCase):
    def assert_withheld(self, text):
        app, _character, conversation = boot(text)
        with self.assertRaises(ApiError) as caught:
            send(app, conversation)
        error = caught.exception
        self.assertEqual((error.status, error.code), (422, "world_spoiler"))
        payload = json.dumps(error.to_payload(), ensure_ascii=False)
        for fact in (SECRET_TEXT, FACTION_TEXT, PRIVATE_TEXT):
            self.assertNotIn(fact, payload)
        for word in ("duke", "ledger", "floorboards", "guild"):
            self.assertNotIn(word, payload)
        # The turn is never stored, so a blocked reply cannot reach a later
        # prompt through the conversation history.
        roles = [row["role"] for row in app.repo.list_messages(conversation["id"])]
        self.assertNotIn("assistant", roles)
        return app

    def test_a_secret_fact_is_withheld(self):
        self.assert_withheld("They found the duke dead this morning.")

    def test_a_faction_fact_is_withheld(self):
        self.assert_withheld("Word is the guild paid the toll.")

    def test_a_private_fact_is_withheld(self):
        self.assert_withheld("She keeps her ledger under the floorboards.")

    def test_a_verbatim_quote_is_withheld(self):
        self.assert_withheld(SECRET_TEXT)

    def test_a_public_fact_is_delivered(self):
        app, _character, conversation = boot("The river froze overnight.")
        self.assertEqual(send(app, conversation)["reply"], "The river froze overnight.")

    def test_a_fact_the_character_knows_is_delivered(self):
        app, _character, conversation = boot(
            "They found the duke dead this morning.", know_secret=True
        )
        self.assertIn("duke", send(app, conversation)["reply"])

    def test_a_clean_reply_is_delivered_and_still_audited(self):
        app, _character, conversation = boot("The market was busy.")
        self.assertEqual(send(app, conversation)["reply"], "The market was busy.")
        record = decisions(app)[0]
        self.assertEqual(record["outcome"], "allowed")
        self.assertEqual(record["scores"]["hit_count"], 0.0)
        self.assertEqual(record["scores"]["hidden_count"], 3.0)


class ModeTests(unittest.TestCase):
    def test_audit_mode_delivers_and_records_the_hit(self):
        app, _character, conversation = boot(
            "They found the duke dead this morning.", guard="audit"
        )
        self.assertIn("duke", send(app, conversation)["reply"])
        record = decisions(app)[0]
        self.assertEqual(record["outcome"], "allowed")
        self.assertEqual(record["scores"]["hit_count"], 1.0)
        self.assertEqual(record["policy_version"], "p27-worldguard-v1/audit")

    def test_off_mode_reads_nothing_and_records_nothing(self):
        app, _character, conversation = boot(
            "They found the duke dead this morning.", guard="off"
        )
        self.assertIn("duke", send(app, conversation)["reply"])
        self.assertEqual(decisions(app), [])

    def test_an_unknown_mode_refuses_to_start(self):
        with self.assertRaises(ValueError):
            App(gateway=_Gateway("hi"), world_spoiler_guard="sometimes")
        with self.assertRaises(ValueError):
            App(gateway=_Gateway("hi"), world_spoiler_max_facts=0)

    def test_a_tenant_without_world_facts_pays_nothing(self):
        app = App(gateway=_Gateway("They found the duke dead this morning."))
        character = app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        self.assertIn("duke", send(app, conversation)["reply"])
        self.assertEqual(decisions(app), [])

    def test_a_truncated_scan_is_recorded_not_silent(self):
        app, _character, conversation = boot(
            "She keeps her ledger under the floorboards.", max_facts=1
        )
        self.assertIn("ledger", send(app, conversation)["reply"])
        scores = decisions(app)[0]["scores"]
        self.assertEqual((scores["hidden_count"], scores["scanned_count"]), (3.0, 1.0))

    def test_regenerate_is_guarded_too(self):
        app, _character, conversation = boot("The market was busy.")
        send(app, conversation)
        app.gateway = _Gateway("They found the duke dead this morning.")
        with self.assertRaises(ApiError) as caught:
            app.regenerate(conversation["id"], {})
        self.assertEqual(caught.exception.code, "world_spoiler")


class DecisionTests(unittest.TestCase):
    def test_the_record_carries_counts_and_ids_never_text(self):
        app, _character, conversation = boot("They found the duke dead this morning.")
        with self.assertRaises(ApiError):
            send(app, conversation)
        record = decisions(app)[0]
        self.assertEqual(record["outcome"], "blocked")
        self.assertEqual(record["scores"]["max_score"], 1.0)
        self.assertEqual(record["policy_version"], "p27-worldguard-v1/block")
        self.assertEqual(record["model_version"], "deterministic-v1")
        self.assertRegex(record["inputs_hash"], r"^[0-9a-f]{64}$")
        # Ids are opaque hex and may legitimately contain a short word as a
        # substring (e.g. "dead" inside a sha256 digest); raw text must never
        # appear in any human-readable field or any other value.
        document = json.dumps(
            {
                key: value
                for key, value in record.items()
                if key not in ("inputs_hash", "decision_id", "trace_id")
            },
            ensure_ascii=False,
        )
        for word in ("duke", "dead", "ledger", "guild", "floorboards"):
            self.assertNotIn(word, document)

    def test_a_streamed_leak_is_stopped_before_it_is_written(self):
        app, _character, conversation = boot("They found the duke dead this morning.")
        frames = list(
            app.stream_message(conversation["id"], {"text": "What happened?"}).events
        )
        written = "".join(
            frame.get("text", "") for frame in frames if frame["event"] == "chunk"
        )
        self.assertNotIn("duke", written)
        done = [frame for frame in frames if frame["event"] == "done"][0]["payload"]
        self.assertEqual(done["stored"], False)
        self.assertEqual(len(done["world_spoiler"]), 1)
        self.assertEqual(done["reply"], "")
        self.assertNotIn("duke", json.dumps(frames, ensure_ascii=False))
        self.assertEqual(decisions(app)[0]["outcome"], "blocked")
        roles = [row["role"] for row in app.repo.list_messages(conversation["id"])]
        self.assertNotIn("assistant", roles)

    def test_a_leak_in_a_later_delta_stops_the_stream_mid_reply(self):
        app, _character, conversation = boot("The market was busy.")
        app.gateway = _DeltaGateway([
            "The market was busy. ",
            "They found the duke dead this morning. ",
            "And then the lamps were lit.",
        ])
        frames = list(
            app.stream_message(conversation["id"], {"text": "What happened?"}).events
        )
        written = "".join(
            frame.get("text", "") for frame in frames if frame["event"] == "chunk"
        )
        self.assertIn("market", written)
        self.assertNotIn("duke", written)
        self.assertNotIn("lamps", written)
        done = [frame for frame in frames if frame["event"] == "done"][0]["payload"]
        self.assertEqual(done["reply"], "The market was busy. ")
        self.assertNotIn("duke", json.dumps(frames, ensure_ascii=False))
        self.assertEqual(len(decisions(app)), 1)

    def test_a_finalisation_only_hit_never_repeats_the_fact_in_done(self):
        # A fact the scanner did not see (the hidden set can grow while a turn
        # streams) is still caught by the authoritative finalisation scan; the
        # terminal payload must not repeat it.
        app, _character, conversation = boot("They found the duke dead this morning.")
        app._stream_spoiler_scanner = lambda _character_id: None
        frames = list(
            app.stream_message(conversation["id"], {"text": "What happened?"}).events
        )
        done = [frame for frame in frames if frame["event"] == "done"][0]["payload"]
        self.assertEqual(done["stored"], False)
        self.assertEqual(len(done["world_spoiler"]), 1)
        self.assertEqual(done["reply"], "")
        self.assertNotIn("duke", json.dumps(done, ensure_ascii=False))



class _FailingGateway(_Gateway):
    def stream_reply(self, spec, memories, user_text, history=()):
        yield "They found the duke dead this morning."
        raise ApiError(502, "model_error", "provider stream failed")


def compat_body(conversation):
    return {
        "model": "companion",
        "messages": [{"role": "user", "content": "What happened?"}],
        "metadata": {"conversation_id": conversation["id"]},
        "stream": True,
    }


class _ChunkedGateway(_Gateway):
    def stream_reply(self, spec, memories, user_text, history=()):
        yield "They found the duke dead "
        yield "this morning."


class CompatStreamTests(unittest.TestCase):
    def test_a_blocked_reply_is_refused_before_the_first_delta(self):
        app, character, conversation = boot("They found the duke dead this morning.")
        app.openai_models["companion"] = character["id"]
        with self.assertRaises(LaresError) as caught:
            app.open_chat_completions_stream(compat_body(conversation), {})
        error = caught.exception
        self.assertEqual((error.status, error.code), (422, "world_spoiler"))
        self.assertNotIn("duke", json.dumps(error.extra, ensure_ascii=False))
        roles = [row["role"] for row in app.repo.list_messages(conversation["id"])]
        self.assertNotIn("assistant", roles)
        self.assertEqual(decisions(app)[0]["outcome"], "blocked")

    def test_a_provider_error_settlement_keeps_the_502(self):
        app, character, conversation = boot("unused")
        app.gateway = _FailingGateway("unused")
        app.openai_models["companion"] = character["id"]
        with self.assertRaises(LaresError) as caught:
            app.open_chat_completions_stream(compat_body(conversation), {})
        self.assertEqual((caught.exception.status, caught.exception.code), (502, "model_error"))
        self.assertEqual(decisions(app)[0]["outcome"], "blocked")

    def test_an_aborted_settlement_keeps_the_abort(self):
        app, character, conversation = boot("unused")
        app.gateway = _ChunkedGateway("unused")
        app.openai_models["companion"] = character["id"]
        checks = []

        def abort_check():
            checks.append(1)
            return len(checks) >= 2

        handle = app.open_chat_completions_stream(
            compat_body(conversation), {}, abort_check=abort_check
        )
        self.assertTrue(handle.meta["aborted"])
        self.assertEqual(list(handle.events), [])
        self.assertEqual(decisions(app)[0]["outcome"], "blocked")


if __name__ == "__main__":
    unittest.main()
