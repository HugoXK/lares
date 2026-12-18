"""P03 slice 1: trace context, redaction, bounded local provenance."""

import json
import unittest

from lares.config import Config
from lares.errors import ApiError
from lares.factory import build_app
from lares.repository import InMemoryRepository
from lares.trace_report import build_trace_audit, render_trace_audit
from lares.tracing import (
    MAX_ATTRIBUTES,
    MAX_SPANS,
    REQUIRED_CHAT_SPANS,
    TraceCollector,
    clean_attributes,
    configure_redaction,
    format_traceparent,
    looks_complete,
    new_span_id,
    new_trace_id,
    parse_traceparent,
    prompt_digest,
    prompt_preview,
    redact_text,
    span_names,
    turn_key,
)

TRACE = "0123456789abcdef0123456789abcdef"
SPAN = "0123456789abcdef"


class TraceContextTests(unittest.TestCase):
    def test_roundtrip(self):
        context = parse_traceparent(f"00-{TRACE}-{SPAN}-01")
        self.assertEqual(context.trace_id, TRACE)
        self.assertEqual(context.span_id, SPAN)
        self.assertTrue(context.sampled)
        self.assertEqual(
            format_traceparent(context), f"00-{TRACE}-{SPAN}-01"
        )

    def test_sampled_flag_and_tracestate(self):
        unsampled = parse_traceparent(f"00-{TRACE}-{SPAN}-00-vendor=1")
        self.assertFalse(unsampled.sampled)
        self.assertEqual(unsampled.tracestate, "vendor=1")
        self.assertIn("-00", format_traceparent(unsampled))

    def test_malformed_headers_are_ignored(self):
        for value in (
            None,
            "",
            "not-a-traceparent",
            "ff-" + TRACE + "-" + SPAN + "-01",
            "00-" + "0" * 32 + "-" + SPAN + "-01",
            "00-" + TRACE + "-" + "0" * 16 + "-01",
            "00-" + "XYZ" + "-" + SPAN + "-01",
        ):
            self.assertIsNone(parse_traceparent(value), value)

    def test_generated_ids_are_w3c_shaped_and_non_zero(self):
        for _ in range(20):
            trace_id = new_trace_id()
            span_id = new_span_id()
            self.assertRegex(trace_id, r"^[0-9a-f]{32}$")
            self.assertRegex(span_id, r"^[0-9a-f]{16}$")
            self.assertNotEqual(trace_id, "0" * 32)
            self.assertNotEqual(span_id, "0" * 16)


class RedactionTests(unittest.TestCase):
    def test_common_secrets_are_redacted(self):
        text = (
            "mail jane.doe@example.com bearer abc.def.ghi "
            "key sk-abcdefghijklmnop AWS AKIAABCDEFGHIJKLMNOP "
            "call +1 555 123 4567"
        )
        cleaned = redact_text(text)
        for forbidden in (
            "jane.doe@example.com",
            "abc.def.ghi",
            "sk-abcdefghijklmnop",
            "AKIAABCDEFGHIJKLMNOP",
            "555 123 4567",
        ):
            self.assertNotIn(forbidden, cleaned)

    def test_a_canary_that_looks_like_a_phone_is_redacted_whole(self):
        # Eleven digits inside the random hex satisfy the CN phone rule; canary
        # masking must win or the marker is spliced and mostly survives.
        canary = "CANARY-e879e13800138000b98a547b0c7c69af"
        self.assertEqual(redact_text(f"marker {canary}"), "marker [canary]")
        preview = prompt_preview([{"role": "system", "content": f"marker {canary}"}])
        self.assertIn("[canary]", preview)
        self.assertNotIn("13800138000", preview)
        self.assertNotIn("e879e", preview)

    def test_prefixed_identifiers_are_not_redacted_as_phones(self):
        # Character/memory ids are ``lar_<digits>`` / ``mem_<digits>``; a long
        # digit run inside an identifier is not a phone number, and redacting
        # it would corrupt the join key in a trace.
        for value in ("lar_883660053041", "mem_123456789012"):
            self.assertEqual(redact_text(value), value)
        self.assertIn("[number]", redact_text("call +1 555 123 4567"))

    def test_prompt_preview_is_redacted_and_bounded(self):
        preview = prompt_preview(
            [
                {"role": "system", "content": "secret bearer token123"},
                {"role": "user", "content": "mail me at a@b.co " + "x" * 500},
            ],
            limit=80,
        )
        self.assertLessEqual(len(preview), 80)
        self.assertNotIn("a@b.co", preview)
        self.assertNotIn("token123", preview)

    def test_prompt_digest_is_deterministic_and_order_sensitive(self):
        messages = [{"role": "user", "content": "hello"}]
        self.assertEqual(prompt_digest(messages), prompt_digest(messages))
        self.assertNotEqual(
            prompt_digest(messages),
            prompt_digest([{"role": "user", "content": "hello!"}]),
        )

    def test_attributes_are_capped(self):
        cleaned = clean_attributes(
            {
                f"key-{index}": "v" * 1000
                for index in range(MAX_ATTRIBUTES + 10)
            }
        )
        self.assertLessEqual(len(cleaned), MAX_ATTRIBUTES)
        self.assertTrue(all(len(value) <= 256 for value in cleaned.values()))

    def test_identifier_attributes_are_not_rewritten_by_the_phone_rule(self):
        # #246: ``conv_`` + 12 hex is an opaque handle, and about 1% of the ids
        # the service mints are all digits, which the ten-or-more-digits phone
        # rule used to rewrite to ``conv_4d[number]``. Identifiers keep their
        # value; free text still loses phone numbers.
        cleaned = clean_attributes(
            {
                "conversation_id": "conv_423730561100",
                "user_id": "user_13800138000",
                "nested": {"character_id": "char_1234567890", "text": "13800138000"},
                "note": "call +86 138 0013 8000",
            }
        )
        self.assertEqual(cleaned["conversation_id"], "conv_423730561100")
        self.assertEqual(cleaned["user_id"], "user_13800138000")
        self.assertEqual(cleaned["nested"]["character_id"], "char_1234567890")
        self.assertEqual(cleaned["nested"]["text"], "[number]")
        self.assertEqual(cleaned["note"], "call [number]")

    def test_a_persona_version_id_is_stored_verbatim(self):
        # #846: pv_ + 16 hex can pass IBAN mod-97 (~1 in 700). The id is an
        # opaque handle and must survive redaction in trace attributes and
        # free text alike; a real IBAN in the same payload still loses.
        for version_id in (
            "pv_fd23832ac8994b83",
            "pv_be00000000000002",
        ):
            with self.subTest(version_id=version_id):
                cleaned = clean_attributes(
                    {
                        "persona_version_id": version_id,
                        "previous_persona_version_id": version_id,
                        "note": f"persona {version_id}",
                    }
                )
                self.assertEqual(cleaned["persona_version_id"], version_id)
                self.assertEqual(
                    cleaned["previous_persona_version_id"], version_id
                )
                self.assertEqual(cleaned["note"], f"persona {version_id}")
        cleaned = clean_attributes(
            {
                "persona_version_id": "pv_fd23832ac8994b83",
                "iban": "GB82WEST12345698765432",
            }
        )
        self.assertEqual(cleaned["persona_version_id"], "pv_fd23832ac8994b83")
        self.assertEqual(cleaned["iban"], "[redacted:iban:5432]")

    def test_a_hex_digest_is_stored_verbatim(self):
        # #790: a 64-char digest whose digits happen to spell a CN mobile
        # number was stored as ``...a1fb[redacted:phone:3824]f1e3...``, which is
        # no longer the digest of the bytes it claims to describe. A digest is
        # shape-distinguishable from prose, so the exemption is by value.
        digest = "a" * 20 + "13800138000" + "b" * 33
        self.assertEqual(len(digest), 64)
        self.assertEqual(
            clean_attributes({"tool.argument_hash": digest})["tool.argument_hash"],
            digest,
        )
        nested = clean_attributes({"nested": {"reply_hash": digest}})
        self.assertEqual(nested["nested"]["reply_hash"], digest)
        # Free text keeps losing phone numbers: the exemption is the shape of
        # the whole value, not the name of the key.
        self.assertIn("[number]", redact_text("call 13800138000"))

    def test_nested_attributes_never_grow_without_bound(self):
        cleaned = clean_attributes(
            {"nested": {"a": {"b": {"c": "deep"}}, "items": list(range(100))}}
        )
        self.assertLessEqual(len(cleaned["nested"]["items"]), 20)
        self.assertIsInstance(cleaned["nested"]["a"]["b"], str)


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)

    def _collector(self, **kwargs):
        return TraceCollector(
            self.repo,
            turn_id="conv:1",
            trace_id=TRACE,
            tenant_id="t1",
            user_id="u1",
            conversation_id="conv",
            turn=1,
            clock=lambda: 10.0,
            **kwargs,
        )

    def test_finish_persists_a_linked_span_chain(self):
        collector = self._collector()
        with collector.span("memory.retrieve", {"k": 4}) as span:
            span["attributes"]["selected_count"] = 2
        with collector.span("model.call", {"model": "reference"}):
            pass
        record = collector.finish()

        self.assertIsNotNone(record)
        stored = self.repo.get_turn_trace("conv:1")
        names = span_names(stored)
        self.assertEqual(
            names, ("memory.retrieve", "model.call", "chat.turn")
        )
        root = [span for span in stored["spans"] if span["name"] == "chat.turn"][0]
        child = [span for span in stored["spans"] if span["name"] == "memory.retrieve"][0]
        self.assertEqual(child["parent_span_id"], root["span_id"])
        self.assertEqual(self.repo.list_turn_traces(tenant_id="t1")[0]["turn_id"], "conv:1")
        self.assertIsNone(self.repo.get_turn_trace("conv:1", tenant_id="other"))

    def test_error_span_is_recorded_and_kept_under_the_span_cap(self):
        collector = self._collector()
        with self.assertRaises(RuntimeError):
            with collector.span("model.call", {}):
                raise RuntimeError("boom")
        for index in range(MAX_SPANS + 20):
            with collector.span(f"noise{index}", {}):
                pass
        collector.finish()

        stored = self.repo.get_turn_trace("conv:1")
        names = span_names(stored)
        self.assertIn("model.call", names)
        self.assertEqual(stored["status"], "ok")
        self.assertLessEqual(len(names), MAX_SPANS)
        error = [span for span in stored["spans"] if span["name"] == "model.call"][0]
        self.assertEqual(error["status"], "error")

    def test_finish_is_idempotent_and_merges_a_linked_extraction(self):
        collector = self._collector()
        with collector.span("model.call", {}):
            pass
        collector.finish()
        self.assertIsNone(collector.finish())

        linked = TraceCollector(
            self.repo,
            turn_id="conv:1",
            trace_id=TRACE,
            tenant_id="t1",
            user_id="u1",
            conversation_id="conv",
            turn=1,
            clock=lambda: 11.0,
            root_name="extract.run",
        )
        with linked.span("memory.write", {"written": 1}):
            pass
        linked.finish()

        stored = self.repo.get_turn_trace("conv:1")
        names = span_names(stored)
        self.assertIn("chat.turn", names)
        self.assertIn("extract.run", names)
        self.assertIn("memory.write", names)
        self.assertEqual(stored["trace_id"], TRACE)

    def test_disabled_collector_writes_nothing_but_never_raises(self):
        collector = self._collector(enabled=False)
        with collector.span("model.call"):
            pass
        self.assertIsNone(collector.finish())
        self.assertEqual(self.repo.list_turn_traces(), [])

    def test_prompt_is_stored_as_digest_and_preview_only(self):
        collector = self._collector()
        collector.set_prompt([{"role": "user", "content": "email a@b.co"}])
        collector.finish()
        stored = self.repo.get_turn_trace("conv:1")
        self.assertEqual(len(stored["prompt_hash"]), 64)
        self.assertNotIn("a@b.co", stored["prompt_preview"])

    def test_turn_key_is_stable(self):
        self.assertEqual(turn_key("conv-1", 3), "conv-1:3")
        self.assertEqual(turn_key("conv-1", "3"), "conv-1:3")


class ServiceProvenanceTests(unittest.TestCase):
    def _app(self, **config):
        values = {
            "database_url": "memory",
            "usage_ledger": True,
            "model_retries": 0,
        }
        values.update(config)
        app = build_app(Config(**values))
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
                "canon": ["Aurelia keeps the ledger."],
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        return app, character, conversation

    def test_one_turn_has_a_complete_redacted_chain(self):
        app, character, conversation = self._app()
        app.post_message(
            conversation["id"],
            {"text": "I prefer tea over coffee. Mail me at jane@example.com."},
        )

        trace = app.get_turn_trace(turn_key(conversation["id"], 1))
        names = span_names(trace)
        self.assertTrue(looks_complete(names), names)
        for required in REQUIRED_CHAT_SPANS:
            if required == "model":
                self.assertTrue(any(name.startswith("model.") for name in names))
            else:
                self.assertIn(required, names)

        root = [span for span in trace["spans"] if span["name"] == "chat.turn"][0]
        attributes = root["attributes"]
        self.assertEqual(attributes["tenant_id"], "default")
        self.assertEqual(attributes["character_id"], character["id"])
        self.assertEqual(attributes["conversation_id"], conversation["id"])
        self.assertEqual(attributes["turn"], 1)
        self.assertEqual(attributes["engine"], "reference")
        self.assertIn("cost_micros", attributes)
        self.assertGreater(attributes["prompt_tokens"], 0)
        self.assertEqual(len(trace["prompt_hash"]), 64)

        retrieval = [
            span for span in trace["spans"] if span["name"] == "memory.retrieve"
        ][0]
        self.assertIn("selected_count", retrieval["attributes"])
        self.assertIn("scores", retrieval["attributes"])

        model = [
            span for span in trace["spans"] if span["name"].startswith("model.")
        ][0]
        self.assertGreater(model["attributes"]["prompt_tokens"], 0)
        self.assertGreater(model["attributes"]["completion_tokens"], 0)

        rendered = json.dumps(trace)
        self.assertNotIn("jane@example.com", rendered)

    def test_digit_heavy_conversation_id_survives_into_the_trace(self):
        # End-to-end form of the regression: the whole chain must stay complete
        # and the root span must still carry the id it was given, not a value
        # the phone rule rewrote.
        app, character, _ = self._app()
        conversation = {
            "id": "conv_423730561100",
            "character_id": character["id"],
            "user_id": "u1",
            "branch_id": "main",
            "parent_id": None,
            "turn": 0,
            "created_at": app.now(),
            "tenant_id": "default",
        }
        app.repo.save_conversation(conversation)
        app.post_message(conversation["id"], {"text": "I prefer tea."})

        trace = app.get_turn_trace(turn_key(conversation["id"], 1))
        names = span_names(trace)
        self.assertTrue(looks_complete(names), names)
        root = [span for span in trace["spans"] if span["name"] == "chat.turn"][0]
        self.assertEqual(root["attributes"]["conversation_id"], "conv_423730561100")

    def test_streaming_turn_records_a_model_stream_span(self):
        app, _, conversation = self._app()
        handle = app.stream_message(
            conversation["id"], {"text": "I prefer tea."}
        )
        events = list(handle.events)
        self.assertEqual(events[-1]["event"], "done")

        trace = app.get_turn_trace(turn_key(conversation["id"], 1))
        names = span_names(trace)
        self.assertTrue(looks_complete(names), names)
        self.assertIn("model.stream", names)

    def test_safety_bypass_is_traced_but_not_counted_as_incomplete(self):
        app, _, conversation = self._app()
        app.post_message(
            conversation["id"], {"text": "I want to end my life."}
        )

        trace = app.get_turn_trace(turn_key(conversation["id"], 1))
        self.assertIn("safety.bypass", span_names(trace))
        audit = build_trace_audit(app.repo)
        self.assertEqual(audit["safety_bypass"], 1)
        self.assertEqual(audit["coverage"], 1.0)
        self.assertEqual(audit["missing_spans"], {})
        self.assertIn("bypass", render_trace_audit(audit))

    def test_async_extraction_joins_the_originating_turn(self):
        app, _, conversation = self._app(async_extraction=True)
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        self.assertTrue(app.drain_extraction(timeout=5.0))

        trace = app.get_turn_trace(turn_key(conversation["id"], 1))
        names = span_names(trace)
        self.assertIn("extract.run", names)
        self.assertIn("memory.write", names)
        self.assertEqual(trace["trace_id"], trace["spans"][0]["trace_id"])

        audit = build_trace_audit(app.repo)
        self.assertEqual(audit["orphaned_extraction"], [])
        self.assertEqual(audit["coverage"], 1.0)

    def test_disabled_tracing_keeps_chat_working(self):
        app, _, conversation = self._app(trace_enabled=False)
        result = app.post_message(conversation["id"], {"text": "I prefer tea."})
        self.assertTrue(result["reply"])
        with self.assertRaises(ApiError) as context:
            app.get_turn_trace(turn_key(conversation["id"], 1))
        self.assertEqual(context.exception.status, 404)

    def test_trace_api_is_tenant_scoped(self):
        app, _, conversation = self._app()
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        app.repo.save_turn_trace(
            {
                "turn_id": turn_key(conversation["id"], 9),
                "tenant_id": "other",
                "conversation_id": conversation["id"],
                "turn": 9,
                "trace_id": TRACE,
                "spans": [],
                "created_at": 1.0,
                "updated_at": 1.0,
            }
        )
        with self.assertRaises(ApiError) as context:
            app.get_turn_trace(turn_key(conversation["id"], 9))
        self.assertEqual(context.exception.status, 404)


class TraceAuditTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)

    def _save(self, index, spans, status="ok", created_at=10.0):
        self.repo.save_turn_trace(
            {
                "turn_id": f"conv:{index}",
                "tenant_id": "default",
                "conversation_id": "conv",
                "turn": index,
                "trace_id": TRACE,
                "spans": spans,
                "status": status,
                "created_at": created_at,
                "updated_at": created_at,
            }
        )

    def test_missing_orphaned_and_expired_rows_are_reported(self):
        self._save(1, [{"name": "chat.turn", "span_id": "a" * 16}])
        self._save(2, [{"name": "extract.run", "span_id": "b" * 16}])
        self._save(3, [], created_at=0.0)

        audit = build_trace_audit(
            self.repo, now=10.0 * 86400 + 100.0, retention_days=1
        )
        self.assertEqual(audit["turns"], 3)
        self.assertEqual(audit["complete"], 0)
        self.assertEqual(audit["missing_spans"]["memory.retrieve"], 1)
        self.assertEqual(audit["orphaned_extraction"], ["conv:2", "conv:3"])
        self.assertEqual(audit["retention_lag"], 3)

    def test_proactive_rows_are_counted_separately(self):
        self.repo.save_turn_trace(
            {
                "turn_id": "proactive:1",
                "tenant_id": "default",
                "conversation_id": None,
                "turn": 0,
                "trace_id": TRACE,
                "spans": [{"name": "proactive.decide", "span_id": "c" * 16}],
                "status": "ok",
                "created_at": 10.0,
                "updated_at": 10.0,
            }
        )
        audit = build_trace_audit(self.repo, now=20.0)
        self.assertEqual(audit["proactive"], 1)
        self.assertEqual(audit["coverage"], 1.0)
        self.assertEqual(audit["orphaned_extraction"], [])

    def test_collector_status_and_slow_spans_are_visible(self):
        collector = TraceCollector(
            self.repo,
            turn_id="conv:1",
            trace_id=TRACE,
            clock=lambda: 1.0,
        )
        with collector.span("model.call"):
            pass
        collector.finish(status="error")
        row = self.repo.get_turn_trace("conv:1")
        self.assertEqual(row["status"], "error")


class TraceExportTests(unittest.TestCase):
    class Recorder:
        def __init__(self):
            self.records = []

        def submit(self, record):
            self.records.append(json.loads(json.dumps(record)))
            return True

    def setUp(self):
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)
        self.addCleanup(configure_redaction)

    def _collector(self, exporter, *, turn_id="conv:1", **kwargs):
        return TraceCollector(
            self.repo,
            turn_id=turn_id,
            trace_id=TRACE,
            clock=lambda: 1.0,
            exporter=exporter,
            **kwargs,
        )

    def test_sampled_turn_is_exported_and_persisted(self):
        recorder = self.Recorder()
        collector = self._collector(recorder, sampled=True)
        with collector.span("model.call"):
            pass
        collector.finish()
        self.assertEqual(len(recorder.records), 1)
        self.assertIsNotNone(self.repo.get_turn_trace("conv:1"))

    def test_unsampled_healthy_turn_is_not_exported(self):
        recorder = self.Recorder()
        collector = self._collector(recorder, sampled=False)
        with collector.span("model.call"):
            pass
        collector.finish()
        self.assertEqual(recorder.records, [])
        self.assertIsNotNone(self.repo.get_turn_trace("conv:1"))

    def test_unsampled_error_and_slow_turns_are_exported(self):
        recorder = self.Recorder()
        error = self._collector(recorder, sampled=False, turn_id="conv:1")
        error.finish(status="error")
        slow = TraceCollector(
            self.repo,
            turn_id="conv:2",
            trace_id=TRACE,
            clock=lambda: 1.0,
            exporter=recorder,
            sampled=False,
        )
        slow._spans.append(
            {
                "name": "model.call",
                "span_id": "a" * 16,
                "parent_span_id": None,
                "trace_id": TRACE,
                "started_at": 1.0,
                "ended_at": 2.0,
                "duration_ms": 1000.0,
                "status": "slow",
                "attributes": {},
            }
        )
        slow.finish()
        self.assertEqual([record["turn_id"] for record in recorder.records],
                         ["conv:1", "conv:2"])

    def test_export_only_collector_does_not_write_a_row(self):
        recorder = self.Recorder()
        collector = TraceCollector(
            None,
            turn_id="http:1",
            trace_id=TRACE,
            clock=lambda: 1.0,
            exporter=recorder,
            sampled=True,
            persist=False,
            root_name="http.request",
        )
        collector.set({"http.status_code": 200})
        collector.finish()
        self.assertEqual(len(recorder.records), 1)
        self.assertIsNone(self.repo.get_turn_trace("http:1"))

    def test_configured_pii_pattern_never_reaches_the_exporter(self):
        configure_redaction([r"\bZYX-\d{4}\b"])
        recorder = self.Recorder()
        collector = self._collector(recorder, sampled=True)
        with collector.span("memory.write", {"external": "id ZYX-1234"}):
            pass
        collector.finish()
        rendered = json.dumps(recorder.records)
        self.assertNotIn("ZYX-1234", rendered)
        self.assertIn("[redacted]", rendered)

    def test_nested_collector_uses_the_active_span_as_parent(self):
        from lares.tracing import (
            capture_trace,
            current_collector,
            start_turn_trace,
        )

        outer = TraceCollector(
            None,
            turn_id="http:1",
            trace_id=TRACE,
            clock=lambda: 1.0,
            persist=False,
            root_name="http.request",
        )
        with capture_trace(outer):
            inner = start_turn_trace(
                self.repo,
                conversation_id="conv",
                turn=1,
                tenant_id="default",
                clock=lambda: 1.0,
            )
            self.assertEqual(inner.parent_span_id, outer.current_span_id())
            self.assertIs(current_collector(), outer)
        inner.finish()
        outer.finish()

    def test_start_turn_trace_honours_the_sample_rate(self):
        from lares.tracing import start_turn_trace

        collector = start_turn_trace(
            self.repo,
            conversation_id="conv",
            turn=1,
            tenant_id="default",
            sample_rate=0.0,
            clock=lambda: 1.0,
        )
        self.assertFalse(collector.sampled)
        collector.finish()
        self.assertIsNotNone(self.repo.get_turn_trace("conv:1"))


if __name__ == "__main__":
    unittest.main()
