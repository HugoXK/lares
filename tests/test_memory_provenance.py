"""The memory provenance read (#511).

A relic already stores ``source_turn``; the turn trace already names the model
the turn ran on. This module drives the endpoint that joins the two, and pins
the rule the join must never break: a relic with no turn reports ``manual``
instead of inventing one, and another tenant's relic is a 404, not a guess.
"""

import unittest

from lares.app import App
from lares.auth import reset_principal, set_principal
from lares.decision import DecisionRecord, record_decision
from lares.memory import new_memory

TRACE_ID = "a" * 32


class MemoryProvenanceTests(unittest.TestCase):
    def setUp(self):
        self._principal = set_principal({"tenant_id": "default"})
        self.app = App()
        self.character = self.app.create_character({"name": "Ada"})
        self.conversation_id = "conv_provenance_1"
        self.app.repo.save_conversation(
            {
                "id": self.conversation_id,
                "character_id": self.character["id"],
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "default",
            }
        )
        self.user_message = {
            "id": "msg_provenance_1",
            "conversation_id": self.conversation_id,
            "role": "user",
            "text": "I take my coffee black",
            "turn": 1,
            "sequence": 2,
            "engine": None,
            "created_at": 1.0,
            "meta": {},
        }
        self.app.repo.append_message(self.user_message)

    def tearDown(self):
        reset_principal(self._principal)

    def _relic(self, **overrides):
        fields = dict(
            id="mem_provenance_1",
            kind="preference",
            text="the user takes coffee black",
            created_at=2.0,
            branch_id="main",
            source_turn=1,
            source_id=self.user_message["id"],
            meta={
                "character_id": self.character["id"],
                "user_id": "u1",
                "conversation_id": self.conversation_id,
            },
        )
        fields.update(overrides)
        memory = new_memory(**fields)
        self.app.repo.save_memory(memory)
        return memory

    def _trace(self, **attributes):
        self.app.repo.save_turn_trace(
            {
                "turn_id": "%s:1" % self.conversation_id,
                "trace_id": TRACE_ID,
                "tenant_id": "default",
                "user_id": "u1",
                "conversation_id": self.conversation_id,
                "turn": 1,
                "created_at": 2.0,
                "spans": [
                    {
                        "name": "chat.turn",
                        "span_id": "span_root",
                        "trace_id": TRACE_ID,
                        "started_at": 2.0,
                        "ended_at": 2.5,
                        "duration_ms": 500.0,
                        "status": "ok",
                        "attributes": dict(attributes),
                    }
                ],
            }
        )

    def _write_decision(self, subject, *, created_at, tenant_id="default"):
        decision = DecisionRecord.build(
            tenant_id=tenant_id,
            actor="api",
            action="memory_write",
            subject=subject,
            inputs={"script": "memory_write"},
            policy_version="policy-1",
            model_version="model-x",
            scores={},
            outcome="written",
            trace_id="c" * 32,
            created_at=created_at,
        )
        return record_decision(self.app.repo, decision)

    def test_provenance_names_the_write_decision(self):
        memory = self._relic()
        decision_id = self._write_decision(memory.id, created_at=7.25)
        # A newer decision for another subject must not be borrowed: the read
        # asks for this relic's subject, not for the newest decision overall.
        self._write_decision("mem_another_relic", created_at=9.5)

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertEqual(body["decision_id"], decision_id)
        self.assertEqual(body["decision_created_at"], 7.25)

    def test_no_decision_event_leaves_the_field_null(self):
        memory = self._relic()
        # A decision exists, but for someone else. Legacy rows, or a row whose
        # write predates the audit trail, must leave the id null rather than
        # naming the nearest decision; a read surface must not guess.
        self._write_decision("mem_another_relic", created_at=9.5)

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertIsNone(body["decision_id"])
        self.assertIsNone(body["decision_created_at"])
        self.assertEqual(body["provenance"], "turn")

    def test_a_decision_from_another_tenant_is_not_named(self):
        memory = self._relic()
        # The subject filter is global; the tenant check keeps a crafted or
        # colliding id from lending another tenant's audit record to this row.
        self._write_decision(memory.id, created_at=9.5, tenant_id="other")

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertIsNone(body["decision_id"])
        self.assertIsNone(body["decision_created_at"])

    def test_extracted_memory_resolves_its_turn_and_model(self):
        memory = self._relic()
        self._trace(models=["model-x"])

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertEqual(body["provenance"], "turn")
        self.assertEqual(body["source_turn"], 1)
        self.assertEqual(body["source_id"], "msg_provenance_1")
        self.assertEqual(body["turn"], "%s:1" % self.conversation_id)
        self.assertEqual(body["conversation_id"], self.conversation_id)
        self.assertEqual(body["model_version"], "model-x")
        self.assertNotIn("fixture_digest", body)
        self.assertEqual(body["kind"], "preference")
        self.assertEqual(body["text"], "the user takes coffee black")
        self.assertTrue(body["scope"])

    def test_a_turn_without_a_trace_names_no_model(self):
        # The turn is real, but nothing recorded which model ran it. The read
        # answers with the turn it can prove and leaves the model absent
        # rather than substituting the service's current model.
        memory = self._relic()

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertEqual(body["provenance"], "turn")
        self.assertEqual(body["turn"], "%s:1" % self.conversation_id)
        self.assertIsNone(body["model_version"])
        self.assertNotIn("fixture_digest", body)

    def test_manual_row_reports_manual_and_invents_nothing(self):
        memory = self._relic(
            id="mem_manual_1",
            source_turn=0,
            source_id=None,
            meta={"character_id": self.character["id"], "user_id": "u1"},
        )

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertEqual(body["provenance"], "manual")
        self.assertIsNone(body["source_turn"])
        self.assertIsNone(body["turn"])
        self.assertIsNone(body["conversation_id"])
        self.assertIsNone(body["model_version"])
        self.assertNotIn("fixture_digest", body)
        self.assertEqual(body["kind"], "preference")

    def test_provenance_publishes_no_fixture_digest_without_a_producer(self):
        # #536(b): no writer stamps the attribute, so the route must not offer
        # a field that can only ever be null.
        memory = self._relic()
        self._trace(models=["model-x"])

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertNotIn("fixture_digest", body)

    def test_a_rolled_back_relic_is_refused_not_named_as_a_foreign_conversation(self):
        # Security's repro on #511: an extraction-path relic (no declared
        # conversation) whose source message a rollback removed must not be
        # matched to a different conversation of the same character that
        # happens to own that turn number.
        memory = self._relic(
            meta={"character_id": self.character["id"], "user_id": "u1"}
        )
        other_conversation = "conv_provenance_2"
        self.app.repo.save_conversation(
            {
                "id": other_conversation,
                "character_id": self.character["id"],
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "default",
            }
        )
        self.app.repo.append_message(
            {
                "id": "msg_provenance_2",
                "conversation_id": other_conversation,
                "role": "user",
                "text": "a different thread",
                "turn": 1,
                "sequence": 2,
                "engine": None,
                "created_at": 1.0,
                "meta": {},
            }
        )
        self.app.repo.save_turn_trace(
            {
                "turn_id": "%s:1" % other_conversation,
                "trace_id": "b" * 32,
                "tenant_id": "default",
                "user_id": "u1",
                "conversation_id": other_conversation,
                "turn": 1,
                "created_at": 2.0,
                "spans": [
                    {
                        "name": "chat.turn",
                        "span_id": "span_other",
                        "trace_id": "b" * 32,
                        "started_at": 2.0,
                        "ended_at": 2.5,
                        "duration_ms": 500.0,
                        "status": "ok",
                        "attributes": {"models": ["model-other-user"]},
                    }
                ],
            }
        )
        self.app.rollback_conversation(self.conversation_id, {"to_turn": 0})

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        # The rollback tombstoned the relic. A tombstone is a refusal, not a
        # window (#536), so the read answers 404: the foreign conversation is
        # not named, and the refused text is not served either.
        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"]["code"], "not_found")
        self.assertNotIn("conversation_id", body)
        self.assertNotIn("text", body)

    def test_an_active_relic_whose_source_message_is_gone_names_no_conversation(self):
        # The source message is the only address. An active row whose message
        # was removed without a tombstone still answers, but names no
        # conversation, turn or model: a removed source message is not a
        # licence to pick whichever conversation owns that turn number (#511).
        memory = self._relic(
            meta={"character_id": self.character["id"], "user_id": "u1"}
        )
        self.app.repo.replace_messages(self.conversation_id, [])

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertEqual(body["provenance"], "turn")
        self.assertEqual(body["source_turn"], 1)
        self.assertIsNone(body["conversation_id"])
        self.assertIsNone(body["turn"])
        self.assertIsNone(body["model_version"])

    def test_a_quarantined_relic_is_refused(self):
        # Quarantine is a refusal too (#536), not a narrower text read: the
        # store hides these rows from unqualified reads, provenance included.
        memory = self._relic(id="mem_quarantined", status="quarantined")

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"]["code"], "not_found")
        self.assertNotIn("text", body)

    def test_a_trace_without_the_turn_span_names_no_model(self):
        # A synthetic trace whose first span is a retrieval call must not pass
        # that model off as the model the turn ran on; only chat.turn may.
        memory = self._relic()
        self.app.repo.save_turn_trace(
            {
                "turn_id": "%s:1" % self.conversation_id,
                "trace_id": TRACE_ID,
                "tenant_id": "default",
                "user_id": "u1",
                "conversation_id": self.conversation_id,
                "turn": 1,
                "created_at": 2.0,
                "spans": [
                    {
                        "name": "retrieval.search",
                        "span_id": "span_search",
                        "trace_id": TRACE_ID,
                        "started_at": 2.0,
                        "ended_at": 2.3,
                        "duration_ms": 300.0,
                        "status": "ok",
                        "attributes": {"models": ["embed-model"]},
                    }
                ],
            }
        )

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 200, body)
        self.assertEqual(body["turn"], "%s:1" % self.conversation_id)
        self.assertIsNone(body["model_version"])

    def test_a_non_numeric_source_turn_is_not_a_500(self):
        # #536: the read coerced `source_turn` with int(), so a corrupt row
        # raised and the route answered 500. A value that is not a turn number
        # cannot name a turn, so it is the route's documented not-found shape.
        memory = self._relic(id="mem_corrupt_turn", source_turn="keep-me")

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"]["code"], "not_found")

    def test_a_negative_source_turn_is_refused_not_read_as_manual(self):
        # Zero is the boundary that means "written by hand": a negative number
        # is not that boundary, it is a value no producer writes, so it must
        # not be silently reported as manual provenance.
        memory = self._relic(id="mem_negative_turn", source_turn=-1)

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"]["code"], "not_found")

    def test_a_boolean_source_turn_is_refused(self):
        # True == 1 in Python; a boolean is not a turn number and must not be
        # read as turn 1 of some conversation.
        memory = self._relic(id="mem_bool_turn", source_turn=True)

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )

        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"]["code"], "not_found")

    def test_unknown_memory_is_404(self):
        status, body = self.app.dispatch(
            "GET", "/v1/memories/mem_missing/provenance"
        )
        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"]["code"], "not_found")

    def test_other_tenant_memory_is_404(self):
        other = self.app.create_character({"name": "Elsewhere"})
        self.app.repo.save_character(
            {
                "id": other["id"],
                "name": "Elsewhere",
                "card": {"name": "Elsewhere"},
                "created_at": 1.0,
                "tenant_id": "other",
            }
        )
        memory = new_memory(
            "fact",
            "another tenant's secret",
            id="mem_other_tenant",
            created_at=2.0,
            meta={"character_id": other["id"], "user_id": "u2"},
        )
        self.app.repo.save_memory(memory)

        status, body = self.app.dispatch(
            "GET", "/v1/memories/%s/provenance" % memory.id
        )
        self.assertEqual(status, 404, body)
        self.assertEqual(body["error"]["code"], "not_found")


if __name__ == "__main__":
    unittest.main()
