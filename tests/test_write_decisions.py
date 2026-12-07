"""P09a: the write-decision log and supersede-on-flip (#11)."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.errors import BadRequest
from lares.memory import new_memory, plan_writes
from lares.repository import InMemoryRepository, SqliteRepository

T1 = 1_700_000_000.0


class DecisionPlanTests(unittest.TestCase):
    def test_new_candidate_records_a_written_decision_with_scores(self):
        plan = plan_writes(
            [],
            [{"kind": "fact", "text": "The keeper lives in Munich.",
              "importance": 0.8, "confidence": 0.9}],
            created_at=T1,
        )
        self.assertEqual(len(plan.writes), 1)
        decision = plan.decisions[0]
        self.assertEqual(decision.action, "written")
        self.assertEqual(decision.reason_code, "new")
        self.assertEqual(decision.memory_id, plan.writes[0].id)
        self.assertEqual(decision.scores["importance"], 0.8)
        self.assertEqual(decision.scores["confidence"], 0.9)

    def test_duplicate_records_skipped_exact(self):
        existing = new_memory("fact", "The keeper lives in Munich.", created_at=T1)
        plan = plan_writes(
            [existing],
            [{"kind": "fact", "text": "The keeper lives in Munich."}],
            created_at=T1 + 1,
        )
        self.assertEqual(plan.writes, [])
        decision = plan.decisions[0]
        self.assertEqual(decision.action, "skipped")
        self.assertEqual(decision.reason_code, "duplicate_exact")
        self.assertEqual(decision.memory_id, existing.id)
        self.assertEqual(decision.scores["overlap"], 1.0)

    def test_rejected_candidates_never_reach_the_store(self):
        repo = InMemoryRepository()
        plan = plan_writes(
            [],
            [
                {"kind": "fact", "text": "   "},
                {"kind": "not-a-kind", "text": "The keeper lives in Munich."},
                {"kind": "fact", "text": "Score out of range.", "importance": 2.0},
                {"kind": "fact", "text": "Bad event time.", "event_time": "soon"},
            ],
            created_at=T1,
        )
        self.assertEqual(plan.writes, [])
        self.assertEqual(
            [decision.action for decision in plan.decisions], ["rejected"] * 4
        )
        self.assertEqual(
            [decision.reason_code for decision in plan.decisions],
            [
                "empty_text",
                "unknown_kind",
                "score_out_of_range",
                "event_time_not_numeric",
            ],
        )
        for decision in plan.decisions:
            self.assertIsNone(decision.memory_id)
        self.assertEqual(repo.list_memories(include_all=True), [])

    def test_event_time_before_the_contradicted_window_is_rejected_not_raised(self):
        old = new_memory("preference", "I like tea.", created_at=T1)
        plan = plan_writes(
            [old],
            [
                {
                    "kind": "preference",
                    "text": "I hate tea.",
                    "event_time": T1 - 3_600,
                }
            ],
            created_at=T1 + 10,
        )
        self.assertEqual(plan.writes, [])
        self.assertEqual(plan.superseded, [])
        self.assertEqual(old.status, "active")
        self.assertIsNone(old.valid_to)
        decision = plan.decisions[0]
        self.assertEqual(decision.action, "rejected")
        self.assertEqual(decision.reason_code, "event_time_before_window")
        self.assertEqual(decision.scores["window_start"], T1)
        self.assertEqual(decision.scores["event_time"], T1 - 3_600)

    def test_two_contradictions_in_one_batch_land_one_and_reject_the_other(self):
        """The second candidate must not raise on the window the first closed."""

        old = new_memory("preference", "I like tea.", created_at=T1)
        plan = plan_writes(
            [old],
            [
                {
                    "kind": "preference",
                    "text": "I hate tea.",
                    "event_time": T1 + 100,
                },
                {
                    "kind": "preference",
                    "text": "I dislike tea.",
                    "event_time": T1 + 200,
                },
            ],
            created_at=T1 + 10,
        )
        self.assertEqual([memory.text for memory in plan.writes], ["I hate tea."])
        self.assertEqual(
            [memory.status for memory in plan.superseded], ["superseded"]
        )
        self.assertEqual([memory.id for memory in plan.superseded], [old.id])
        self.assertEqual(old.valid_to, T1 + 100)
        actions = [decision.action for decision in plan.decisions]
        self.assertEqual(actions.count("superseded"), 1)
        rejected = [d for d in plan.decisions if d.action == "rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0].reason_code, "event_time_before_window")
        self.assertEqual(rejected[0].text, "I dislike tea.")
        # The first candidate closed the window at T1+100; the second would
        # have had to re-close it at T1+200, which the guard refuses.
        self.assertEqual(rejected[0].scores["window_end"], T1 + 100)
        self.assertEqual(rejected[0].scores["closing_at"], T1 + 200)

    def test_contradicting_a_future_dated_relic_closes_an_empty_window(self):
        old = new_memory(
            "preference", "I like tea.", created_at=T1, event_time=T1 + 1_000
        )
        plan = plan_writes(
            [old],
            [{"kind": "preference", "text": "I hate tea."}],
            created_at=T1 + 10,
        )
        self.assertEqual([memory.id for memory in plan.superseded], [old.id])
        self.assertEqual(old.valid_to, old.valid_from)
        self.assertFalse(old.is_valid_at(old.valid_from))
        supersede = [d for d in plan.decisions if d.action == "superseded"][0]
        self.assertTrue(supersede.scores["clamped"])

    def test_preference_flip_supersedes_and_links_provenance(self):
        old = new_memory("preference", "I like tea.", created_at=T1)
        plan = plan_writes(
            [old],
            [{"kind": "preference", "text": "I hate tea.", "importance": 0.8}],
            created_at=T1 + 10,
        )
        new = plan.writes[0]
        self.assertEqual([memory.id for memory in plan.superseded], [old.id])
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.meta["superseded_by"], new.id)
        self.assertEqual(old.meta["supersede_reason"], "contradiction")
        self.assertEqual(new.meta["contradicts"], [old.id])
        supersede = [d for d in plan.decisions if d.action == "superseded"][0]
        self.assertEqual(supersede.memory_id, old.id)
        self.assertEqual(supersede.supersedes, new.id)
        self.assertEqual(supersede.reason_code, "preference_flip")
        written = [d for d in plan.decisions if d.action == "written"][0]
        self.assertEqual(written.reason_code, "contradiction")
        self.assertEqual(written.supersedes, old.id)

    def test_pinned_relic_is_never_auto_superseded(self):
        pinned = new_memory(
            "preference", "I like tea.", created_at=T1, meta={"pinned": True}
        )
        plan = plan_writes(
            [pinned],
            [{"kind": "preference", "text": "I hate tea.", "importance": 0.8}],
            created_at=T1 + 10,
        )
        self.assertEqual(plan.superseded, [])
        self.assertEqual(pinned.status, "active")
        self.assertIsNone(pinned.valid_to)
        self.assertEqual(len(plan.writes), 1)
        written = [d for d in plan.decisions if d.action == "written"][0]
        self.assertEqual(written.reason_code, "pinned_retained")

    def test_user_correction_overrides_a_pinned_relic(self):
        pinned = new_memory(
            "fact",
            "The keeper lives in Munich.",
            created_at=T1,
            meta={"pinned": True},
        )
        plan = plan_writes(
            [pinned],
            [
                {
                    "kind": "fact",
                    "text": "The keeper lives in Berlin.",
                    "importance": 0.9,
                    "corrects_id": pinned.id,
                    "trust_tier": "user_confirmed",
                    "explicit_correction": True,
                }
            ],
            created_at=T1 + 10,
        )
        self.assertEqual([memory.id for memory in plan.superseded], [pinned.id])
        self.assertEqual(pinned.status, "superseded")
        supersede = [d for d in plan.decisions if d.action == "superseded"][0]
        self.assertEqual(supersede.reason_code, "user_correction")

    def test_automatic_extraction_cannot_correct_a_pinned_relic(self):
        pinned = new_memory(
            "fact", "The keeper lives in Munich.", created_at=T1,
            meta={"pinned": True},
        )
        plan = plan_writes(
            [pinned],
            [
                {
                    "kind": "fact",
                    "text": "The keeper lives in Berlin.",
                    "corrects_id": pinned.id,
                    "trust_tier": "extracted",
                    "explicit_correction": True,
                }
            ],
            created_at=T1 + 10,
        )
        self.assertEqual(plan.superseded, [])
        self.assertEqual(pinned.status, "active")


class DecisionStoreTests(unittest.TestCase):
    def test_decision_roundtrips_with_scores_and_tenant_filter(self):
        for name, repo in (
            ("inmemory", InMemoryRepository()),
            ("sqlite", SqliteRepository(":memory:")),
        ):
            with self.subTest(adapter=name):
                recorded = repo.save_write_decision(
                    {
                        "tenant_id": "alpha",
                        "action": "written",
                        "reason_code": "new",
                        "text": "The keeper lives in Munich.",
                        "scores": {"importance": 0.8},
                        "source_turn": 7,
                    }
                )
                repo.save_write_decision(
                    {
                        "tenant_id": "beta",
                        "action": "rejected",
                        "reason_code": "empty_text",
                        "text": "",
                    }
                )
                rows = repo.list_write_decisions(tenant_id="alpha")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["id"], recorded["id"])
                self.assertEqual(rows[0]["scores"], {"importance": 0.8})
                self.assertEqual(rows[0]["source_turn"], 7)
                self.assertEqual(
                    sorted(row["action"] for row in repo.list_write_decisions()),
                    ["rejected", "written"],
                )
                self.assertEqual(
                    [row["action"] for row in repo.list_write_decisions(action="rejected")],
                    ["rejected"],
                )
                with self.assertRaises(BadRequest):
                    repo.save_write_decision(
                        {"action": "maybe", "reason_code": "new", "text": "x"}
                    )
                with self.assertRaises(BadRequest):
                    repo.save_write_decision(
                        {"action": "written", "reason_code": "", "text": "x"}
                    )
                if name == "sqlite":
                    repo.close()


class DecisionServiceTests(unittest.TestCase):
    def test_chat_turn_records_every_admission_outcome(self):
        from test_app import make_app

        app, character, conversation = make_app()
        app.post_message(conversation["id"], {"text": "I like tea."})
        app.post_message(conversation["id"], {"text": "I hate tea."})

        rows = app.repo.list_write_decisions(tenant_id="default")
        actions = {row["action"] for row in rows}
        self.assertTrue({"written", "superseded"} <= actions)
        flip = [row for row in rows if row["reason_code"] == "preference_flip"]
        self.assertEqual(len(flip), 1)
        self.assertEqual(flip[0]["source_turn"], 2)
        self.assertEqual(
            sorted(row["text"] for row in rows if row["action"] == "written"),
            ["I hate tea.", "I like tea."],
        )

    def test_a_pre_dated_contradiction_is_refused_without_failing_the_turn(self):
        from test_app import make_app

        class PreDatedExtractor:
            name = "pre-dated"
            version = "pre-dated/1"

            def __init__(self):
                self.calls = 0

            def extract(self, text, *, turn=0, source_id=None, max_items=5):
                self.calls += 1
                evidence = {
                    "turn": turn,
                    "source_id": source_id,
                    "start": 0,
                    "end": len(text),
                    "text": text,
                    "extractor": self.version,
                }
                if "hate" in text.lower():
                    return [
                        {
                            "kind": "preference",
                            "text": "I hate tea.",
                            "event_time": T1 - 3_600,
                            "evidence": evidence,
                        }
                    ]
                return [
                    {
                        "kind": "preference",
                        "text": "I like tea.",
                        "evidence": evidence,
                    }
                ]

        app, character, conversation = make_app(
            extractor=PreDatedExtractor(), clock=lambda: T1
        )
        app.post_message(conversation["id"], {"text": "I like tea."})
        result = app.post_message(conversation["id"], {"text": "I hate tea."})
        self.assertTrue(result["reply"])
        stored = app.repo.list_memories(character["id"], "main")
        self.assertEqual([memory.text for memory in stored], ["I like tea."])
        self.assertEqual([memory.status for memory in stored], ["active"])
        rejected = app.repo.list_write_decisions(action="rejected")
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["reason_code"], "event_time_before_window")
        self.assertEqual(rejected[0]["conversation_id"], conversation["id"])
        self.assertEqual(rejected[0]["user_id"], conversation["user_id"])


class DecisionCliTests(unittest.TestCase):
    def test_audit_writes_reads_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            url = "sqlite:///" + os.path.join(tmp, "lares.db")
            repo = SqliteRepository(os.path.join(tmp, "lares.db"))
            repo.save_write_decision(
                {
                    "tenant_id": "alpha",
                    "action": "superseded",
                    "reason_code": "preference_flip",
                    "text": "I like tea.",
                    "scores": {"valid_to": T1},
                }
            )
            repo.close()
            out = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": url}, clear=False
            ), contextlib.redirect_stdout(out):
                code = cli.main(["audit", "writes", "--tenant", "alpha", "--json"])
            self.assertEqual(code, 0)
            rows = json.loads(out.getvalue())
            self.assertEqual(rows[0]["reason_code"], "preference_flip")
            self.assertEqual(rows[0]["scores"], {"valid_to": T1})

    def test_audit_writes_json_is_empty_without_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            url = "sqlite:///" + os.path.join(tmp, "lares.db")
            out = io.StringIO()
            with patch.dict(
                os.environ, {"LARES_DATABASE_URL": url}, clear=False
            ), contextlib.redirect_stdout(out):
                code = cli.main(["audit", "writes", "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.getvalue()), [])


if __name__ == "__main__":
    unittest.main()
