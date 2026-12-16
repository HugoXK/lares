"""#29 follow-up: deterministic relationship transitions, guards, and audit."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from lares.relationship_policy import (
    DIMINISHING_FLOOR,
    MIN_TRANSITION_INTERVAL,
    REPAIR_WINDOW_SECONDS,
    TRANSITION_DELTAS,
    plan_transition,
)
from lares.repository import InMemoryRepository, SqliteRepository
from lares.service import App

ZERO = {"trust": 0.0, "intimacy": 0.0, "tension": 0.0}
STATE = {"trust": 0.38, "intimacy": 0.2, "tension": 0.2}


def event(kind, turn=1, at=1000.0, conv="c"):
    return {"type": kind, "source_turn": turn, "created_at": at,
            "conversation_id": conv, "delta_json": "{}"}


def plan(kind, events=(), *, now=1000.0, turn=1, conv="c", state=None, **kw):
    return plan_transition(kind, state or ZERO, list(events), now=now,
                           source_turn=turn, conversation_id=conv, **kw)


class TransitionPolicyTests(unittest.TestCase):
    def test_every_event_type_is_deterministic_and_table_driven(self):
        self.assertEqual(set(TRANSITION_DELTAS), {
            "promise_kept", "promise_broken", "vulnerability", "conflict",
            "repair", "boundary_violation", "milestone"})
        for kind in TRANSITION_DELTAS:
            args = ({"events": [event("conflict")], "now": 1600.0, "turn": 2,
                     "state": STATE} if kind == "repair" else {})
            first = plan(kind, **args)
            self.assertTrue(first.applied and all(
                abs(value) <= 1.0 for value in first.delta.values()), kind)
            self.assertEqual(first, plan(kind, **args))
        with self.assertRaises(ValueError):
            plan("not_an_event")

    def test_harm_and_repair_window_partial_restore(self):
        broken, harms = plan("promise_broken"), [event("promise_broken")]
        self.assertLess(broken.delta["trust"], 0.0)
        self.assertGreater(broken.delta["tension"], 0.0)
        repair = plan("repair", harms, now=1600.0, turn=2, state=STATE)
        self.assertTrue(repair.applied)
        self.assertTrue(0.0 < repair.delta["trust"] < 0.12)
        self.assertLess(repair.delta["tension"], 0.0)
        later = harms + [event("conflict", turn=2, at=1700.0)]
        self.assertTrue(plan("repair", later, now=1600.0, turn=3, state=STATE).applied)
        cases = (([event("vulnerability")], 1600.0, 2, STATE),
                 (harms + [event("repair", turn=2, at=1600.0)], 1700.0, 3, STATE),
                 (harms, 1600.0 + REPAIR_WINDOW_SECONDS + 1, 3, STATE),
                 ([event("conflict")], 1600.0, 2, ZERO))
        self.assertEqual([plan("repair", e, now=t, turn=n, state=s).reason
                          for e, t, n, s in cases], ["repair_not_applicable"] * 4)

    def test_diminishing_returns_harm_not_discounted_and_guards(self):
        second = plan("vulnerability", [event("vulnerability")], now=1600.0,
                      turn=2, min_interval=0.0)
        self.assertEqual((second.multiplier, round(second.delta["intimacy"], 6)),
                         (0.5, 0.03))
        self.assertAlmostEqual(second.delta["trust"], 0.01)
        harm = plan("conflict", [event("conflict", at=500.0),
                                 event("conflict", turn=2, at=550.0)],
                    now=600.0, turn=3, min_interval=0.0)
        self.assertEqual(harm.delta, {"trust": -0.06, "tension": 0.15})
        self.assertGreaterEqual(harm.multiplier, DIMINISHING_FLOOR)
        one = [event("milestone")]
        self.assertEqual([plan("milestone", one, now=at, turn=turn, conv=conv).reason
                          for at, turn, conv in (
                              (1000.0 + MIN_TRANSITION_INTERVAL - 1, 2, "c"),
                              (1000.0 + MIN_TRANSITION_INTERVAL, 3, "c"),
                              (5000.0, 1, "c"), (5000.0, 1, "other"))],
                         ["min_interval", "applied", "duplicate", "applied"])

    def test_hundred_turn_arc_stays_bounded_and_plans_repairs(self):
        repo, now, applied = InMemoryRepository(), 10000.0, []
        for turn in range(1, 101):
            now += 600.0
            kind = ("conflict" if turn % 20 == 5 else "repair" if turn % 20 == 7 else
                    "promise_kept" if turn % 5 == 0 else
                    "vulnerability" if turn % 3 == 0 else
                    "boundary_violation" if turn % 7 == 0 else "milestone")
            step, current = repo.apply_transition(
                "c1", "u1", kind, turn, conversation_id="conv_arc", now=now)
            if step.applied:
                applied.append(kind)
            self.assertTrue(all(0.0 <= current[d] <= 1.0
                                for d in ("trust", "intimacy", "tension")))
        self.assertGreater(len(applied), 40)
        self.assertTrue({"conflict", "repair"} <= set(applied))


class TransitionServiceTests(unittest.TestCase):
    def _make(self, repo):
        app = App(repository=repo)
        self.addCleanup(app.repo.close)
        cid = app.create_character({"card": {"name": "Aurelia",
                                             "system_prompt": "You are Aurelia."}})["id"]
        conv = app.create_conversation({"character_id": cid})["id"]
        app.repo.save_relationship({"character_id": cid, "user_id": "keeper",
            "trust": 0.5, "intimacy": 0.2, "tension": 0.0, "updated_at": 1000.0})
        return app, cid, conv

    def setUp(self):
        self.app, self.cid, self.conv = self._make(InMemoryRepository())

    def apply(self, kind, turn, now):
        return self.app.apply_relationship_event(
            self.cid, "keeper", kind, turn, conversation_id=self.conv, now=now)

    def decisions(self):
        return {row["payload"]["decision_id"]: row["payload"]
                for row in self.app.list_events(event_type="decision.recorded")
                if row["payload"]["action"] == "relationship_transition"}

    def test_applied_and_skipped_transitions_are_audited(self):
        broken = self.apply("promise_broken", 1, 1000.0)
        self.assertEqual((broken["applied"], round(broken["state"]["trust"], 6),
                          round(broken["state"]["tension"], 6)), (True, 0.38, 0.10))
        repair = self.apply("repair", 2, 1060.0)
        self.assertEqual((repair["applied"], round(repair["state"]["trust"], 6),
                          round(repair["state"]["tension"], 6)), (True, 0.48, 0.0))
        replay, soon = [self.apply("promise_broken", n, 1200.0) for n in (1, 3)]
        self.assertEqual([(r["applied"], r["reason"]) for r in (replay, soon)],
                         [(False, "duplicate"), (False, "min_interval")])
        events = self.app.repo.list_relationship_events(self.cid, "keeper")
        self.assertEqual([(e["type"], e["created_at"]) for e in events],
                         [("promise_broken", 1000.0), ("repair", 1060.0)])
        records = self.decisions()
        self.assertEqual(([records[r["decision_id"]]["outcome"] for r in
                           (broken, repair, replay, soon)],
                          records[broken["decision_id"]]["scores"]["delta_trust"]),
                         (["applied", "applied", "duplicate", "min_interval"], -0.12))

    def test_validation_rejects_bad_type_turn_and_foreign_conversation(self):
        other = self.app.create_character({"card": {"name": "Marek",
                                                    "system_prompt": "You are Marek."}})
        foreign = self.app.create_conversation({"character_id": other["id"]})
        cases = ({"event_type": "unknown", "source_turn": 1},
                 {"event_type": "milestone", "source_turn": -1},
                 {"event_type": "milestone", "source_turn": 1,
                  "conversation_id": foreign["id"]})
        for kwargs in cases:
            with self.assertRaises(Exception) as caught:
                self.app.apply_relationship_event(self.cid, "keeper", now=1000.0, **kwargs)
            self.assertEqual(getattr(caught.exception, "status", None), 400)
        self.assertEqual(self.app.repo.list_relationship_events(self.cid, "keeper"), [])

    def test_concurrent_calls_keep_turn_and_min_interval_guards(self):
        for factory in (InMemoryRepository, lambda: SqliteRepository(":memory:")):
            for turns in ((1, 1), (1, 2)):
                app, cid, conv = self._make(factory())
                barrier = threading.Barrier(2)

                def worker(turn):
                    barrier.wait(timeout=5)
                    return app.apply_relationship_event(
                        cid, "keeper", "vulnerability", turn,
                        conversation_id=conv, now=1000.0)

                with ThreadPoolExecutor(2) as pool:
                    futures = [pool.submit(worker, turn) for turn in turns]
                    results = [f.result(timeout=5) for f in futures]
                expected = "duplicate" if turns == (1, 1) else "min_interval"
                state = app.repo.get_relationship(cid, "keeper")
                events = app.repo.list_relationship_events(cid, "keeper")
                outcomes = sorted(row["payload"]["outcome"] for row in app.list_events(
                    event_type="decision.recorded")
                    if row["payload"]["action"] == "relationship_transition")
                self.assertEqual(
                    (sorted(r["applied"] for r in results),
                     sorted(r["reason"] for r in results), len(events),
                     round(state["trust"], 6), round(state["intimacy"], 6), outcomes),
                    ([False, True], ["applied", expected], 1, 0.52, 0.26,
                     ["applied", expected]))
