"""#29 follow-up: deterministic relationship transitions, guards, and audit."""

import unittest

from lares.relationship_policy import (
    DIMINISHING_FLOOR,
    MIN_TRANSITION_INTERVAL,
    REPAIR_WINDOW_SECONDS,
    TRANSITION_DELTAS,
    plan_transition,
)
from lares.repository import InMemoryRepository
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
            with self.subTest(kind=kind):
                args = ({"events": [event("conflict")], "now": 1600.0, "turn": 2,
                         "state": STATE} if kind == "repair" else {})
                first = plan(kind, **args)
                self.assertTrue(first.applied)
                self.assertEqual(first, plan(kind, **args))
                self.assertTrue(all(abs(v) <= 1.0 for v in first.delta.values()))
        with self.assertRaises(ValueError):
            plan("not_an_event")

    def test_harm_and_repair_window_partial_restore(self):
        broken = plan("promise_broken")
        self.assertLess(broken.delta["trust"], 0.0)
        self.assertGreater(broken.delta["tension"], 0.0)
        harms = [event("promise_broken")]
        repair = plan("repair", harms, now=1600.0, turn=2, state=STATE)
        self.assertTrue(repair.applied)
        self.assertTrue(0.0 < repair.delta["trust"] < 0.12)
        self.assertLess(repair.delta["tension"], 0.0)
        for events, at, turn, state in (
            ([event("vulnerability")], 1600.0, 2, STATE),
            (harms + [event("repair", turn=2, at=1600.0)], 1700.0, 3, STATE),
            (harms, 1600.0 + REPAIR_WINDOW_SECONDS + 1, 3, STATE),
            ([event("conflict")], 1600.0, 2, ZERO),
        ):
            with self.subTest(events=events, at=at):
                self.assertEqual(plan("repair", events, now=at, turn=turn,
                                      state=state).reason,
                                 "repair_not_applicable")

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
        self.assertEqual(plan("milestone", one,
                              now=1000.0 + MIN_TRANSITION_INTERVAL - 1,
                              turn=2).reason, "min_interval")
        self.assertTrue(plan("milestone", one,
                             now=1000.0 + MIN_TRANSITION_INTERVAL, turn=3).applied)
        self.assertEqual(plan("milestone", one, now=5000.0, turn=1).reason,
                         "duplicate")
        self.assertTrue(plan("milestone", one, now=5000.0, turn=1,
                             conv="other").applied)

    def test_hundred_turn_arc_stays_bounded_and_plans_repairs(self):
        repo, now, applied = InMemoryRepository(), 10000.0, []
        for turn in range(1, 101):
            now += 600.0
            kind = ("conflict" if turn % 20 == 5 else
                    "repair" if turn % 20 == 7 else
                    "promise_kept" if turn % 5 == 0 else
                    "vulnerability" if turn % 3 == 0 else
                    "boundary_violation" if turn % 7 == 0 else "milestone")
            state = repo.get_relationship("c1", "u1") or dict(ZERO)
            step = plan_transition(
                kind, state, repo.list_relationship_events("c1", "u1"),
                now=now, source_turn=turn, conversation_id="conv_arc")
            if step.applied:
                repo.apply_event("c1", "u1", kind, step.delta, source_turn=turn,
                                 conversation_id="conv_arc", now=now)
                applied.append(kind)
            current = repo.get_relationship("c1", "u1") or dict(ZERO)
            for dimension in ("trust", "intimacy", "tension"):
                self.assertTrue(0.0 <= current[dimension] <= 1.0)
        self.assertGreater(len(applied), 40)
        self.assertTrue({"conflict", "repair"} <= set(applied))


class TransitionServiceTests(unittest.TestCase):
    def setUp(self):
        self.app = App()
        self.addCleanup(self.app.repo.close)
        self.cid = self.app.create_character(
            {"card": {"name": "Aurelia", "system_prompt": "You are Aurelia."}}
        )["id"]
        self.conv = self.app.create_conversation({"character_id": self.cid})["id"]
        self.app.repo.save_relationship({
            "character_id": self.cid, "user_id": "keeper", "trust": 0.5,
            "intimacy": 0.2, "tension": 0.0, "updated_at": 1000.0})

    def apply(self, kind, turn, now):
        return self.app.apply_relationship_event(
            self.cid, "keeper", kind, turn, conversation_id=self.conv, now=now)

    def decisions(self):
        return {row["payload"]["decision_id"]: row["payload"]
                for row in self.app.list_events(event_type="decision.recorded")
                if row["payload"]["action"] == "relationship_transition"}

    def test_applied_and_skipped_transitions_are_audited(self):
        broken = self.apply("promise_broken", 1, 1000.0)
        self.assertTrue(broken["applied"])
        self.assertAlmostEqual(broken["state"]["trust"], 0.38)
        self.assertAlmostEqual(broken["state"]["tension"], 0.10)
        repair = self.apply("repair", 2, 1060.0)
        self.assertTrue(repair["applied"])
        self.assertAlmostEqual(repair["state"]["trust"], 0.48)
        self.assertAlmostEqual(repair["state"]["tension"], 0.0)
        replay = self.apply("promise_broken", 1, 1200.0)
        soon = self.apply("promise_broken", 3, 1200.0)
        self.assertEqual(
            [(r["applied"], r["reason"]) for r in (replay, soon)],
            [(False, "duplicate"), (False, "min_interval")])
        events = self.app.repo.list_relationship_events(self.cid, "keeper")
        self.assertEqual([e["type"] for e in events], ["promise_broken", "repair"])
        self.assertEqual([e["created_at"] for e in events], [1000.0, 1060.0])
        records = self.decisions()
        self.assertEqual(records[broken["decision_id"]]["outcome"], "applied")
        self.assertEqual(
            records[broken["decision_id"]]["scores"]["delta_trust"], -0.12)
        self.assertEqual(records[repair["decision_id"]]["outcome"], "applied")
        self.assertEqual(records[replay["decision_id"]]["outcome"], "duplicate")
        self.assertEqual(records[soon["decision_id"]]["outcome"], "min_interval")

    def test_validation_rejects_bad_type_turn_and_foreign_conversation(self):
        other = self.app.create_character(
            {"card": {"name": "Marek", "system_prompt": "You are Marek."}})
        foreign = self.app.create_conversation({"character_id": other["id"]})
        for kwargs in (
            {"event_type": "unknown", "source_turn": 1},
            {"event_type": "milestone", "source_turn": -1},
            {"event_type": "milestone", "source_turn": 1,
             "conversation_id": foreign["id"]},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(Exception) as caught:
                    self.app.apply_relationship_event(
                        self.cid, "keeper", now=1000.0, **kwargs)
                self.assertEqual(getattr(caught.exception, "status", None), 400)
        self.assertEqual(
            self.app.repo.list_relationship_events(self.cid, "keeper"), [])


if __name__ == "__main__":
    unittest.main()
