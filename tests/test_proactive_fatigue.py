import unittest

from lares.proactive import (
    DEFAULT_FATIGUE_THRESHOLD,
    Candidate,
    Decision,
    FatigueState,
    decay,
    decide,
    fatigue_after_send,
    select,
)


def candidate(kind="nudge", gain=2.0):
    return Candidate(kind, gain, 1.0, 0.1, 0.1, scheduled_at=0.0)


class FatigueModelTests(unittest.TestCase):
    def test_state_records_score_and_timestamp(self):
        state = FatigueState(score=0.4, updated_at=100.0)
        self.assertEqual(state.score, 0.4)
        self.assertEqual(state.updated_at, 100.0)

    def test_decay_is_deterministic_for_the_same_clock(self):
        state = FatigueState(score=0.8, updated_at=43200.0)
        self.assertEqual(decay(state, 47200.0), decay(state, 47200.0))

    def test_decay_is_monotone_in_time(self):
        state = FatigueState(score=0.8, updated_at=0.0)
        early = decay(state, 3600.0)
        late = decay(state, 86400.0)
        self.assertLessEqual(late, early)
        self.assertLessEqual(early, state.score)
        self.assertLess(late, early)  # it actually moves, not a constant

    def test_decay_stays_in_range_on_huge_and_rewound_clocks(self):
        state = FatigueState(score=0.3, updated_at=43200.0)
        self.assertGreaterEqual(decay(state, 10**9), 0.0)
        self.assertLessEqual(decay(state, 0.0), state.score)

    def test_send_increments_and_clamps_to_one(self):
        state = FatigueState(score=0.5, updated_at=0.0)
        sent = fatigue_after_send(state, 0.0, increment=0.75)
        self.assertEqual(sent.score, 1.0)
        self.assertEqual(sent.updated_at, 0.0)

    def test_fatigue_after_send_decays_first(self):
        state = FatigueState(score=0.8, updated_at=0.0)
        sent = fatigue_after_send(state, 86400.0, increment=0.25)
        self.assertLess(sent.score, 0.55)  # a quiet day removed most of the charge
        self.assertGreater(sent.score, 0.25)


class ThresholdBoundaryTests(unittest.TestCase):
    def test_just_below_threshold_still_sends(self):
        fatigue = FatigueState(score=DEFAULT_FATIGUE_THRESHOLD - 1e-9, updated_at=0.0)
        decisions = decide([candidate()], 43200.0, fatigue=fatigue)
        self.assertEqual([d.reason for d in decisions], ["selected"])

    def test_at_threshold_is_fatigued_and_payload_carries_the_value(self):
        fatigue = FatigueState(score=DEFAULT_FATIGUE_THRESHOLD, updated_at=43200.0)
        decisions = decide([candidate()], 43200.0, fatigue=fatigue)
        self.assertEqual(len(decisions), 1)
        decision = decisions[0]
        self.assertIsInstance(decision, Decision)
        self.assertEqual(decision.reason, "fatigued")
        self.assertEqual(decision.fatigue, DEFAULT_FATIGUE_THRESHOLD)
        self.assertEqual(decision.candidate_kind, "nudge")


class MuteSnoozeTests(unittest.TestCase):
    def test_mute_wins_over_high_utility_and_open_budget(self):
        decisions = decide(
            [candidate(gain=50.0)], 43200.0, mute_until=47200.0, sent_today=0, max_per_day=10
        )
        self.assertEqual([d.reason for d in decisions], ["muted"])
        self.assertEqual(decisions[0].mute_until, 47200.0)

    def test_elapsed_mute_lapses_lazily_and_the_same_input_sends(self):
        muted = decide([candidate(gain=50.0)], 43200.0, mute_until=43199.0)
        self.assertEqual([d.reason for d in muted], ["selected"])
        self.assertIsNone(muted[0].mute_until)  # elapsed value is reported as unset

    def test_snooze_uses_its_own_reason(self):
        decisions = decide([candidate()], 43200.0, snooze_until=47200.0)
        self.assertEqual([d.reason for d in decisions], ["snoozed"])
        self.assertEqual(decisions[0].snooze_until, 47200.0)


class DecisionOrderTests(unittest.TestCase):
    def test_opt_out_short_circuits_everything(self):
        decisions = decide([candidate(), candidate(kind="recap")], 43200.0, opt_in=False)
        self.assertEqual([d.reason for d in decisions], ["opt_out", "opt_out"])

    def test_quiet_hours_reason_is_explicit(self):
        decisions = decide([candidate()], 23 * 3600.0, quiet=(22, 8))
        self.assertEqual([d.reason for d in decisions], ["quiet_hours"])
        self.assertTrue(decisions[0].quiet)

    def test_budget_limits_selected_then_reports_budget(self):
        decisions = decide(
            [candidate(gain=5.0), candidate(gain=4.0)], 43200.0, sent_today=1, max_per_day=2
        )
        self.assertEqual([d.reason for d in decisions], ["selected", "budget"])

    def test_gap_blocks_before_threshold(self):
        decisions = decide([candidate()], 43200.0, last_sent_at=42800.0, min_gap=3600.0)
        self.assertEqual([d.reason for d in decisions], ["gap"])

    def test_low_utility_is_named_threshold(self):
        decisions = decide([candidate(gain=-5.0)], 43200.0)
        self.assertEqual([d.reason for d in decisions], ["threshold"])

    def test_one_decision_per_candidate(self):
        decisions = decide([candidate(), candidate(kind="recap")], 43200.0)
        self.assertEqual(len(decisions), 2)
        self.assertEqual({d.reason for d in decisions}, {"selected"})


class SelectBackCompatTests(unittest.TestCase):
    def test_select_returns_candidates_only(self):
        chosen = select([candidate()], 43200.0)
        self.assertEqual(len(chosen), 1)
        self.assertIsInstance(chosen[0], Candidate)

    def test_select_honours_mute(self):
        self.assertEqual(select([candidate()], 43200.0, mute_until=45200.0), [])

    def test_select_honours_fatigue(self):
        fatigue = FatigueState(score=1.0, updated_at=43200.0)
        self.assertEqual(select([candidate()], 43200.0, fatigue=fatigue), [])

    def test_select_quiet_and_opt_out_unchanged(self):
        self.assertEqual(select([candidate()], 23 * 3600.0), [])
        self.assertEqual(select([candidate()], 43200.0, opt_in=False), [])
