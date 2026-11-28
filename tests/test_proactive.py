import unittest

from lares.proactive import Candidate, in_quiet_hours, select, utility


def candidate(kind="check_in", gain=0.9, event=0.8, interrupt=0.2, cost=0.1):
    return Candidate(kind, gain, event, interrupt, cost, scheduled_at=0.0)


class ProactiveTests(unittest.TestCase):
    def test_utility_rewards_gain_and_penalises_interruption(self):
        warm = candidate(gain=1.0, event=1.0, interrupt=0.0, cost=0.0)
        cold = candidate(gain=0.0, event=0.0, interrupt=1.0, cost=1.0)
        self.assertGreater(utility(warm), utility(cold))

    def test_quiet_hours_handles_wrapping_window(self):
        self.assertTrue(in_quiet_hours(23 * 3600, 22, 8))
        self.assertTrue(in_quiet_hours(2 * 3600, 22, 8))
        self.assertFalse(in_quiet_hours(12 * 3600, 22, 8))

    def test_select_respects_opt_in_and_daily_cap(self):
        candidates = [candidate("a"), candidate("b"), candidate("c")]
        self.assertEqual(select(candidates, 12 * 3600, opt_in=False), [])
        picked = select(candidates, 12 * 3600, max_per_day=2, sent_today=1)
        self.assertEqual(len(picked), 1)

    def test_select_respects_min_gap_and_quiet_hours(self):
        candidates = [candidate()]
        self.assertEqual(
            select(candidates, 12 * 3600, last_sent_at=11 * 3600, min_gap=4 * 3600),
            [],
        )
        self.assertEqual(select(candidates, 23 * 3600), [])

    def test_select_drops_candidates_below_threshold(self):
        weak = candidate(gain=0.0, event=0.0, interrupt=5.0, cost=5.0)
        self.assertEqual(select([weak], 12 * 3600, threshold=0.0), [])


if __name__ == "__main__":
    unittest.main()
