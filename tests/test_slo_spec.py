"""P58 (#61): the checked-in SLO spec and parser are executable."""

import unittest

from lares.slo import histogram_quantile, load_spec, parse_exposition


class SpecSmokeTests(unittest.TestCase):
    def test_spec_and_quantile(self):
        spec = load_spec()
        self.assertEqual((spec["window_days"], len(spec["slis"])), (30, 5))
        samples = parse_exposition('m_bucket{le="1"} 9\nm_bucket{le="+Inf"} 10\n')
        self.assertEqual(len(samples), 2)
        self.assertAlmostEqual(histogram_quantile(0.95, [(1.0, 9), (float("inf"), 10)]), 1.0)
