import json
import unittest

from lares.job_report import build_job_audit, render_job_audit


class FakeRepository:
    """Records the filter it was asked for, so the passthrough is checkable."""

    def __init__(self, stats, aging):
        self.stats = stats
        self.aging = aging
        self.seen = []

    def job_stats(self, tenant_id=None):
        self.seen.append(("job_stats", tenant_id))
        return dict(self.stats)

    def job_aging(self, tenant_id=None):
        self.seen.append(("job_aging", tenant_id))
        return dict(self.aging)


def _repo(**overrides):
    stats = {"pending": 3, "running": 1, "done": 9, "dead": 2,
             "priority:7": 2, "priority:2": 1, "tenant:acme": 3}
    aging = {"oldest_pending": 100.0, "by_priority": {"7": 100.0, "2": 200.0},
             "pending_total": 3}
    stats.update(overrides.pop("stats", {}))
    aging.update(overrides.pop("aging", {}))
    return FakeRepository(stats, aging)


class BuildJobAuditTests(unittest.TestCase):
    def test_depth_and_priority_are_split_from_the_prefixed_keys(self):
        report = build_job_audit(_repo(), now=160.0)
        self.assertEqual(report["depth"], {"pending": 3, "running": 1, "done": 9, "dead": 2})
        self.assertEqual(report["by_priority"], {"7": 2, "2": 1})
        # A tenant key is a filter, not a depth: printing it under "state"
        # would show a row called "acme" next to "pending".
        self.assertNotIn("acme", report["depth"])
        self.assertEqual(report["dead_total"], 2)

    def test_the_wait_is_measured_at_the_given_now(self):
        report = build_job_audit(_repo(), now=160.0)
        self.assertEqual(report["oldest_pending"], 100.0)
        self.assertEqual(report["oldest_wait_seconds"], 60.0)

    def test_an_empty_queue_has_no_wait_instead_of_a_zero(self):
        report = build_job_audit(
            _repo(stats={}, aging={"oldest_pending": None, "by_priority": {}, "pending_total": 0}),
            now=160.0,
        )
        self.assertIsNone(report["oldest_wait_seconds"])
        self.assertEqual(report["pending_total"], 0)
        self.assertIn("queue is empty", render_job_audit(report))

    def test_the_tenant_filter_reaches_both_reads(self):
        repo = _repo()
        report = build_job_audit(repo, tenant_id="acme", now=160.0)
        self.assertEqual(repo.seen, [("job_stats", "acme"), ("job_aging", "acme")])
        self.assertEqual(report["tenant"], "acme")


class RenderJobAuditTests(unittest.TestCase):
    def test_human_output_names_the_oldest_wait_and_dead_letters(self):
        text = render_job_audit(build_job_audit(_repo(), now=160.0))
        self.assertIn("pending", text)
        self.assertIn("60.0s", text)
        self.assertIn("dead letters: 2", text)
        # Priority levels are numeric, so 2 must print before 7; sorted
        # lexicographically 7 would come first and read as if it were busier.
        self.assertLess(text.index("\n2  "), text.index("\n7  "))

    def test_json_is_sorted_so_two_runs_can_be_diffed(self):
        text = render_job_audit(build_job_audit(_repo(), now=160.0), as_json=True)
        payload = json.loads(text)
        self.assertEqual(payload["oldest_wait_seconds"], 60.0)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True))

    def test_a_tenant_scoped_report_says_so(self):
        text = render_job_audit(
            build_job_audit(_repo(), tenant_id="acme", now=160.0)
        )
        self.assertIn("tenant: acme", text)


if __name__ == "__main__":
    unittest.main()
