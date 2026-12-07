import os
import subprocess
import sys
import unittest
from unittest import mock

from lares.jobs import JobQueue
from lares.service import App
from lares.worker import Worker


def _app_with(tenants):
    app = App()
    for index, tenant in enumerate(tenants):
        app.repo.enqueue_job(
            {"type": "noop", "payload": {"n": index}, "available_at": 0.0,
             "created_at": float(index) / 1000.0, "tenant_id": tenant}
        )
    return app


class WorkerFairnessTests(unittest.TestCase):
    def test_a_single_job_tenant_is_served_inside_the_first_batch(self):
        # Batch of two: the first claim is the bulk tenant's, so without the
        # skip the second claim is also the bulk tenant's and the one job that
        # belongs to someone else waits for the whole tick (#58).
        app = _app_with(["bulk", "bulk", "bulk", "chat"])
        served = []
        worker = Worker(app, handlers={
            "noop": lambda job: served.append(job["tenant_id"]),
        })
        with mock.patch("lares.worker.QUEUE_BATCH", 2):
            report = worker.tick(max_jobs=10)
        self.assertEqual(report["processed"], 4)
        self.assertEqual(served[0], "bulk")
        self.assertEqual(served[1], "chat")

    def test_the_counter_case_shows_the_order_without_fairness(self):
        # batch 1 disables the rotation: every claim starts a new batch. DRR
        # also has to be off, or the persisted deficit would supply the
        # fairness the rotation is not providing and this would stop being a
        # counter-case at all.
        app = _app_with(["bulk", "bulk", "bulk", "chat"])
        served = []
        worker = Worker(app, handlers={
            "noop": lambda job: served.append(job["tenant_id"]),
        })
        with mock.patch("lares.worker.QUEUE_BATCH", 1), \
                mock.patch("lares.repository.QUEUE_DRR", False):
            worker.tick(max_jobs=4)
        self.assertEqual(served, ["bulk", "bulk", "bulk", "chat"])

    def test_a_new_batch_starts_when_only_served_tenants_remain(self):
        # Four jobs, one tenant, batch of two: the worker must not stop after
        # the first batch just because the only tenant has been served.
        app = _app_with(["solo"] * 4)
        worker = Worker(app, handlers={"noop": lambda job: None})
        with mock.patch("lares.worker.QUEUE_BATCH", 2):
            report = worker.tick(max_jobs=4)
        self.assertEqual(report["processed"], 4)


class ClaimSkipTests(unittest.TestCase):
    def test_skip_tenants_returns_none_when_every_tenant_is_skipped(self):
        app = _app_with(["only"])
        self.assertIsNone(app.repo.claim_job(1000.0, skip_tenants=("only",)))
        # The job is still pending: a skipped claim must not consume or lock it.
        self.assertEqual(app.repo.job_stats()["pending"], 1)

    def test_an_empty_tenant_is_stored_as_the_default_tenant(self):
        # The worker skips "default"; a row stored as "" would never match it,
        # so the rotation would be bypassed for that tenant (#58 review, F2).
        app = App()
        JobQueue(app.repo).enqueue("noop", {}, tenant_id="")
        self.assertEqual(app.repo.job_stats(tenant_id="default")["pending"], 1)
        self.assertIsNone(
            app.repo.claim_job(1000.0, skip_tenants=("default",))
        )

    def test_a_legacy_empty_tenant_row_is_still_matched_by_the_skip(self):
        # Rows written before the normalisation exist in deployed databases;
        # the filter has to read "" as the default tenant, not only new rows.
        app = App()
        app.repo.enqueue_job(
            {"type": "noop", "payload": {}, "available_at": 0.0,
             "created_at": 0.0, "tenant_id": ""}
        )
        self.assertIsNone(
            app.repo.claim_job(1000.0, skip_tenants=("default",))
        )
        self.assertEqual(app.repo.job_stats()["pending"], 1)

    def test_a_garbage_batch_value_falls_back_instead_of_raising_at_import(self):
        # Everything imports this module; a typo in an env var must not take
        # the process down at import time (#58 review, F4).
        code = "import lares.repository as r; print(r.QUEUE_BATCH)"
        env = dict(os.environ, LARES_QUEUE_BATCH="abc", TMPDIR="/tmp")
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            env=env, cwd=os.getcwd(), check=True,
        ).stdout.strip()
        self.assertEqual(out, "10")

    def test_the_batch_knob_is_clamped_to_at_least_one(self):
        code = (
            "import lares.repository as r; print(r.QUEUE_BATCH)"
        )
        for raw, expected in (("0", "1"), ("-3", "1"), ("", "10"), ("4", "4")):
            env = dict(os.environ, LARES_QUEUE_BATCH=raw, TMPDIR="/tmp")
            out = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True,
                env=env, cwd=os.getcwd(), check=True,
            ).stdout.strip()
            self.assertEqual(out, expected, f"LARES_QUEUE_BATCH={raw!r}")


if __name__ == "__main__":
    unittest.main()
