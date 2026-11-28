import time
import unittest

from lares.service import App
from lares.worker import Worker


def make_app(**kwargs):
    app = App(**kwargs)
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


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()

    def _memories(self, **kwargs):
        return self.app.repo.list_memories(self.character["id"], **kwargs)

    def test_decay_applies_and_pin_protects(self):
        pinned_result = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        pinned_id = pinned_result["memory_written"][0]["id"]
        self.app.pin_memory(pinned_id, pinned=True)

        self.app.post_message(
            self.conversation["id"], {"text": "I adopted a cat named Miso."}
        )
        before = {
            memory.id: memory.importance for memory in self._memories()
        }

        report = self.app.run_maintenance(
            now=time.time() + 30 * 86400, consolidate=False
        )

        after = {memory.id: memory.importance for memory in self._memories()}
        self.assertEqual(report["pinned_skipped"], 1)
        self.assertLess(after[pinned_id], 1.0)
        self.assertAlmostEqual(after[pinned_id], before[pinned_id])
        free_id = [mid for mid in after if mid != pinned_id][0]
        self.assertLess(after[free_id], before[free_id])

    def test_unpin_restores_decay(self):
        result = self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        memory_id = result["memory_written"][0]["id"]
        self.app.pin_memory(memory_id, pinned=True)
        self.app.pin_memory(memory_id, pinned=False)

        report = self.app.run_maintenance(
            now=time.time() + 30 * 86400, consolidate=False
        )
        self.assertEqual(report["pinned_skipped"], 0)
        self.assertGreaterEqual(report["decayed"], 1)

    def test_consolidation_clusters_old_events(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I visited the tea house in spring."}
        )
        self.app.post_message(
            self.conversation["id"],
            {"text": "I visited the tea house again with my sister."},
        )
        self.app.post_message(
            self.conversation["id"], {"text": "I finished fixing my bike."}
        )

        report = self.app.run_maintenance(min_age_days=0.0)
        self.assertEqual(report["summaries_created"], 1)
        self.assertEqual(report["consolidation_sources"], 2)

        summaries = [
            memory
            for memory in self._memories()
            if memory.meta.get("consolidated_from")
        ]
        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        self.assertEqual(summary.kind, "event")
        self.assertEqual(summary.branch_id, "main")
        self.assertTrue(summary.text.startswith("Recap:"))
        self.assertEqual(len(summary.meta["consolidated_from"]), 2)

        linked = [
            memory
            for memory in self._memories()
            if memory.meta.get("consolidated_into") == summary.id
        ]
        self.assertEqual(len(linked), 2)

    def test_consolidation_respects_age(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I visited the tea house in spring."}
        )
        self.app.post_message(
            self.conversation["id"],
            {"text": "I visited the tea house again with my sister."},
        )
        report = self.app.run_maintenance(min_age_days=14.0)
        self.assertEqual(report["summaries_created"], 0)

    def test_consolidation_never_crosses_branches(self):
        child = self.app.branch_conversation(self.conversation["id"], {})
        # The fork happened before any memories existed, so the two branches
        # hold separate timelines from here on.
        self.app.post_message(
            self.conversation["id"], {"text": "I visited the tea house in spring."}
        )
        self.app.post_message(
            child["id"], {"text": "I visited the tea house again with my sister."}
        )
        report = self.app.run_maintenance(min_age_days=0.0)
        # The two events overlap heavily, but they live on different branches:
        # clustering must not merge timelines.
        self.assertEqual(report["summaries_created"], 0)

    def test_consolidation_happens_within_one_branch(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I visited the tea house in spring."}
        )
        self.app.post_message(
            self.conversation["id"],
            {"text": "I visited the tea house again with my sister."},
        )
        report = self.app.run_maintenance(min_age_days=0.0)
        self.assertEqual(report["summaries_created"], 1)
        summaries = [
            memory
            for memory in self._memories()
            if memory.meta.get("consolidated_from")
        ]
        branches = {summary.branch_id for summary in summaries}
        self.assertEqual(branches, {"main"})

    def test_consolidation_is_idempotent(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I visited the tea house in spring."}
        )
        self.app.post_message(
            self.conversation["id"],
            {"text": "I visited the tea house again with my sister."},
        )
        first = self.app.run_maintenance(min_age_days=0.0)
        second = self.app.run_maintenance(min_age_days=0.0)
        self.assertEqual(first["summaries_created"], 1)
        self.assertEqual(second["summaries_created"], 0)

    def test_maintenance_http_route(self):
        status, payload = self.app.dispatch("POST", "/v1/maintenance/run", {})
        self.assertEqual(status, 200)
        self.assertIn("decayed", payload)

    def test_worker_processes_maintenance_job(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        status, scheduled = self.app.dispatch(
            "POST",
            "/v1/maintenance/schedule",
            {"recurring_interval": 120},
        )
        self.assertEqual(status, 202)
        self.assertEqual(scheduled["status"], "queued")

        worker = Worker(self.app)
        result = worker.tick()
        self.assertEqual(result["processed"], 1)
        self.assertEqual(result["failed"], 0)
        self.assertGreaterEqual(result["stats"].get("done", 0), 1)

        # The recurring job is re-enqueued for later, not reprocessed now.
        pending = result["stats"].get("pending", 0)
        self.assertEqual(pending, 1)


    def test_maintenance_backfills_missing_embeddings(self):
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee."}
        )
        memories = self._memories()
        self.assertTrue(self.app.repo.get_embeddings([m.id for m in memories]))
        self.app.repo.delete_embeddings([m.id for m in memories])

        report = self.app.run_maintenance(consolidate=False)
        self.assertGreaterEqual(report["embeddings_backfilled"], len(memories))
        self.assertEqual(
            len(self.app.repo.get_embeddings([m.id for m in memories])),
            len(memories),
        )

        again = self.app.run_maintenance(consolidate=False)
        self.assertEqual(again["embeddings_backfilled"], 0)

    def test_maintenance_prunes_old_events_but_keeps_erasure_audit(self):
        self.app.repo.append_event(
            {
                "type": "bench.noise",
                "payload": {},
                "session_id": None,
                "created_at": 1.0,
            }
        )
        self.app.repo.append_event(
            {
                "type": "dsar.erased",
                "payload": {"user_id": "u1"},
                "session_id": None,
                "created_at": 1.0,
            }
        )

        report = self.app.run_maintenance(consolidate=False, now=time.time())
        self.assertGreaterEqual(report["events_pruned"], 1)
        types = [event["type"] for event in self.app.repo.list_events(limit=1000)]
        self.assertNotIn("bench.noise", types)
        self.assertIn("dsar.erased", types)

    def test_maintenance_prunes_finished_jobs(self):
        job = self.app.repo.enqueue_job({"kind": "noop", "payload": {}})
        self.app.repo.jobs[job["id"]]["status"] = "done"
        self.app.repo.jobs[job["id"]]["updated_at"] = 1.0
        pending = self.app.repo.enqueue_job({"kind": "noop", "payload": {}})

        report = self.app.run_maintenance(consolidate=False, now=time.time())
        self.assertGreaterEqual(report["jobs_pruned"], 1)
        remaining = {item["id"] for item in self.app.repo.list_jobs(limit=1000)}
        self.assertNotIn(job["id"], remaining)
        self.assertIn(pending["id"], remaining)

    def test_retention_can_be_disabled(self):
        self.app.repo.append_event(
            {
                "type": "bench.noise",
                "payload": {},
                "session_id": None,
                "created_at": 1.0,
            }
        )
        report = self.app.run_maintenance(
            consolidate=False, now=time.time(), retention_days=0
        )
        self.assertEqual(report["events_pruned"], 0)
        types = [event["type"] for event in self.app.repo.list_events(limit=1000)]
        self.assertIn("bench.noise", types)


if __name__ == "__main__":
    unittest.main()
