import time
import unittest

from lares.memory import Memory, memory_scope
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

    def test_maintenance_after_scoped_erase_does_not_resurrect_the_scope(self):
        old = time.time() - 30 * 86400
        for memory_id, text in (
            ("source_a", "I visited the tea house in spring."),
            ("source_b", "I visited the tea house again with my sister."),
        ):
            self.app.repo.save_memory(
                Memory(
                    id=memory_id,
                    kind="event",
                    text=text,
                    importance=0.5,
                    created_at=old,
                    meta={
                        "character_id": self.character["id"],
                        "user_id": "u1",
                        "scope": "user_profile",
                    },
                )
            )
        self.app.repo.save_memory(
            Memory(
                id="relic_character",
                kind="event",
                text="Aurelia keeps the ledger.",
                importance=0.5,
                created_at=old,
                meta={
                    "character_id": self.character["id"],
                    "user_id": "u1",
                    "scope": "character",
                },
            )
        )

        payload = self.app.dsar_erase("u1", scopes=["character"])
        self.assertEqual(payload["erased"]["memories"], 1)

        report = self.app.run_maintenance(min_age_days=0.0)
        self.assertEqual(report["summaries_created"], 1)

        scopes = {
            memory_scope(memory)
            for memory in self._memories(include_all=True)
            if memory.meta.get("user_id") == "u1"
        }
        self.assertEqual(scopes, {"user_profile"})
        summaries = [
            memory
            for memory in self._memories(include_all=True)
            if memory.meta.get("consolidated_from")
        ]
        self.assertEqual(
            [memory_scope(memory) for memory in summaries], ["user_profile"]
        )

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

    def test_maintenance_prunes_old_turn_records(self):
        self.app.repo.save_turn_record({
            "conversation_id": "conv_1", "turn": 1, "character_id": "c1",
            "prompt_text": "p", "output_text": "o", "created_at": 1.0,
        })
        report = self.app.run_maintenance(consolidate=False, now=time.time())
        self.assertEqual(report["records_pruned"], 1)
        self.assertIsNone(self.app.repo.get_turn_record("conv_1", 1))

    def test_maintenance_expires_lapsed_tool_approvals(self):
        self.app.repo.save_memory_approval(
            {
                "id": "appr-old",
                "tenant_id": "default",
                "user_id": "u1",
                "tool": "write",
                "payload": {"text": "old"},
                "created_at": 1.0,
                "expires_at": 2.0,
            }
        )
        self.app.repo.save_memory_approval(
            {
                "id": "appr-live",
                "tenant_id": "default",
                "user_id": "u1",
                "tool": "write",
                "payload": {"text": "live"},
                "created_at": 1.0,
                "expires_at": time.time() + 3600,
            }
        )
        report = self.app.run_maintenance(consolidate=False, now=time.time())
        self.assertEqual(report["approvals_expired"], 1)
        self.assertEqual(
            self.app.repo.get_memory_approval("appr-old")["status"], "expired"
        )
        self.assertEqual(
            self.app.repo.get_memory_approval("appr-live")["status"], "pending"
        )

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


class TombstonePurgeTests(unittest.TestCase):
    def test_expired_tombstone_is_hard_deleted_and_fresh_one_is_kept(self):
        now = [1000.0]
        app, character, conversation = make_app(clock=lambda: now[0])
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        app.post_message(conversation["id"], {"text": "I adopted a cat named Miso."})
        memories = app.repo.list_memories(character["id"])
        expired = memories[0]
        fresh = memories[1]
        app.delete_memory(expired.id)
        app.delete_memory(fresh.id)
        # Move only the first tombstone past the window.
        expired_row = app.repo.get_memory(expired.id, tenant_id=None)
        expired_row.meta["deleted_at"] = now[0] - 25 * 3600
        expired_row.meta["undo_expires_at"] = now[0] - 3600
        app.repo.save_memory(expired_row)

        report = app.run_maintenance(now=now[0], consolidate=False)
        self.assertEqual(report["tombstones_purged"], 1)
        self.assertIsNone(app.repo.get_memory(expired.id, tenant_id=None))
        kept = app.repo.get_memory(fresh.id, tenant_id=None)
        self.assertIsNotNone(kept)
        self.assertEqual(kept.status, "tombstoned")

        # Within the window undo still works for the surviving row.
        undone = app.undo_memories({"undo_token": kept.meta["undo_token"]})
        self.assertEqual(undone["restored"], 1)
        self.assertEqual(app.repo.get_memory(fresh.id, tenant_id=None).status, "active")

    def test_a_purge_leaves_an_audit_row_for_the_owner(self):
        now = [1000.0]
        app, character, conversation = make_app(clock=lambda: now[0])
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        memory = app.repo.list_memories(character["id"])[0]
        app.delete_memory(memory.id)
        row = app.repo.get_memory(memory.id, tenant_id=None)
        row.meta["deleted_at"] = now[0] - 25 * 3600
        row.meta["undo_expires_at"] = now[0] - 3600
        app.repo.save_memory(row)

        report = app.run_maintenance(now=now[0], consolidate=False)
        self.assertEqual(report["tombstones_purged"], 1)
        self.assertIsNone(app.repo.get_memory(memory.id, tenant_id=None))

        events = app.repo.list_events(limit=1000)
        purged = [e for e in events if e["type"] == "memory.tombstone_purged"]
        self.assertEqual(len(purged), 1)
        payload = purged[0]["payload"]
        self.assertEqual(payload["memory_id"], memory.id)
        self.assertEqual(payload["user_id"], "u1")
        self.assertEqual(payload["character_id"], character["id"])
        self.assertEqual(payload["deleted_at"], now[0] - 25 * 3600)
        self.assertEqual(payload["purged_at"], now[0])
        # The relic is gone; the event must not smuggle its text back.
        self.assertNotIn("text", payload)
        self.assertEqual(payload.get("text"), None)

        # The owner's own view of the feed is the point of the card.
        owned = app.repo.list_events(owner_id="u1", event_type="memory.tombstone_purged")
        self.assertEqual([e["payload"]["memory_id"] for e in owned], [memory.id])
        self.assertEqual(app.repo.list_events(owner_id="u2", limit=1000), [])

    def test_a_fresh_tombstone_writes_no_purge_event(self):
        now = [1000.0]
        app, character, conversation = make_app(clock=lambda: now[0])
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        memory = app.repo.list_memories(character["id"])[0]
        app.delete_memory(memory.id)
        app.run_maintenance(now=now[0], consolidate=False)
        self.assertEqual(
            [e for e in app.repo.list_events(limit=1000)
             if e["type"] == "memory.tombstone_purged"],
            [],
        )

    def test_legacy_tombstone_without_deleted_at_is_not_purged(self):
        app, character, conversation = make_app()
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        memory = app.repo.list_memories(character["id"])[0]
        memory.status = "tombstoned"
        memory.meta.pop("deleted_at", None)
        app.repo.save_memory(memory)
        report = app.run_maintenance(now=time.time() + 365 * 86400, consolidate=False)
        self.assertEqual(report["tombstones_purged"], 0)
        self.assertIsNotNone(app.repo.get_memory(memory.id, tenant_id=None))


if __name__ == "__main__":
    unittest.main()
