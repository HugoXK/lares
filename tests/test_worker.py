import time
import unittest

from lares.auth import reset_principal, set_principal
from lares.jobs import JobQueue
from lares.memory import new_memory
from lares.repository import InMemoryRepository
from lares.service import App
from lares.tracing import (
    TraceContext,
    bind_trace,
    current_trace,
    format_traceparent,
)
from lares.worker import Worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.app = App(repository=InMemoryRepository())
        self.character = self.app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.queue = JobQueue(self.app.repo)
        self.worker = Worker(self.app)

    def test_proactive_tick_job(self):
        self.queue.enqueue("proactive.tick", {})
        result = self.worker.tick()
        self.assertEqual(result["processed"], 1)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(self.queue.stats().get("done"), 1)

    def test_extraction_apply_job(self):
        self.queue.enqueue(
            "extraction.apply",
            {
                "conversation_id": self.conversation["id"],
                "character_id": self.character["id"],
                "user_id": "keeper",
                "branch_id": "main",
                "turn": 1,
                "text": "I prefer tea.",
                "source_id": "msg_test",
            },
        )
        result = self.worker.tick()
        self.assertEqual(result["processed"], 1)

        memories = self.app.list_memories(self.character["id"])
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["kind"], "preference")

    def test_extraction_job_joins_the_recorded_traceparent(self):
        trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
        parent_span = "00f067aa0ba902b7"
        self.queue.enqueue(
            "extraction.apply",
            {
                "conversation_id": self.conversation["id"],
                "character_id": self.character["id"],
                "user_id": "keeper",
                "branch_id": "main",
                "turn": 1,
                "text": "I prefer tea.",
                "source_id": "msg_test",
                "traceparent": f"00-{trace_id}-{parent_span}-01",
            },
        )
        result = self.worker.tick()
        self.assertEqual(result["processed"], 1)

        traces = self.app.repo.list_turn_traces()
        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["trace_id"], trace_id)
        names = [span["name"] for span in traces[0]["spans"]]
        self.assertIn("extract.run", names)
        self.assertIn("memory.write", names)
        self.assertEqual(traces[0]["spans"][-1]["parent_span_id"], parent_span)

    def test_job_carries_the_producer_traceparent(self):
        """A job enqueued inside a trace keeps the context in its payload."""

        producer = TraceContext(
            trace_id="4bf92f3577b34da6a3ce929d0e0e4736",
            span_id="00f067aa0ba902b7",
            sampled=True,
        )
        with bind_trace(producer):
            self.queue.enqueue("proactive.tick", {"source": "turn"})
        job = self.queue.claim(now=time.time() + 1)
        self.assertIsNotNone(job)
        self.assertEqual(job["payload"]["source"], "turn")
        self.assertEqual(
            job["payload"]["traceparent"], format_traceparent(producer)
        )

    def test_worker_binds_the_job_trace_around_the_handler(self):
        """The handler runs inside the producer's context, then it is gone."""

        seen = {}

        def handler(job):
            seen["context"] = current_trace()

        worker = Worker(self.app, handlers={"probe": handler})
        self.queue.enqueue(
            "probe",
            {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-"
             "00f067aa0ba902b7-01"},
        )
        result = worker.tick()
        self.assertEqual(result["processed"], 1)
        context = seen["context"]
        self.assertIsNotNone(context)
        self.assertEqual(
            context.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736"
        )
        self.assertEqual(context.span_id, "00f067aa0ba902b7")
        self.assertIsNone(
            current_trace(), "the job trace leaked past the handler"
        )

    def test_job_without_a_trace_still_runs(self):
        seen = []
        self.queue.enqueue("probe", {"value": 1})
        rows = self.queue.list()
        self.assertNotIn("traceparent", rows[0]["payload"])
        worker = Worker(
            self.app, handlers={"probe": lambda job: seen.append(current_trace())}
        )
        result = worker.tick()
        self.assertEqual(result["processed"], 1)
        self.assertEqual(seen, [None])

    def _tenant_a_app(self):
        """An App whose character, conversation and warm entry belong to tenant-a."""

        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            app = App(repository=InMemoryRepository())
            character = app.create_character(
                {
                    "name": "Aurelia",
                    "description": "An archivist.",
                    "greeting": "Hi.",
                }
            )
            conversation = app.create_conversation(
                {"character_id": character["id"]}
            )
            app.repo.save_memory(
                new_memory(
                    "event",
                    "I prefer tea over coffee",
                    created_at=app.now(),
                    branch_id="main",
                    meta={"character_id": character["id"], "user_id": "keeper"},
                )
            )
            app._retrieve_memories(character["id"], "main", "tea", app.now())
        finally:
            reset_principal(token)
        return app, character, conversation

    def test_extraction_apply_job_bumps_the_rows_tenant_not_default(self):
        """The queue carries the tenant; the payload its callers send does not.

        A durable extraction job runs with no request principal, so the epoch
        bump would land on ``default`` while the row belongs to the character's
        tenant. The job row's tenant is authoritative and must be used without
        the caller repeating it in the payload.
        """

        app, character, conversation = self._tenant_a_app()
        queue = JobQueue(app.repo)
        queue.enqueue(
            "extraction.apply",
            {
                "conversation_id": conversation["id"],
                "character_id": character["id"],
                "user_id": "keeper",
                "branch_id": "main",
                "turn": 1,
                "text": "I prefer green tea.",
                "source_id": "msg_test",
            },
            tenant_id="tenant-a",
        )
        result = Worker(app).tick()
        self.assertEqual(result["processed"], 1)
        self.assertGreaterEqual(
            app.cache.index_version("tenant-a"),
            1,
            "the worker write did not retire the owning tenant's entries",
        )
        self.assertEqual(
            app.cache.index_version("default"),
            0,
            "the worker write bumped default instead of the row's tenant",
        )

        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            after = app._retrieve_memories(
                character["id"], "main", "tea", app.now()
            )
        finally:
            reset_principal(token)
        self.assertIn(
            "green tea",
            " ".join(memory.text for memory in after),
            "the job's write stayed hidden behind the tenant's warm entry",
        )

    def test_a_direct_extraction_job_resolves_the_tenant_from_the_row(self):
        """The fallback for callers that do not go through the queue.

        ``apply_extraction_job`` is also invoked directly (and through worker
        shapes that predate the queue row). With no payload tenant and no
        principal, the character row is the only honest source: it is the path
        ``memory_tenant`` reads the relic back under.
        """

        app, character, conversation = self._tenant_a_app()
        app.apply_extraction_job(
            {
                "conversation_id": conversation["id"],
                "character_id": character["id"],
                "user_id": "keeper",
                "branch_id": "main",
                "turn": 1,
                "text": "I prefer green tea.",
                "source_id": "msg_test",
            }
        )
        self.assertGreaterEqual(
            app.cache.index_version("tenant-a"),
            1,
            "the direct job did not retire the character tenant's entries",
        )
        self.assertEqual(
            app.cache.index_version("default"),
            0,
            "the direct job bumped default instead of the character tenant",
        )

    def test_an_extraction_job_that_cannot_be_attributed_is_refused(self):
        """A misrouted job fails loudly instead of bumping ``default``.

        The queue tenant and the character row must agree: the row is what
        ``memory_tenant`` reads the relic back under. A carried tenant that
        disagrees, or a character row that no longer exists, leaves no honest
        tenant for the epoch bump and the audit rows; defaulting would revive
        the original wrong-tenant bug through a different entrance.
        """

        app, character, conversation = self._tenant_a_app()
        queue = JobQueue(app.repo)
        payload = {
            "conversation_id": conversation["id"],
            "character_id": character["id"],
            "user_id": "keeper",
            "branch_id": "main",
            "turn": 1,
            "text": "I prefer green tea.",
            "source_id": "msg_test",
        }
        queue.enqueue(
            "extraction.apply", payload, tenant_id="tenant-b", max_attempts=1
        )
        queue.enqueue(
            "extraction.apply",
            {**payload, "character_id": "ch_missing"},
            tenant_id="default",
            max_attempts=1,
        )
        result = Worker(app).tick()
        self.assertEqual(result["processed"], 0)
        self.assertEqual(result["failed"], 2)
        self.assertEqual(
            app.cache.index_version("tenant-a"),
            0,
            "a refused job bumped the row's tenant",
        )
        self.assertEqual(
            app.cache.index_version("default"),
            0,
            "a refused job bumped default",
        )
        self.assertEqual(
            len(app.repo.list_memories(character["id"], "main")),
            1,
            "a refused job wrote a relic anyway",
        )

    def test_unknown_job_fails(self):
        self.queue.enqueue("nope", {}, max_attempts=1)
        result = self.worker.tick()
        self.assertEqual(result["failed"], 1)
        self.assertEqual(self.queue.stats().get("dead"), 1)


if __name__ == "__main__":
    unittest.main()
