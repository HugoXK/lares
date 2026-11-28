import unittest

from lares.jobs import JobQueue
from lares.repository import InMemoryRepository
from lares.service import App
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

    def test_unknown_job_fails(self):
        self.queue.enqueue("nope", {}, max_attempts=1)
        result = self.worker.tick()
        self.assertEqual(result["failed"], 1)
        self.assertEqual(self.queue.stats().get("failed"), 1)


if __name__ == "__main__":
    unittest.main()
