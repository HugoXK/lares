"""#404: the service's own read paths must not hand a turn another relic.

Round 2 of the review found ``Service.retrieve`` and ``retrieve_as_of`` called
``retrieve_with_candidates`` without the reader, so the predicate was correct
and unreachable: a conv-1 secret came back to a conv-2 reader through the
public paths, not through ``filter_visible``. These two tests exercise exactly
those paths with the same NOW and the same reader.
"""

import unittest

from lares.memory import new_memory
from lares.repository import InMemoryRepository
from lares.service import App

NOW = 1_700_000_000.0
KEEPER = "keeper-1"


def scoped(scope_id, character_id, text="the ledger password is hunter2"):
    return new_memory(
        "fact",
        text,
        created_at=NOW,
        meta={
            "scope": "conversation",
            "scope_id": scope_id,
            "character_id": character_id,
            "user_id": KEEPER,
        },
    )


class ServiceReaderIsolationTests(unittest.TestCase):
    def setUp(self):
        self.app = App(repository=InMemoryRepository(), clock=lambda: NOW)
        self.character = self.app.create_character(
            {"name": "Aurelia", "card": {"name": "Aurelia"}}
        )
        self.here = scoped("conv-1", self.character["id"])
        self.there = scoped("conv-2", self.character["id"])
        self.app.repo.save_memory(self.here)
        self.app.repo.save_memory(self.there)

    def test_retrieve_does_not_serve_another_conversations_relic(self):
        payload = self.app.retrieve(
            {
                "character_id": self.character["id"],
                "query": "ledger password",
                "conversation_id": "conv-2",
                "user_id": KEEPER,
            }
        )
        served = [str(item["id"]) for item in payload["relics"]]
        self.assertNotIn(self.here.id, served)
        self.assertIn(self.there.id, served)

    def test_retrieve_as_of_does_not_serve_another_conversations_relic(self):
        result = self.app.retrieve_as_of(
            self.character["id"],
            "main",
            "ledger password",
            NOW,
            conversation_id="conv-2",
            user_id=KEEPER,
        )
        served = [str(memory["id"]) for memory in result["memories"]]
        self.assertNotIn(self.here.id, served)
        self.assertIn(self.there.id, served)


if __name__ == "__main__":
    unittest.main()
