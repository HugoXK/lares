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


class ReaderlessReadTests(unittest.TestCase):
    """#457: a read that names no reader must not read anyone's conversation.

    ``scopes=None`` used to mean "no filter", so ``POST /v1/retrieve`` without
    ids served every conversation's relics while the predicate's own docstring
    said an absent id means unknown, not all.
    """

    def setUp(self):
        self.app = App(repository=InMemoryRepository(), clock=lambda: NOW)
        self.character = self.app.create_character(
            {"name": "Aurelia", "card": {"name": "Aurelia"}}
        )
        self.here = scoped("conv-1", self.character["id"])
        self.there = scoped("conv-2", self.character["id"])
        self.world = new_memory(
            "fact",
            "the household keeps a ledger",
            created_at=NOW,
            meta={
                "scope": "character",
                "scope_id": self.character["id"],
                "character_id": self.character["id"],
            },
        )
        for memory in (self.here, self.there, self.world):
            self.app.repo.save_memory(memory)

    def _served(self, **extra):
        payload = self.app.retrieve(
            {
                "character_id": self.character["id"],
                "query": "ledger password",
                **extra,
            }
        )
        return [str(item["id"]) for item in payload["relics"]]

    def test_an_id_less_read_serves_no_conversation_relic(self):
        served = self._served()
        self.assertNotIn(self.here.id, served)
        self.assertNotIn(self.there.id, served)

    def test_an_id_less_read_still_serves_character_relics(self):
        # The narrowing is by scope, not a blanket refusal: a read with no
        # conversation identity still answers from what the character owns.
        self.assertIn(self.world.id, self._served())

    def test_naming_the_conversation_still_serves_its_own_relic(self):
        served = self._served(conversation_id="conv-1")
        self.assertIn(self.here.id, served)
        self.assertNotIn(self.there.id, served)

    def test_retrieve_as_of_is_narrowed_the_same_way(self):
        result = self.app.retrieve_as_of(
            self.character["id"], "main", "ledger password", NOW
        )
        served = [str(memory["id"]) for memory in result["memories"]]
        self.assertNotIn(self.here.id, served)
        self.assertNotIn(self.there.id, served)
        self.assertIn(self.world.id, served)


if __name__ == "__main__":
    unittest.main()
