"""#404: the service's own read paths must not hand a turn another relic.

Round 2 of the review found ``Service.retrieve`` and ``retrieve_as_of`` called
``retrieve_with_candidates`` without the reader, so the predicate was correct
and unreachable: a conv-1 secret came back to a conv-2 reader through the
public paths, not through ``filter_visible``. These two tests exercise exactly
those paths with the same NOW and the same reader.
"""

import unittest

from test_mcp import make_app_with_memory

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


class IdlessRetrieveTests(unittest.TestCase):
    """#457: a read that names no reader must not reach a conversation relic.

    ``#404``/``#453`` narrowed the read once the caller names its reader; this
    pins the remaining unscoped path. With no ``conversation_id``/``user_id``
    the public retrieve sees character, user-profile and world relics only, so
    one member's conversation relic is not served to another member's id-less
    query. The positive control is here too: an over-filtering fix that also
    drops a world relic (or the caller's own conversation once it names it)
    must fail.
    """

    def setUp(self):
        self.app, self.character, self.conversation, self.reply = (
            make_app_with_memory()
        )
        self.other = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )

    def _save(self, conversation, text="the ledger password is hunter2"):
        memory = new_memory(
            "fact",
            text,
            branch_id="main",
            meta={
                "character_id": self.character["id"],
                "conversation_id": conversation["id"],
            },
        )
        self.app.repo.save_memory(memory)
        return memory

    def _save_world(self, text="The household keeps a brass ledger."):
        memory = new_memory(
            "fact",
            text,
            branch_id="main",
            meta={
                "character_id": self.character["id"],
                "scope": "world",
                "world_id": "world",
            },
        )
        self.app.repo.save_memory(memory)
        return memory

    def _retrieve(self, query="ledger password brass tea", **extra):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {
                "character_id": self.character["id"],
                "query": query,
                "top_k": 10,
                **extra,
            },
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(payload["items"]), len(payload["citations"]))
        return [str(item["id"]) for item in payload["items"]]

    def test_idless_retrieve_never_serves_a_conversation_relic(self):
        secret = self._save(self.other)

        served = self._retrieve()

        self.assertNotIn(secret.id, served)

    def test_idless_retrieve_still_serves_character_and_world_relics(self):
        world = self._save_world()
        written = self.reply["memory_written"][0]["id"]

        served = self._retrieve(query="tea brass ledger")

        # Over-filtering must fail: the id-less read keeps both the world relic
        # and the character relic the chat turn wrote.
        self.assertIn(world.id, served)
        self.assertIn(written, served)

    def test_a_named_conversation_still_serves_its_own_relic(self):
        mine = self._save(self.conversation)
        elsewhere = self._save(self.other, "the ledger password is hunter3")

        served = self._retrieve(conversation_id=self.conversation["id"])

        self.assertIn(mine.id, served)
        self.assertNotIn(elsewhere.id, served)

    def test_idless_retrieve_as_of_never_serves_a_conversation_relic(self):
        secret = self._save(self.other)

        result = self.app.retrieve_as_of(
            self.character["id"],
            "main",
            "ledger password",
            self.app.now() + 1,
        )
        served = [str(memory["id"]) for memory in result["memories"]]
        self.assertNotIn(secret.id, served)

        named = self.app.retrieve_as_of(
            self.character["id"],
            "main",
            "ledger password",
            self.app.now() + 1,
            conversation_id=self.other["id"],
        )
        self.assertIn(
            secret.id, [str(memory["id"]) for memory in named["memories"]]
        )


if __name__ == "__main__":
    unittest.main()
