"""#404: the service's own read paths must not hand a turn another relic.

Round 2 of the review found ``Service.retrieve`` and ``retrieve_as_of`` called
``retrieve_with_candidates`` without the reader, so the predicate was correct
and unreachable: a conv-1 secret came back to a conv-2 reader through the
public paths, not through ``filter_visible``. These two tests exercise exactly
those paths with the same NOW and the same reader.
"""

import contextlib
import unittest

from lares.auth import principal_var
from lares.errors import ApiError
from lares.memory import new_memory
from lares.repository import InMemoryRepository
from lares.service import App

NOW = 1_700_000_000.0
KEEPER = "keeper-1"
TENANT_A = "tenant-a"
TENANT_B = "tenant-b"


@contextlib.contextmanager
def speaking_as(user_id, tenant_id=TENANT_A, roles=()):
    token = principal_var.set(
        {
            "sub": user_id,
            "mode": "session",
            "roles": list(roles),
            "tenant_id": tenant_id,
        }
    )
    try:
        yield
    finally:
        principal_var.reset(token)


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


class NamedReaderOwnershipTests(unittest.TestCase):
    """#473: a named reader must be one the caller may speak for."""

    def setUp(self):
        self.app = App(repository=InMemoryRepository(), clock=lambda: NOW)
        self.character = self.app.create_character(
            {"name": "Aurelia", "card": {"name": "Aurelia"}}
        )
        self.alice = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "alice"}
        )
        self.bob = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "bob"}
        )
        self.secret = scoped(self.bob["id"], self.character["id"], "bob's secret")
        self.own = scoped(self.alice["id"], self.character["id"], "alice's note")
        self.app.repo.save_memory(self.secret)
        self.app.repo.save_memory(self.own)

    def read(self, **named):
        payload = {
            "character_id": self.character["id"],
            "query": "secret note",
            **named,
        }
        return self.app.retrieve(payload)

    def as_alice(self):
        return principal_var.set({"sub": "alice", "mode": "session", "roles": []})

    def test_a_person_naming_another_conversation_is_refused(self):
        token = self.as_alice()
        try:
            with self.assertRaises(ApiError) as caught:
                self.read(conversation_id=self.bob["id"])
        finally:
            principal_var.reset(token)
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(caught.exception.code, "subject_mismatch")

    def test_a_person_naming_another_user_is_refused(self):
        token = self.as_alice()
        try:
            with self.assertRaises(ApiError) as caught:
                self.read(user_id="bob")
        finally:
            principal_var.reset(token)
        self.assertEqual(caught.exception.status, 403)

    def test_a_person_still_reads_the_conversation_it_owns(self):
        token = self.as_alice()
        try:
            served = self.read(conversation_id=self.alice["id"])
        finally:
            principal_var.reset(token)
        texts = [relic["text"] for relic in served["relics"]]
        self.assertIn("alice's note", texts)
        self.assertNotIn("bob's secret", texts)

    def test_the_historical_read_checks_the_same_ids(self):
        token = self.as_alice()
        try:
            with self.assertRaises(ApiError) as caught:
                self.app.retrieve_as_of(
                    self.character["id"],
                    "main",
                    "secret note",
                    NOW,
                    conversation_id=self.bob["id"],
                )
        finally:
            principal_var.reset(token)
        self.assertEqual(caught.exception.status, 403)

    def test_an_admin_may_speak_for_another_reader(self):
        # The documented exception, pinned: ``pattern_owner`` lets an admin (or a
        # service-mode token) name another subject, so the read path inherits that
        # and does not grow a second, narrower rule for admins only.
        token = principal_var.set(
            {"sub": "ops", "mode": "session", "roles": ["admin"]}
        )
        try:
            served = self.read(conversation_id=self.bob["id"])
        finally:
            principal_var.reset(token)
        self.assertIn("bob's secret", [relic["text"] for relic in served["relics"]])

    def test_an_unauthenticated_app_keeps_its_single_user_reads(self):
        # No principal at all is the local single-user deployment: naming the
        # conversation it owns is not a claim about somebody else.
        served = self.read(conversation_id=self.alice["id"], user_id="keeper")
        self.assertIn("alice's note", [relic["text"] for relic in served["relics"]])


class NamedReaderTenantExistenceTests(unittest.TestCase):
    """#473 review: the named-read check is tenant-scoped and not an oracle.

    The first head resolved ``conversation_id`` without the tenant, so the
    namesake of an owner in another tenant passed ``pattern_owner``; and a
    missing row stayed an empty 200 while somebody else's row was a 403, which
    told an unprivileged caller whether a conversation existed.
    """

    def setUp(self):
        self.app = App(repository=InMemoryRepository(), clock=lambda: NOW)
        with speaking_as("alice", TENANT_A):
            self.character_a = self.app.create_character(
                {"name": "Aurelia", "card": {"name": "Aurelia"}}
            )
            self.alice = self.app.create_conversation(
                {"character_id": self.character_a["id"], "user_id": "alice"}
            )
        with speaking_as("bob", TENANT_A):
            self.bob = self.app.create_conversation(
                {"character_id": self.character_a["id"], "user_id": "bob"}
            )
        with speaking_as("bob", TENANT_B):
            self.character_b = self.app.create_character(
                {"name": "Borealis", "card": {"name": "Borealis"}}
            )
        self.alice_note = scoped(
            self.alice["id"], self.character_a["id"], "alice's note"
        )
        self.bob_secret = scoped(
            self.bob["id"], self.character_a["id"], "bob's secret"
        )
        for memory in (self.alice_note, self.bob_secret):
            self.app.repo.save_memory(memory)

    def read(self, character_id, **named):
        return self.app.retrieve(
            {"character_id": character_id, "query": "secret note", **named}
        )

    def refusal(self, call):
        with self.assertRaises(ApiError) as caught:
            call()
        return caught.exception.status, caught.exception.to_payload()

    def test_a_same_tenant_owner_reads_its_conversation_tenant_scoped(self):
        lookups = []
        get_conversation = self.app.repo.get_conversation

        def recording(conversation_id, tenant_id=None):
            lookups.append(tenant_id)
            return get_conversation(conversation_id, tenant_id=tenant_id)

        self.app.repo.get_conversation = recording
        with speaking_as("alice", TENANT_A):
            empty = self.app.create_conversation(
                {"character_id": self.character_a["id"], "user_id": "alice"}
            )
            served = self.read(
                self.character_a["id"], conversation_id=self.alice["id"]
            )
            vacant = self.read(
                self.character_a["id"], conversation_id=empty["id"]
            )
        # The owner's lookup is scoped to the owner's tenant, and an owned
        # conversation with no relics stays an empty 200 rather than a refusal.
        self.assertEqual(lookups, [TENANT_A, TENANT_A])
        texts = [relic["text"] for relic in served["relics"]]
        self.assertIn("alice's note", texts)
        self.assertNotIn("bob's secret", texts)
        self.assertEqual(vacant["relics"], [])

    def test_a_same_tenant_non_owner_gets_the_nonexistent_refusal(self):
        with speaking_as("bob", TENANT_A):
            foreign = self.refusal(
                lambda: self.read(
                    self.character_a["id"], conversation_id=self.alice["id"]
                )
            )
            missing = self.refusal(
                lambda: self.read(
                    self.character_a["id"], conversation_id="conv_missing"
                )
            )
        self.assertEqual(foreign, missing)
        self.assertEqual(foreign[0], 403)
        self.assertNotIn("alice", foreign[1]["error"]["message"])

    def test_a_cross_tenant_caller_gets_the_nonexistent_refusal(self):
        # tenant-b/alice has the same subject as the owner of tenant-a's
        # conversation; only the tenant-scoped resolution can tell them apart.
        with speaking_as("alice", TENANT_B):
            foreign = self.refusal(
                lambda: self.read(
                    self.character_b["id"], conversation_id=self.alice["id"]
                )
            )
            missing = self.refusal(
                lambda: self.read(
                    self.character_b["id"], conversation_id="conv_missing"
                )
            )
        self.assertEqual(foreign, missing)
        self.assertEqual(foreign[0], 403)

    def test_the_live_check_precedes_the_memory_read(self):
        reads = []
        retrieve_memories = self.app._retrieve_memories

        def recording(*args, **kwargs):
            reads.append(args)
            return retrieve_memories(*args, **kwargs)

        self.app._retrieve_memories = recording
        with speaking_as("alice", TENANT_B):
            with self.assertRaises(ApiError) as caught:
                self.read(
                    self.character_b["id"], conversation_id=self.alice["id"]
                )
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(reads, [])

    def test_the_historical_check_precedes_the_pool_read(self):
        reads = []
        list_memories = self.app.repo.list_memories

        def recording(*args, **kwargs):
            reads.append(args)
            return list_memories(*args, **kwargs)

        self.app.repo.list_memories = recording
        with speaking_as("alice", TENANT_B):
            with self.assertRaises(ApiError) as caught:
                self.app.retrieve_as_of(
                    self.character_a["id"],
                    "main",
                    "secret note",
                    NOW,
                    conversation_id=self.alice["id"],
                )
        self.assertEqual(caught.exception.status, 403)
        self.assertEqual(reads, [])


if __name__ == "__main__":
    unittest.main()
