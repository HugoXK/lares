"""Table-driven DSAR coverage guard (slice G5 of #120).

The inventory below is the reviewable data structure: every table that the
runtime schema can create (``lares.repository.SCHEMA_V1`` / ``OUTBOX_SCHEMA``
plus the migrations applied by ``SqliteRepository``) must either be covered by
an erase assertion or carry an explicit, reasoned exemption. Adding a table is
a data change here; an unlisted table turns the guard red.

Enumeration is runtime, not a second hard-coded list: SQLite is the source of
truth (``sqlite_master`` after the adapter applies the DDL), and the Postgres
inventory is compared against it when ``LARES_TEST_POSTGRES_DSN`` is set.
"""

import os
import re
import unittest

from lares.memory import Memory
from lares.repository import InMemoryRepository, SqliteRepository

DSN = os.environ.get("LARES_TEST_POSTGRES_DSN")

# table -> key in ``hard_delete_user_data``'s ``erased`` result. The outbox
# offsets ride on the envelope ids, so they share the outbox counter.
COVERED = {
    "memory_embeddings": "embeddings",
    "events": "events",
    "messages": "messages",
    "conversations": "conversations",
    "memories": "memories",
    "relationships": "relationships",
    "transactions": "transactions",
    "moderation_logs": "moderation",
    "blocks": "blocks",
    "subscriptions": "subscriptions",
    "proactive_events": "proactive",
    "idempotency_keys": "idempotency",
    "outbox": "outbox",
    "outbox_consumers": "outbox",
}

# Explicit, one-line reasons. No wildcards. Remove an exemption in the slice
# that fixes the class it names.
EXEMPTIONS = {
    "schema_migrations": "global migration ledger; no user linkage",
    "characters": "tenant-owned persona definition; no user_id column (subject content lives in conversations/memories)",
    "lar_state": "per-character runtime state; no user linkage today (G3 follow-up in #120)",
    "jobs": "durable job payload can embed user text; swept by the G1 slice in #120",
    "webhook_events": "webhook envelope payload can embed user text; swept by the G2 slice in #120",
}

G_RESEARCH = ("jobs", "webhook_events", "lar_state")

# Exemptions whose reason is a permanent property of the table rather than a
# follow-up slice. Every other exemption must cite ``#<issue>`` so the entry
# cannot outlive the card that removes it. Permanent entries still may not use
# temporary language: "exempt for now" is never a reason.
PERMANENT_EXEMPTIONS = frozenset({"schema_migrations", "characters"})

TEMPORARY_WORDING = re.compile(
    r"\b(todo|fixme|tbd|temporary|temporarily|for now|revisit|later)\b",
    re.IGNORECASE,
)


def _sqlite_tables() -> list:
    repository = SqliteRepository(":memory:")
    try:
        rows = repository._connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [row["name"] for row in rows]
    finally:
        repository.close()


def _unclassified(tables) -> list:
    return sorted(set(tables) - set(COVERED) - set(EXEMPTIONS))


def _assert_classified(tables) -> None:
    if not tables:
        raise AssertionError("empty DSAR inventory: the guard would pass vacuously")
    missing = _unclassified(tables)
    if missing:
        raise AssertionError(
            "unclassified DSAR tables (add coverage or a reasoned exemption): "
            + ", ".join(missing)
        )


def _assert_exemptions(exemptions, tables) -> None:
    """Every exemption is one reasoned line, and none may be stale."""

    stale = sorted(set(exemptions) - set(tables))
    if stale:
        raise AssertionError(
            "stale DSAR exemptions (the table no longer exists; drop the entry "
            "or re-classify it): " + ", ".join(stale)
        )
    for table, reason in exemptions.items():
        if "*" in table:
            raise AssertionError("wildcard exemptions are not allowed: " + table)
        if "\n" in reason or not reason.strip():
            raise AssertionError(table + ": exemption needs one non-empty reason line")
        if TEMPORARY_WORDING.search(reason):
            raise AssertionError(
                table + ": temporary wording is not a reason; name the issue "
                "that removes the exemption"
            )
        if table in PERMANENT_EXEMPTIONS:
            continue
        if not re.search(r"#\d+", reason):
            raise AssertionError(
                table + ": a temporary exemption must cite the issue that "
                "removes it (for example #120)"
            )


def _seed(repo, tag: str):
    user = "u-" + tag
    character = "chr-" + tag
    conversation = "conv-" + tag
    memory = "mem-" + tag
    repo.save_character(
        {
            "id": character,
            "name": "Aurelia",
            "card": {"name": "Aurelia"},
            "created_at": 1.0,
            "tenant_id": "default",
        }
    )
    repo.save_conversation(
        {
            "id": conversation,
            "character_id": character,
            "user_id": user,
            "branch_id": "main",
            "parent_id": None,
            "turn": 1,
            "created_at": 1.0,
            "tenant_id": "default",
        }
    )
    repo.append_message(
        {
            "id": "msg-" + tag,
            "conversation_id": conversation,
            "role": "user",
            "text": "subject message",
            "turn": 1,
            "created_at": 1.0,
            "meta": {},
        }
    )
    repo.save_memory(
        Memory(
            id=memory,
            kind="fact",
            text="subject memory",
            created_at=1.0,
            meta={"character_id": character, "user_id": user},
        )
    )
    repo.save_embedding(memory, "test", [0.1, 0.2])
    repo.save_relationship(
        {
            "character_id": character,
            "user_id": user,
            "affinity": 0.5,
            "level": 1,
            "interactions": 1,
            "last_interaction_at": 1.0,
        }
    )
    repo.append_event(
        {
            "id": "evt-" + tag,
            "session_id": None,
            "type": "coverage.event",
            "payload": {"user_id": user},
            "created_at": 1.0,
        }
    )
    repo.append_proactive(
        {
            "id": "pro-" + tag,
            "character_id": character,
            "user_id": user,
            "kind": "decision",
            "payload": {},
            "decision": {},
            "created_at": 1.0,
        }
    )
    repo.save_subscription(
        {
            "tenant_id": "default",
            "user_id": user,
            "plan": "plus",
            "status": "active",
            "expires_at": 10.0,
            "updated_at": 1.0,
        }
    )
    repo.append_transaction(
        {
            "id": "txn-" + tag,
            "tenant_id": "default",
            "user_id": user,
            "sku": "coins.small",
            "amount": 4.99,
            "currency": "usd",
            "provider": "test",
            "status": "paid",
            "created_at": 1.0,
        }
    )
    repo.append_moderation(
        {
            "id": "mod-" + tag,
            "tenant_id": "default",
            "content_type": "message",
            "content_id": "msg-" + tag,
            "action": "report",
            "labels": [],
            "reporter_id": user,
            "reason": "spam",
            "created_at": 1.0,
        }
    )
    repo.add_block(user, "target-" + tag, tenant_id="default")
    repo.save_idempotency(
        "idem-" + tag, "POST", "/v1/messages", 200, {"user_id": user}
    )
    repo.append_outbox_event(
        {
            "id": "obx-" + tag,
            "type": "coverage.event",
            "occurred_at": 1.0,
            "payload": {"user_id": user},
        }
    )
    repo.record_outbox_offset("probe", "obx-" + tag)
    return user, character, conversation, memory


def _assert_erased(test, repo, ids) -> None:
    user, character, conversation, memory = ids
    erased = repo.hard_delete_user_data(
        user,
        marker={
            "type": "dsar.erased",
            "payload": {},
            "session_id": None,
            "created_at": 2.0,
        },
    )

    for table, key in COVERED.items():
        test.assertIn(key, erased, f"{table}: missing '{key}' in erased result")
        if table != "outbox_consumers":
            test.assertGreater(
                erased[key], 0, f"{table}: seeded row was not counted as erased"
            )
            # ``outbox_consumers`` deliberately shares the ``"outbox"`` counter:
            # an offset belongs to the envelope it consumes, so one erase count
            # covers both. Its deletion is asserted functionally below through
            # ``outbox_offset_recorded`` rather than through a second counter.

    test.assertEqual(repo.get_embeddings([memory]), {})
    test.assertEqual(repo.list_messages(conversation), [])
    test.assertEqual(
        [item for item in repo.list_conversations() if item["user_id"] == user],
        [],
    )
    test.assertEqual(
        [
            item
            for item in repo.list_memories(include_all=True)
            if item.meta.get("user_id") == user
        ],
        [],
    )
    test.assertIsNone(repo.get_relationship(character, user))
    test.assertEqual(repo.list_transactions(user, tenant_id=None), [])
    test.assertEqual(
        [item for item in repo.list_moderation(100, tenant_id=None)
         if item.get("reporter_id") == user],
        [],
    )
    test.assertFalse(repo.is_blocked(user, "target-" + user[2:]))
    test.assertIsNone(repo.get_subscription(user))
    test.assertEqual(
        [item for item in repo.list_proactive(character) if item.get("user_id") == user],
        [],
    )
    test.assertIsNone(repo.get_idempotency("idem-" + user[2:]))
    test.assertEqual(
        [item for item in repo.list_outbox_events(limit=100)
         if item["id"] == "obx-" + user[2:]],
        [],
    )
    test.assertFalse(repo.outbox_offset_recorded("probe", "obx-" + user[2:]))


class InventoryGuardTests(unittest.TestCase):
    def test_sqlite_schema_is_fully_classified(self):
        tables = _sqlite_tables()
        self.assertGreaterEqual(len(tables), 15)
        _assert_classified(tables)

    def test_empty_inventory_fails_instead_of_passing_vacuously(self):
        with self.assertRaises(AssertionError):
            _assert_classified([])

    def test_new_table_without_entry_turns_the_guard_red(self):
        tables = _sqlite_tables()
        with self.assertRaises(AssertionError):
            _assert_classified(tables + ["dsar_probe"])

    def test_exemptions_are_explicit_one_line_reasons(self):
        _assert_exemptions(EXEMPTIONS, _sqlite_tables())
        for table in G_RESEARCH:
            self.assertRegex(EXEMPTIONS[table], r"G[123]")

    def test_permanent_exemptions_are_declared_exemptions(self):
        self.assertLessEqual(set(PERMANENT_EXEMPTIONS), set(EXEMPTIONS))

    def test_temporary_wording_turns_the_guard_red(self):
        exemptions = dict(EXEMPTIONS)
        exemptions["schema_migrations"] = "temporarily exempt for now, revisit later"
        with self.assertRaises(AssertionError):
            _assert_exemptions(exemptions, _sqlite_tables())

    def test_uncited_exemption_turns_the_guard_red(self):
        exemptions = dict(EXEMPTIONS)
        exemptions["jobs"] = "durable job payload can embed user text; swept later"
        with self.assertRaises(AssertionError):
            _assert_exemptions(exemptions, _sqlite_tables())

    def test_stale_exemption_key_turns_the_guard_red(self):
        exemptions = dict(EXEMPTIONS)
        exemptions["nonexistent_table_xyz"] = "stale exemption (#999)"
        with self.assertRaises(AssertionError):
            _assert_exemptions(exemptions, _sqlite_tables())

    @unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
    def test_postgres_schema_matches_sqlite_inventory(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        try:
            rows = repository._fetchall(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
            )
            tables = sorted(row["table_name"] for row in rows)
        finally:
            repository.close()
        self.assertEqual(tables, _sqlite_tables())
        _assert_classified(tables)


class InMemoryEraseCoverageTests(unittest.TestCase):
    def test_every_classified_table_is_erased(self):
        repository = InMemoryRepository()
        _assert_erased(self, repository, _seed(repository, "memory"))


class SqliteEraseCoverageTests(unittest.TestCase):
    def test_every_classified_table_is_erased(self):
        repository = SqliteRepository(":memory:")
        try:
            _assert_erased(self, repository, _seed(repository, "sqlite"))
        finally:
            repository.close()


@unittest.skipUnless(DSN, "set LARES_TEST_POSTGRES_DSN to run Postgres tests")
class PostgresEraseCoverageTests(unittest.TestCase):
    def test_every_classified_table_is_erased(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        try:
            _assert_erased(self, repository, _seed(repository, "postgres"))
        finally:
            repository.close()


if __name__ == "__main__":
    unittest.main()
