"""Table-driven DSAR coverage guard (slice G5 + G4 of #120).

The inventory lives in :mod:`lares.dsar`, and both sides are checked here: every
table that the runtime schema can create must be erased **and** either exported
or carry a named exemption, and the erase-only counters must be named too.
Every table that the
runtime schema can create (``lares.repository.SCHEMA_V1`` / ``OUTBOX_SCHEMA``
plus the migrations applied by ``SqliteRepository``) must either be covered by
an erase assertion or carry an explicit, reasoned exemption. Adding a table is
a data change here; an unlisted table turns the guard red.

Enumeration is runtime, not a second hard-coded list: SQLite is the source of
truth (``sqlite_master`` after the adapter applies the DDL), and the Postgres
inventory is compared against it when ``LARES_TEST_POSTGRES_DSN`` is set.
"""

import functools
import json
import os
import re
import sys
import time
import unittest
from unittest import mock

from lares import dsar
from lares.memory import Memory
from lares.repository import InMemoryRepository, SqliteRepository
from lares.service import App

DSN = os.environ.get("LARES_TEST_POSTGRES_DSN")

# How many arm cases actually executed. The Postgres job sets the DSN, so the
# arm is mandatory there and a skip must be a red rather than a green.
_POSTGRES_ARM_CASES = 0


def _required_postgres_case(test):
    """Run ``test``, turning a skip in a DSN-required arm into a failure."""

    @functools.wraps(test)
    def required(self, *args, **kwargs):
        global _POSTGRES_ARM_CASES
        _POSTGRES_ARM_CASES += 1
        try:
            return test(self, *args, **kwargs)
        except unittest.SkipTest as error:
            raise AssertionError(
                "Postgres arm skipped although LARES_TEST_POSTGRES_DSN is set: %s"
                % (error,)
            ) from error

    return required


def postgres_arm(target):
    """Gate a case on a live Postgres; a configured DSN makes the arm required.

    Without ``LARES_TEST_POSTGRES_DSN`` the case is skipped as before. With it,
    the case must run: a skip would report green while proving nothing, so it
    becomes a failure instead (the #304 failure mode).
    """
    if not DSN:
        return unittest.skip("set LARES_TEST_POSTGRES_DSN to run Postgres tests")(
            target
        )
    if isinstance(target, type):
        for name, value in list(vars(target).items()):
            if name.startswith("test") and callable(value):
                setattr(target, name, _required_postgres_case(value))
        return target
    return _required_postgres_case(target)


# table -> key in ``hard_delete_user_data``'s ``erased`` result. The data
# lives in :mod:`lares.dsar` so the export side reads the same inventory.
COVERED = dsar.ERASE_COVERED
EXEMPTIONS = dsar.ERASE_EXEMPTIONS
EXPORT_SECTIONS = dsar.EXPORT_SECTIONS
EXPORT_EXEMPTIONS = dsar.EXPORT_EXEMPTIONS

# Research slices that still sit in ERASE_EXEMPTIONS and must name their
# slice. ``jobs`` left this list when #174 made it a covered erase class;
# ``lar_state`` left it when ADR 0018 recorded the out-of-scope decision (#852).
G_RESEARCH = ()

# Exemptions whose reason is a permanent property of the table or a recorded
# scope decision, rather than a follow-up slice. Every other exemption must cite
# ``#<issue>`` so the entry cannot outlive the card that removes it. "Permanent"
# is this guard's citation category, not a claim that the audit covers values:
# a new field/key or a value-shape change still needs re-review.
PERMANENT_EXEMPTIONS = frozenset(
    {"schema_migrations", "characters", "model_prices", "lar_state"}
)

# Export exemptions whose reason is structural (a row that is derived, nested,
# or a cache), rather than a slice that will start exporting it.
PERMANENT_EXPORT_EXEMPTIONS = frozenset(
    {"messages", "memory_embeddings", "outbox_consumers", "idempotency_keys"}
    | PERMANENT_EXEMPTIONS
)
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
    # #33 P30a: a scene and its cast belong to the conversation, so an erase
    # must drop both through the conversation ids it removes.
    repo.save_scene(
        {
            "id": "scene-" + tag,
            "conversation_id": conversation,
            "turn_policy": "round_robin",
            "created_at": 1.0,
        }
    )
    repo.join_scene("scene-" + tag, character, "lead", 1.0)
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
    # #625: a replay frame carries the reply text for one of this subject's
    # turns; erase must remove the bytes, not just the conversation lookup.
    repo.append_stream_frame(
        "default", conversation + ":1", 1, "chunk", {"text": "subject reply"}, 1.0
    )
    repo.save_embedding(memory, "test", [0.1, 0.2])
    # #462: one grant on the subject's relic, held by somebody else. Erasing the
    # subject must remove it, because a permission over a deleted relic is a
    # permission with nothing behind it.
    repo.grant_share(
        tenant_id="default",
        memory_id=memory,
        grantee_kind="character",
        grantee_id="chr-grantee-" + tag,
        granted_by=user,
        now=1.0,
    )
    # P12a rows: the episode belongs to this conversation, one link names the
    # subject's memory, and one write decision judged that memory's candidate.
    repo.save_episode(
        {
            "id": "ep-" + tag,
            "tenant_id": "default",
            "conversation_id": conversation,
            "character_id": character,
            "branch_id": "main",
            "ordinal": 0,
            "started_at": 1.0,
            "ended_at": 1.0,
            "turn_start": 1,
            "turn_end": 1,
            "boundary_reason": "conversation_start",
            "meta": {"turn_count": 1},
        }
    )
    repo.link_episode_memory("ep-" + tag, memory)
    repo.save_write_decision(
        {
            "id": "wd-" + tag,
            "tenant_id": "default",
            "character_id": character,
            "branch_id": "main",
            "memory_id": memory,
            "action": "written",
            "reason_code": "new",
            "text": "subject memory",
            "scores": {},
            "source_turn": 1,
            "created_at": 1.0,
        }
    )
    # A rejected decision was judged before any write, so it has no memory to
    # be reached by; it still quotes the candidate text and carries the
    # conversation and user that must erase it.
    repo.save_write_decision(
        {
            "id": "wd-rejected-" + tag,
            "tenant_id": "default",
            "character_id": character,
            "branch_id": "main",
            "memory_id": None,
            "conversation_id": conversation,
            "user_id": user,
            "action": "rejected",
            "reason_code": "empty_text",
            "text": user + "-private",
            "scores": {},
            "source_turn": 1,
            "created_at": 1.0,
        }
    )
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
    # #53: a delivery row is subject data because it references the subject's
    # event; the endpoint itself is tenant configuration and stays exempt.
    repo.save_webhook_endpoint(
        {
            "id": "whe-" + tag,
            "tenant_id": "default",
            "url": "https://hooks.example.com/coverage",
            "secret": "whsec_coverage",
            "events": ["coverage.event"],
            "active": True,
            "created_at": 1.0,
        }
    )
    repo.create_webhook_delivery(
        {
            "endpoint_id": "whe-" + tag,
            "event_id": "evt-" + tag,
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
    # P32a (#35): a receipt names the subject, so an erase must drop it too.
    repo.record_delivery(
        "dec-" + tag,
        "inbox",
        "dk-" + tag,
        now=1.0,
        tenant_id="default",
        user_id=user,
        character_id=character,
    )
    repo.save_proactive_prefs(
        {
            "user_id": user,
            "tenant_id": "default",
            "fatigue": 0.5,
            "fatigue_updated_at": 1.0,
        }
    )
    # #710: an inbox row is the subject's delivery state over a proactive
    # decision, so the erase has to remove it by user_id as well.
    repo.save_inbox_item(
        {
            "id": "inb-" + tag,
            "decision_id": "pd-" + tag,
            "tenant_id": "default",
            "user_id": user,
            "character_id": character,
            "created_at": 1.0,
            "state": "unread",
        }
    )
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
    repo.record_webhook_event(
        "stripe",
        "evt-" + tag,
        "default",
        "charge.succeeded",
        {"user_id": user, "text": user + "-private"},
    )
    repo.append_usage_record(
        {
            "tenant_id": "default",
            "user_id": user,
            "character_id": character,
            "conversation_id": conversation,
            "turn_id": "1",
            "provider": "test",
            "model": "reference",
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "price_version": "coverage",
        }
    )
    repo.save_turn_trace(
        {
            "turn_id": conversation + ":1",
            "tenant_id": "default",
            "user_id": user,
            "conversation_id": conversation,
            "turn": 1,
            "trace_id": "c0ffee" + "0" * 26,
            "spans": [],
            "prompt_hash": None,
            "prompt_preview": None,
            "status": "ok",
            "created_at": 1.0,
            "updated_at": 1.0,
        }
    )
    repo.save_turn_retrieval(
        {
            "turn_id": conversation + ":1",
            "tenant_id": "default",
            "user_id": user,
            "conversation_id": conversation,
            "turn": 1,
            "query_hash": "q" * 64,
            "candidate_count": 1,
            "selected_count": 1,
            "truncated": False,
            "dense": False,
            "candidates": [
                {
                    "memory_id": memory,
                    "kind": "fact",
                    "text": "subject memory",
                    "text_truncated": False,
                    "branch_id": "main",
                    "source_turn": 1,
                    "source_id": None,
                    "status": "active",
                    "rank": 1,
                    "selected": True,
                    "dropped_reason": None,
                    "score": 0.9,
                    "components": {"jaccard": 0.4, "importance": 0.5},
                    "matched_terms": ["subject"],
                    "reason": "matched 1 query term",
                }
            ],
            "created_at": 1.0,
            "updated_at": 1.0,
        }
    )
    repo.save_turn_record({
        "user_id": user, "conversation_id": conversation, "turn": 1,
        "character_id": character, "prompt_text": "private " + tag,
        "output_text": "reply " + tag, "created_at": 1.0,
    })
    repo.enqueue_job(
        {
            "id": "job-" + tag,
            "type": "coverage.event",
            "payload": {"user_id": user},
        }
    )
    repo.save_memory_pattern(
        {
            "tenant_id": "default",
            "user_id": user,
            "pattern": "private topic " + tag,
            "created_at": 1.0,
            "meta": {"source": "coverage"},
        }
    )
    # #55: a pending decision can quote the words before any relic exists.
    repo.save_memory_approval(
        {
            "tenant_id": "default",
            "user_id": user,
            "character_id": character,
            "tool": "write",
            "payload": {"text": "subject approval"},
            "created_at": 1.0,
            "expires_at": 10.0,
        }
    )
    # #46: the asset row is the bytes; erasing the uploader must remove it.
    repo.save_media_asset(
        {
            "id": "media-" + tag,
            "tenant_id": "default",
            "user_id": user,
            "sha256": (tag + "0" * 64)[:64],
            "mime": "image/jpeg",
            "size": 10,
            "state": "quarantined",
            "scan_labels": ["unknown"],
            "decision": "unknown",
            "decision_reason": "coverage",
            "content": b"subject-media",
            "created_at": 1.0,
            "decided_at": None,
            "retention_until": 2.0,
        }
    )
    repo.save_media_review(
        {
            "id": "review-" + tag,
            "tenant_id": "default",
            "asset_id": "media-" + tag,
            "queue": "media",
            "state": "approved",
            "reviewer": "moderator",
            "decision": "approved",
            "note": "coverage",
            "decision_id": "decision-" + tag,
            "created_at": 1.0,
            "decided_at": 1.0,
        }
    )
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
    test.assertEqual(repo.list_memory_patterns(user_id=user), [])
    test.assertEqual(repo.list_memory_approvals(user_id=user), [])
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
    test.assertIsNone(repo.get_media_asset("media-" + user[2:]))
    test.assertIsNone(repo.get_media_review("review-" + user[2:]))
    test.assertIsNone(repo.get_idempotency("idem-" + user[2:]))
    test.assertEqual(
        [item for item in repo.list_outbox_events(limit=100)
         if item["id"] == "obx-" + user[2:]],
        [],
    )
    test.assertFalse(repo.outbox_offset_recorded("probe", "obx-" + user[2:]))
    test.assertEqual(repo.list_turn_traces(user_id=user), [])
    test.assertIsNone(repo.get_turn_record(conversation, 1))
    test.assertEqual(repo.list_turn_retrievals(user_id=user), [])
    test.assertEqual(repo.list_stream_frames("default", conversation + ":1"), [])
    tag = user[2:]
    remaining = repo.list_write_decisions(tenant_id="default", limit=10_000)
    test.assertEqual(
        [
            row
            for row in remaining
            if row["id"] in {"wd-" + tag, "wd-rejected-" + tag}
        ],
        [],
    )
    test.assertGreaterEqual(erased["write_decisions"], 2)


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

    def test_lar_state_is_a_recorded_permanent_exemption(self):
        # "Permanent" here is the guard's citation category: the decision is
        # recorded and has no follow-up issue. Field/key drift is still caught
        # by the audit test; value content in ``pending`` is a writer-level risk
        # recorded in ADR 0018, not something this citation check can see.
        self.assertNotIn("lar_state", G_RESEARCH)
        self.assertIn("lar_state", PERMANENT_EXEMPTIONS)
        self.assertIn("lar_state", PERMANENT_EXPORT_EXEMPTIONS)
        self.assertIn("ADR 0018", EXEMPTIONS["lar_state"])
        self.assertIn("ADR 0018", EXPORT_EXEMPTIONS["lar_state"])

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

    def test_export_inventory_covers_every_table(self):
        self.assertEqual(dsar.missing_export(_sqlite_tables()), [])

    def test_blocks_is_exported_and_not_exempt(self):
        self.assertEqual(dsar.EXPORT_SECTIONS.get("blocks"), "blocks")
        self.assertNotIn("blocks", dsar.EXPORT_EXEMPTIONS)
        self.assertNotIn("blocks", dsar.ERASE_WITHOUT_EXPORT)

    def test_new_table_without_export_entry_turns_the_guard_red(self):
        missing = dsar.missing_export(_sqlite_tables() + ["dsar_probe"])
        self.assertEqual(missing, ["dsar_probe"])

    def test_export_exemptions_are_one_line_reasons(self):
        tables = set(_sqlite_tables())
        self.assertEqual(sorted(set(EXPORT_EXEMPTIONS) - tables), [])
        for table, reason in EXPORT_EXEMPTIONS.items():
            self.assertNotIn("*", table)
            self.assertNotIn("\n", reason)
            self.assertTrue(reason.strip(), table)
            self.assertIsNone(TEMPORARY_WORDING.search(reason), table)
            if table not in PERMANENT_EXPORT_EXEMPTIONS:
                self.assertRegex(reason, r"#\d+", table)

    def test_erase_keys_without_an_export_section_are_named(self):
        erase_keys = set(COVERED.values())
        exported = set(EXPORT_SECTIONS.values())
        self.assertEqual(
            sorted(erase_keys - exported), sorted(dsar.ERASE_WITHOUT_EXPORT)
        )
        for key, reason in dsar.ERASE_WITHOUT_EXPORT.items():
            self.assertTrue(reason.strip(), key)
            self.assertIsNone(TEMPORARY_WORDING.search(reason), key)

    @postgres_arm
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


class SqliteConversationlessTraceGuardTests(unittest.TestCase):
    """#592: the SQL sink anchors a conversation-less trace to ``user_id``."""

    def _trace(self, repository):
        from lares.tracing import TraceCollector, new_trace_id

        return TraceCollector(
            repository,
            turn_id="mcp:" + new_trace_id(),
            trace_id=new_trace_id(),
            tenant_id="default",
            user_id="u1",
            conversation_id=None,
            clock=time.time,
        )

    def test_a_trace_written_after_the_erase_marker_is_refused(self):
        repository = SqliteRepository(":memory:")
        try:
            trace = self._trace(repository)
            repository.hard_delete_user_data(
                "u1",
                marker={
                    "type": "dsar.erased",
                    "payload": {"user_id": "u1"},
                    "session_id": None,
                    "created_at": trace.created_at,
                },
            )
            with trace.span("tool.call", {}):
                pass
            self.assertIsNone(trace.finish())
            self.assertEqual(repository.list_turn_traces(user_id="u1"), [])
        finally:
            repository.close()

    def test_a_live_conversationless_trace_is_written(self):
        repository = SqliteRepository(":memory:")
        try:
            trace = self._trace(repository)
            with trace.span("tool.call", {}):
                pass
            self.assertIsNotNone(trace.finish())
            self.assertEqual(len(repository.list_turn_traces(user_id="u1")), 1)
        finally:
            repository.close()


@postgres_arm
class PostgresEraseCoverageTests(unittest.TestCase):
    def test_every_classified_table_is_erased(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        try:
            _assert_erased(self, repository, _seed(repository, "postgres"))
        finally:
            repository.close()


JOBS_SUBJECT = "job-subject"
JOBS_DECOY = "job-decoy"
JOBS_ANON = "job-anon"


class JobsEraseTests(unittest.TestCase):
    """G1 of #120: a job payload is subject data and is swept structurally (#174).

    The job table carries no ``user_id`` column, so the sweep can only match the
    payload the way the outbox sweep does: by ``user_id``/identifier fields, not
    by substring. A decoy whose prose mentions another user, and a job with no
    linkage at all, must both survive and stay runnable.
    """

    def _seed_jobs(self, repository):
        repository.enqueue_job(
            {
                "id": JOBS_SUBJECT,
                "type": "care",
                "payload": {"user_id": "u-1", "text": "u-1-private"},
            }
        )
        repository.enqueue_job(
            {
                "id": JOBS_DECOY,
                "type": "care",
                "payload": {"user_id": "u-2", "text": "u-2-private"},
            }
        )
        repository.enqueue_job(
            {"id": JOBS_ANON, "type": "care", "payload": {"note": "no linkage"}}
        )

    def _assert_swept(self, repository):
        erased = repository.hard_delete_user_data("u-1")

        remaining = {job["id"] for job in repository.list_jobs(limit=100)}
        self.assertNotIn(
            JOBS_SUBJECT, remaining, "the subject's job survived the erase"
        )
        self.assertEqual(remaining, {JOBS_DECOY, JOBS_ANON})
        self.assertIn("jobs", erased, "erased result must count the jobs sweep")
        self.assertEqual(erased["jobs"], 1)

        claimed = repository.claim_job(now=time.time() + 1.0, lease=60.0)
        self.assertIsNotNone(claimed, "the surviving jobs must still be claimable")
        self.assertIn(claimed["id"], {JOBS_DECOY, JOBS_ANON})

    def test_inmemory_sweeps_the_subject_job(self):
        repository = InMemoryRepository()
        self._seed_jobs(repository)
        self._assert_swept(repository)

    def test_sqlite_sweeps_the_subject_job(self):
        repository = SqliteRepository(":memory:")
        try:
            self._seed_jobs(repository)
            self._assert_swept(repository)
        finally:
            repository.close()

    def test_sqlite_keeps_a_job_whose_payload_is_not_json(self):
        repository = SqliteRepository(":memory:")
        try:
            repository._connection.execute(
                "INSERT INTO jobs (id, tenant_id, type, payload, status, attempts, "
                "max_attempts, available_at, locked_at, error, created_at, updated_at) "
                "VALUES (?, 'default', 'care', ?, 'pending', 0, 3, 1.0, NULL, NULL, "
                "1.0, 1.0)",
                ("job-unreadable", "not json {u-1"),
            )
            repository._connection.commit()

            erased = repository.hard_delete_user_data("u-1")

            self.assertEqual(erased["jobs"], 0)
            rows = repository._connection.execute("SELECT id FROM jobs").fetchall()
            self.assertIn(
                "job-unreadable",
                {row["id"] for row in rows},
                "erase must never delete a job on unreadable JSON",
            )
        finally:
            repository.close()

    @postgres_arm
    def test_postgres_sweeps_the_subject_job(self):
        from lares.postgres import PostgresRepository

        repository = PostgresRepository(DSN)
        try:
            self._seed_jobs(repository)
            self._assert_swept(repository)
        finally:
            repository.close()


class JobsInventoryTests(unittest.TestCase):
    def test_jobs_is_covered_and_no_longer_exempt(self):
        self.assertIn("jobs", dsar.ERASE_COVERED)
        self.assertNotIn("jobs", dsar.ERASE_EXEMPTIONS)
        self.assertEqual(dsar.ERASE_COVERED["jobs"], "jobs")


WEBHOOK_SUBJECT = "evt-g2-subject"
WEBHOOK_DECOY = "evt-g2-decoy"
WEBHOOK_STUB = {"_erased": True, "reason": "dsar"}


class WebhookPayloadEraseTests(unittest.TestCase):
    """G2 of #120: a webhook payload is subject data; its row is delivery state.

    The signed option (a): erase overwrites ``payload`` with a stub and keeps
    ``(provider, event_id)``, so a replayed delivery is rejected both before and
    after the erase. The stub names no field, key, length or hash of the payload
    it replaced.
    """

    def _seed(self, repository):
        repository.record_webhook_event(
            "stripe",
            WEBHOOK_SUBJECT,
            "default",
            "charge.succeeded",
            {"user_id": "u-1", "text": "u-1-private card 4242"},
        )
        repository.record_webhook_event(
            "stripe",
            WEBHOOK_DECOY,
            "default",
            "charge.succeeded",
            {"user_id": "u-2", "text": "u-2-private"},
        )

    def _events(self, repository):
        return {
            event["event_id"]: event
            for event in repository.list_webhook_events(limit=100)
        }

    def _assert_stubbed(self, repository):
        self.assertFalse(
            repository.record_webhook_event(
                "stripe", WEBHOOK_SUBJECT, "default", "charge.succeeded", {}
            ),
            "a delivery recorded before the erase must be rejected",
        )

        erased = repository.hard_delete_user_data("u-1")
        self.assertEqual(erased["webhook_events"], 1)

        events = self._events(repository)
        subject = events[WEBHOOK_SUBJECT]
        self.assertEqual(subject["payload"], WEBHOOK_STUB)
        self.assertEqual(
            (subject["provider"], subject["type"], subject["status"]),
            ("stripe", "charge.succeeded", "processed"),
            "the dedupe and request columns must survive the erase",
        )
        self.assertEqual(
            events[WEBHOOK_DECOY]["payload"],
            {"user_id": "u-2", "text": "u-2-private"},
            "another subject's delivery must survive untouched",
        )
        self.assertNotIn("u-1-private card 4242", json.dumps(events))
        self.assertFalse(
            repository.record_webhook_event(
                "stripe", WEBHOOK_SUBJECT, "default", "charge.succeeded", {}
            ),
            "a replay after the erase must still be rejected",
        )
        self.assertEqual(
            self._events(repository)[WEBHOOK_SUBJECT]["payload"], WEBHOOK_STUB
        )

    def _assert_idempotent(self, repository):
        first = repository.hard_delete_user_data("u-1")
        second = repository.hard_delete_user_data("u-1")
        self.assertEqual(first["webhook_events"], 1)
        self.assertEqual(second["webhook_events"], 0, "the second erase is a no-op")
        self.assertEqual(
            self._events(repository)[WEBHOOK_SUBJECT]["payload"], WEBHOOK_STUB
        )

    # The Stripe handler resolves the subject as ``metadata.user_id or
    # data.object.client_reference_id`` (``lares/payments.py``), so a delivery
    # whose only identity is ``client_reference_id`` must be attributed too.
    def _assert_client_reference_id_erased(self, repository):
        event_id = "evt-g2-crid"
        repository.record_webhook_event(
            "stripe",
            "evt-g2-crid-uid",
            "default",
            "invoice.paid",
            {"user_id": "u-1", "note": "explicit identity"},
        )
        repository.record_webhook_event(
            "stripe",
            event_id,
            "default",
            "checkout.session.completed",
            {
                "id": event_id,
                "type": "checkout.session.completed",
                "data": {
                    "object": {
                        "id": "cs_test_crid",
                        "client_reference_id": "u-1",
                        "customer_details": {
                            "email": "u-1@example.invalid",
                            "name": "U One",
                        },
                    }
                },
            },
        )

        erased = repository.hard_delete_user_data("u-1")

        self.assertEqual(erased["webhook_events"], 2)
        stored = self._events(repository)[event_id]
        self.assertEqual(stored["payload"], WEBHOOK_STUB)
        self.assertNotIn("u-1@example.invalid", json.dumps(stored))
        self.assertNotIn("client_reference_id", json.dumps(stored))

    def test_inmemory_erases_a_client_reference_id_delivery(self):
        repository = InMemoryRepository()
        self._assert_client_reference_id_erased(repository)

    def test_sqlite_erases_a_client_reference_id_delivery(self):
        repository = SqliteRepository(":memory:")
        try:
            self._assert_client_reference_id_erased(repository)
        finally:
            repository.close()

    def test_inmemory_stubs_the_subject_payload(self):
        repository = InMemoryRepository()
        self._seed(repository)
        self._assert_stubbed(repository)

    def test_sqlite_stubs_the_subject_payload(self):
        repository = SqliteRepository(":memory:")
        try:
            self._seed(repository)
            self._assert_stubbed(repository)
        finally:
            repository.close()

    def test_inmemory_erase_is_idempotent(self):
        repository = InMemoryRepository()
        self._seed(repository)
        self._assert_idempotent(repository)

    def test_sqlite_erase_is_idempotent(self):
        repository = SqliteRepository(":memory:")
        try:
            self._seed(repository)
            self._assert_idempotent(repository)
        finally:
            repository.close()

    def _fresh_postgres(self, seed=True):
        import psycopg

        from lares.postgres import PostgresRepository

        # The job runs every Postgres case against one shared database, so a row
        # stubbed by an earlier case makes this case's seed a no-op and reads a
        # correct 0 as a first-erase failure (job 143573832184, 2026-12-02).
        # Each case therefore starts from an empty slice of the table.
        with psycopg.connect(DSN) as connection:
            connection.execute(
                "DELETE FROM webhook_events "
                "WHERE provider = 'stripe' AND event_id LIKE 'evt-g2-%'"
            )
        repository = PostgresRepository(DSN)
        if seed:
            self._seed(repository)
        return repository

    # Each Postgres case gets its own repository: ``_assert_idempotent`` asserts on
    # a first erase over a freshly seeded row, so chaining it after
    # ``_assert_stubbed`` on the same database read a legitimate 0 as a failure
    # (postgres integration job 143568451251, 2026-12-02).
    @postgres_arm
    def test_postgres_stubs_the_subject_payload(self):
        repository = self._fresh_postgres()
        try:
            self._assert_stubbed(repository)
        finally:
            repository.close()

    @postgres_arm
    def test_postgres_erases_a_client_reference_id_delivery(self):
        repository = self._fresh_postgres(seed=False)
        try:
            self._assert_client_reference_id_erased(repository)
        finally:
            repository.close()

    @postgres_arm
    def test_postgres_erase_is_idempotent(self):
        repository = self._fresh_postgres()
        try:
            self._assert_idempotent(repository)
        finally:
            repository.close()


class WebhookInventoryTests(unittest.TestCase):
    def test_webhook_events_is_covered_and_no_longer_exempt(self):
        self.assertEqual(dsar.ERASE_COVERED["webhook_events"], "webhook_events")
        self.assertNotIn("webhook_events", dsar.ERASE_EXEMPTIONS)


class ExportSymmetryTests(unittest.TestCase):
    """The export envelope must carry the subject's bytes and nobody else's."""

    def setUp(self):
        self.repo = SqliteRepository(":memory:")
        self.addCleanup(self.repo.close)
        self.app = App(repository=self.repo)

    def _seed_both_users(self):
        _seed(self.repo, "1")
        _seed(self.repo, "2")
        self.repo.save_subscription(
            {"tenant_id": "default", "user_id": "u-1", "plan": "u1-own-plan",
             "status": "active", "expires_at": 10.0, "updated_at": 1.0}
        )
        self.repo.save_subscription(
            {"tenant_id": "default", "user_id": "u-2", "plan": "u2-secret-plan",
             "status": "active", "expires_at": 10.0, "updated_at": 1.0}
        )
        self.repo.append_event(
            {"id": "evt-own-1", "session_id": "conv-1", "type": "message.user",
             "payload": {"text": "u1-own-event"}, "created_at": 1.0}
        )
        self.repo.append_event(
            {"id": "evt-own-2", "session_id": "conv-2", "type": "message.user",
             "payload": {"text": "u2-secret-event"}, "created_at": 1.0}
        )
        self.repo.append_proactive(
            {"id": "pro-own-1", "character_id": "chr-1", "user_id": "u-1",
             "kind": "decision", "payload": {"note": "u1-own-proactive"},
             "decision": {}, "created_at": 1.0}
        )
        self.repo.append_proactive(
            {"id": "pro-own-2", "character_id": "chr-2", "user_id": "u-2",
             "kind": "decision", "payload": {"note": "u2-secret-proactive"},
             "decision": {}, "created_at": 1.0}
        )
        self.repo.append_outbox_event(
            {"id": "obx-own-1", "type": "message.user", "occurred_at": 1.0,
             "payload": {"user_id": "u-1", "note": "u1-own-outbox"}}
        )
        self.repo.append_outbox_event(
            {"id": "obx-own-2", "type": "message.user", "occurred_at": 1.0,
             "payload": {"user_id": "u-2", "note": "u2-secret-outbox"}}
        )
        # Referential but not owned: erase deletes it, export must not carry it.
        self.repo.append_outbox_event(
            {"id": "obx-u1-conv", "type": "message.user", "occurred_at": 1.0,
             "payload": {"user_id": "u-2", "causation_id": "msg-1"}}
        )
        # Substring trap: erase keeps it, export omits it (not owned either).
        self.repo.append_outbox_event(
            {"id": "obx-u2-mention", "type": "message.user", "occurred_at": 1.0,
             "payload": {"user_id": "u-2", "note": "u1 said hello"}}
        )

    def test_bytes_contain_subject_values_and_none_of_the_other_user(self):
        self._seed_both_users()

        blob = json.dumps(self.app.dsar_export("u-1"), ensure_ascii=False, sort_keys=True)

        for own in (
            "u1-own-plan", "u1-own-event", "u1-own-proactive", "u1-own-outbox"
        ):
            self.assertIn(own, blob)
        for other in (
            "u2-secret-plan", "u2-secret-event", "u2-secret-proactive",
            "u2-secret-outbox", "obx-u1-conv", "obx-u2-mention", "u1 said hello"
        ):
            self.assertNotIn(other, blob)
        self.assertIn("exemptions", blob)
        self.assertIn("outbox_consumers", blob)

    def test_export_sections_match_the_inventory(self):
        self._seed_both_users()

        payload = self.app.dsar_export("u-1")

        for section in set(EXPORT_SECTIONS.values()):
            self.assertIn(section, payload, section)
        self.assertEqual(payload["exemptions"], dsar.export_exemptions())


CAP = 1000  # mirrors the export cap in ``App.dsar_export`` (#149)

TRUNCATED_SECTIONS = {
    "transactions": False,
    "moderation": False,
    "blocks": False,
    "events": False,
    "outbox": False,
    "proactive": False,
    "usage": False,
    "traces": False,
    "retrievals": False,
    "patterns": False,
    "approvals": False,
    # #464
    "shares": False,
}


class ExportRowExemptionTests(unittest.TestCase):
    """Row-level exemptions are named, not silently dropped (#149)."""

    def test_row_exemptions_are_one_line_and_cited(self):
        self.assertIn("outbox.published", dsar.EXPORT_ROW_EXEMPTIONS)
        for key, reason in dsar.EXPORT_ROW_EXEMPTIONS.items():
            self.assertIn(".", key, "row-level keys must not shadow a table")
            self.assertNotIn("*", key)
            self.assertNotIn("\n", reason)
            self.assertTrue(reason.strip(), key)
            self.assertIsNone(TEMPORARY_WORDING.search(reason), key)
            self.assertRegex(reason, r"#\d+", key)

    def test_row_exemptions_never_collide_with_table_names(self):
        tables = set(_sqlite_tables())
        self.assertEqual(sorted(set(dsar.EXPORT_ROW_EXEMPTIONS) & tables), [])


class ExportTruncationTests(unittest.TestCase):
    """A section cut at its cap must say so; a section under it must not (#149)."""

    def setUp(self):
        self.repo = SqliteRepository(":memory:")
        self.addCleanup(self.repo.close)
        self.app = App(repository=self.repo)
        _seed(self.repo, "1")

    def _payload(self):
        return self.app.dsar_export("u-1")

    def _transaction(self, index, user="other"):
        self.repo.append_transaction(
            {
                "id": f"txn-{user}-{index}",
                "tenant_id": "default",
                "user_id": user,
                "sku": "coins.small",
                "amount": 1.0,
                "currency": "usd",
                "provider": "test",
                "status": "paid",
                "created_at": 1.0,
            }
        )

    def _moderation(self, index, reporter="other"):
        self.repo.append_moderation(
            {
                "id": f"mod-{reporter}-{index}",
                "tenant_id": "default",
                "content_type": "message",
                "content_id": f"msg-{index}",
                "action": "report",
                "labels": [],
                "reporter_id": reporter,
                "reason": "spam",
                "created_at": 1.0,
            }
        )

    def _event(self, index, session_id="conv-1"):
        self.repo.append_event(
            {
                "id": f"evt-cap-{index}",
                "session_id": session_id,
                "type": "message.user",
                "payload": {"text": f"cap-{index}"},
                "created_at": 1.0,
            }
        )

    def _outbox(self, index, user="other", occurred_at=1.0):
        self.repo.append_outbox_event(
            {
                "id": f"obx-cap-{index}",
                "type": "coverage.event",
                "occurred_at": occurred_at,
                "payload": {"user_id": user},
            }
        )

    def _proactive(self, index, user="other"):
        self.repo.append_proactive(
            {
                "id": f"pro-cap-{index}",
                "character_id": "chr-1",
                "user_id": user,
                "kind": "decision",
                "payload": {},
                "decision": {},
                "created_at": 1.0,
            }
        )

    def _usage(self, index, created_at=1.0):
        self.repo.append_usage_record(
            {
                "id": f"usg-cap-{index}",
                "tenant_id": "default",
                "user_id": "other",
                "provider": "test",
                "model": "reference",
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "price_version": "coverage",
                "created_at": created_at,
            }
        )

    def test_under_cap_sections_are_all_false(self):
        payload = self._payload()

        self.assertEqual(payload["truncated"], TRUNCATED_SECTIONS)
        self.assertEqual(len(payload["transactions"]), 1)
        self.assertEqual(len(payload["moderation"]), 1)
        # ``_seed`` writes a session-less event whose payload names the
        # subject. Erase sweeps it by the same ownership predicate, so the
        # export must carry it too (#151); before that fix it was silently
        # absent here.
        self.assertEqual(
            [event["id"] for event in payload["events"]], ["evt-1"]
        )
        self.assertEqual(len(payload["outbox"]), 1)
        self.assertEqual(len(payload["proactive"]), 1)
        self.assertEqual(len(payload["traces"]), 1)
        self.assertEqual(len(payload["retrievals"]), 1)

    def test_transactions_at_the_cap_are_reported(self):
        for index in range(CAP):
            self._transaction(index, user="u-1")

        payload = self._payload()

        self.assertEqual(
            payload["truncated"], {**TRUNCATED_SECTIONS, "transactions": True}
        )
        self.assertEqual(len(payload["transactions"]), CAP)

    def test_blocks_at_the_cap_are_reported(self):
        for index in range(CAP):
            self.repo.add_block(
                "u-1", f"target-cap-{index}", tenant_id="default"
            )

        payload = self._payload()

        self.assertEqual(
            payload["truncated"], {**TRUNCATED_SECTIONS, "blocks": True}
        )
        self.assertEqual(len(payload["blocks"]), CAP)

    def test_moderation_is_measured_before_the_reporter_filter(self):
        # The subject's row is oldest; CAP rows from other reporters fill the
        # window, so a filter-after-cut adapter returns [] and stays silent.
        self._moderation(0, reporter="u-1")
        for index in range(CAP):
            self._moderation(index + 1)

        payload = self._payload()

        self.assertEqual(payload["moderation"], [])
        self.assertEqual(
            payload["truncated"], {**TRUNCATED_SECTIONS, "moderation": True}
        )

    def test_outbox_is_measured_before_the_owner_filter(self):
        # The bus lists oldest-first; the subject's row sorts last, outside the
        # first CAP rows, so an owner filter applied after the cut returns [].
        for index in range(CAP):
            self._outbox(index)
        self._outbox("subject", user="u-1", occurred_at=5000.0)

        payload = self._payload()

        # Only the seed row stays inside the refreshed window; the subject's
        # later row is cut, and the flag is the only evidence of that.
        self.assertEqual([row["id"] for row in payload["outbox"]], ["obx-1"])
        self.assertEqual(payload["truncated"], {**TRUNCATED_SECTIONS, "outbox": True})

    def test_events_at_the_cap_are_reported(self):
        for index in range(CAP):
            self._event(index)

        payload = self._payload()

        self.assertEqual(payload["truncated"], {**TRUNCATED_SECTIONS, "events": True})
        self.assertEqual(len(payload["events"]), CAP)

    def test_the_ledger_outcome_rides_on_the_subject_event(self):
        # #34: every ledger row is written from ``append_proactive``, so the
        # export must not return the judgement twice; the row the subject owns
        # gains the outcome its event cannot carry.
        self.repo.append_proactive(
            {
                "id": "pro-ledger",
                "character_id": "chr-1",
                "user_id": "u-1",
                "kind": "decision",
                "payload": {"note": "u1-own-proactive"},
                "decision": {},
                "created_at": 1.0,
            }
        )
        self.repo.record_proactive_outcome("pro-ledger", outcome="reply")

        proactive = self._payload()["proactive"]

        ids = [row["id"] for row in proactive]
        self.assertEqual(ids.count("pro-ledger"), 1)
        row = next(row for row in proactive if row["id"] == "pro-ledger")
        self.assertEqual(row["outcome"], "reply")

    def test_proactive_is_measured_before_the_owner_filter(self):
        self._proactive("subject", user="u-1")
        for index in range(CAP):
            self._proactive(index)

        payload = self._payload()

        self.assertEqual(payload["proactive"], [])
        self.assertEqual(
            payload["truncated"], {**TRUNCATED_SECTIONS, "proactive": True}
        )

    def test_usage_at_the_cap_is_reported(self):
        # The ledger lists newest-first; the subject's seed row is the newest,
        # so an older window of CAP rows must still report itself truncated,
        # and the subject's own row must survive the owner filter (#149).
        for index in range(CAP):
            self._usage(index, created_at=100.0 + index)

        payload = self._payload()

        self.assertEqual(payload["truncated"], {**TRUNCATED_SECTIONS, "usage": True})
        self.assertEqual([row["user_id"] for row in payload["usage"]], ["u-1"])

    def test_delivered_outbox_row_is_named_in_exemptions(self):
        self.repo.append_outbox_event(
            {
                "id": "obx-delivered-1",
                "type": "coverage.event",
                "occurred_at": 1.0,
                "payload": {"user_id": "u-1"},
            }
        )
        claimed = [row["id"] for row in self.repo.claim_outbox_events("probe", limit=10)]
        self.assertIn("obx-delivered-1", claimed)
        self.assertTrue(self.repo.complete_outbox_event("probe", "obx-delivered-1"))

        payload = self._payload()

        self.assertNotIn("obx-delivered-1", [row["id"] for row in payload["outbox"]])
        reason = payload["exemptions"]["outbox.published"]
        self.assertIn("#149", reason)
        self.assertIn("list_outbox_events", reason)


if __name__ == "__main__":
    unittest.main()


@postgres_arm
class PostgresOutboxEraseTests(unittest.TestCase):
    """#105: PG DSAR erase sweeps the subject's outbox rows in one transaction."""

    def setUp(self):
        from lares.postgres import PostgresRepository

        self.repository = PostgresRepository(DSN)

    def tearDown(self):
        self.repository.close()

    def _event(self, user_id, text):
        return self.repository.append_outbox_event(
            {
                "type": "message.user",
                "tenant_id": "default",
                "occurred_at": 1.0,
                "payload": {
                    "user_id": user_id,
                    "conversation_id": "conv_" + user_id,
                    "text": text,
                },
            }
        )

    def test_erase_removes_outbox_rows_naming_the_subject(self):
        kept = self._event("u-keep", "not the subject")
        removed = self._event("u-erase", "the subject's own line")

        erased = self.repository.hard_delete_user_data("u-erase")

        self.assertEqual(erased["outbox"], 1)
        remaining = {
            row["id"] for row in self.repository.list_outbox_events(limit=100)
        }
        self.assertIn(kept["id"], remaining)
        self.assertNotIn(removed["id"], remaining)

    def test_failed_erase_rolls_back_the_outbox_sweep(self):
        removed = self._event("u-erase", "still there if the transaction rolls back")

        with mock.patch(
            "lares.postgres._json_references_user",
            side_effect=RuntimeError("injected mid-erase failure"),
        ):
            with self.assertRaises(RuntimeError):
                self.repository.hard_delete_user_data("u-erase")

        remaining = {
            row["id"] for row in self.repository.list_outbox_events(limit=100)
        }
        self.assertIn(removed["id"], remaining)


# The Postgres coverage test above needs a DSN, so without one a missing DELETE
# in that adapter's statements tuple would pass unnoticed. This reads the
# adapter's own source instead: every table the classification promises must be
# named by a DELETE in ``PostgresRepository.hard_delete_user_data``.
def _postgres_erase_tables() -> set:
    import ast
    import pathlib
    import re

    path = pathlib.Path(__file__).resolve().parents[1] / "lares" / "postgres.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "hard_delete_user_data":
            tables = set()
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    tables.update(re.findall(r"DELETE FROM ([a-z_]+)", child.value))
            return tables
    return set()


class PostgresEraseStatementsTests(unittest.TestCase):
    """A classified table must be deleted by the Postgres adapter too.

    #712 pinned ``proactive_deliveries``; #714 pins ``scenes``; #710 pins
    ``inbox_items``.
    """

    def test_delivery_receipts_are_named_by_a_delete(self):
        self.assertIn("proactive_deliveries", _postgres_erase_tables())

    def test_scenes_are_named_by_a_delete(self):
        self.assertIn("scenes", _postgres_erase_tables())

    def test_scene_members_are_named_by_a_delete(self):
        self.assertIn("scene_members", _postgres_erase_tables())

    def test_inbox_items_are_named_by_a_delete(self):
        self.assertIn("inbox_items", _postgres_erase_tables())

def _adapter_erase_named_tables(module: str) -> set:
    """Tables named by a write in the adapter module's erase method.

    ``hard_delete_user_data`` is written in SQL, so its statements are readable
    as constants: every ``DELETE FROM <table>`` removes rows and every
    ``UPDATE <table>`` overwrites subject payload with a stub (``webhook_events``
    is erased that way). Reading the source is what makes this guard work
    without a DSN: the DSN-gated coverage test cannot see a statement list that
    never runs, which is how the same drift landed three times.
    """
    import ast
    import pathlib
    import re

    path = pathlib.Path(__file__).resolve().parents[1] / "lares" / module
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "hard_delete_user_data":
            for child in ast.walk(node):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    names.update(
                        re.findall(r"(?:DELETE FROM|UPDATE) ([a-z_]+)", child.value)
                    )
    return names


class AdapterEraseStatementConsistencyTests(unittest.TestCase):
    """Every classified table is erased by every adapter, not just by one.

    #710, #712 and #714 were each a table that the DSAR inventory classified
    while one adapter's erase method never named it: the subject erase then
    reported the table as cleared while its rows stayed behind. Patching a
    fourth table the same way is not the fix; this holds both statement lists
    to the one inventory.
    """

    def test_postgres_statement_list_names_every_classified_table(self):
        named = _adapter_erase_named_tables("postgres.py")
        self.assertEqual(sorted(set(COVERED) - named), [])

    def test_sqlite_statement_list_names_every_classified_table(self):
        named = _adapter_erase_named_tables("repository.py")
        self.assertEqual(sorted(set(COVERED) - named), [])

    def test_a_missing_statement_turns_the_guard_red(self):
        named = _adapter_erase_named_tables("postgres.py") - {"memories"}
        self.assertEqual(sorted(set(COVERED) - named), ["memories"])


class PostgresArmGuardTests(unittest.TestCase):
    """A skipped arm in a DSN job is a red, not a green (#304 failure mode)."""

    def _run(self, case_class):
        # The probe arm below increments the counter exactly as a real arm
        # would. Snapshot and restore it so a probe can never satisfy the
        # empty-arm backstop in ``tearDownModule``.
        module = sys.modules[__name__]
        saved = module._POSTGRES_ARM_CASES
        module._POSTGRES_ARM_CASES = 0
        try:
            suite = unittest.TestLoader().loadTestsFromTestCase(case_class)
            result = unittest.TestResult()
            suite.run(result)
        finally:
            module._POSTGRES_ARM_CASES = saved
        return result

    def test_the_empty_arm_backstop_still_fires(self):
        module = sys.modules[__name__]
        saved = module._POSTGRES_ARM_CASES
        module._POSTGRES_ARM_CASES = 0
        try:
            with mock.patch.object(module, "DSN", "postgresql://probe/lares"):
                with self.assertRaises(AssertionError):
                    module.tearDownModule()
        finally:
            module._POSTGRES_ARM_CASES = saved

    def test_a_required_arm_that_skips_fails(self):
        with mock.patch.object(
            sys.modules[__name__], "DSN", "postgresql://probe/lares"
        ):

            class SkippingArm(unittest.TestCase):
                @postgres_arm
                def test_arm(self):
                    self.skipTest("postgres vanished mid-run")

            result = self._run(SkippingArm)
        self.assertEqual(result.skipped, [])
        self.assertEqual(len(result.failures), 1)
        self.assertIn(
            "Postgres arm skipped although LARES_TEST_POSTGRES_DSN is set",
            result.failures[0][1],
        )

    def test_the_same_case_is_still_a_skip_without_a_dsn(self):
        with mock.patch.object(sys.modules[__name__], "DSN", None):

            class SkippingArm(unittest.TestCase):
                @postgres_arm
                def test_arm(self):
                    self.skipTest("postgres vanished mid-run")

            result = self._run(SkippingArm)
        self.assertEqual(len(result.skipped), 1)
        self.assertEqual(result.failures, [])


def tearDownModule():
    if DSN and not _POSTGRES_ARM_CASES:
        raise AssertionError(
            "LARES_TEST_POSTGRES_DSN is set but no Postgres arm case ran"
        )
