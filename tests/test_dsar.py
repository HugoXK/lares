import contextlib
import io
import json
import os
import tempfile
import unittest
import warnings
from unittest.mock import patch

from lares import cli, dsar
from lares.app import App
from lares.memory import SCOPES, Memory
from lares.repository import InMemoryRepository, SqliteRepository
from lares.tracing import MAX_SPANS, TraceCollector, new_trace_id, start_turn_trace

# Every table ``hard_delete_user_data`` touches, for atomicity assertions.
ERASED_TABLES = (
    "memory_embeddings",
    "events",
    "messages",
    "conversations",
    "memories",
    "relationships",
    "transactions",
    "moderation_logs",
    "subscriptions",
    "proactive_events",
)


def table_counts(repo):
    return {
        table: repo._connection.execute(
            f"SELECT COUNT(*) AS n FROM {table}"
        ).fetchone()[0]
        for table in ERASED_TABLES
    }


def make_app(repository=None, **kwargs):
    app = App(repository=repository, **kwargs)
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the ledger."],
        }
    )
    return app, character


def seed_activity(app, character, user_id):
    conversation = app.create_conversation(
        {"character_id": character["id"], "user_id": user_id}
    )
    app.post_message(conversation["id"], {"text": "I prefer tea over coffee."})
    app.buy_coins({"user_id": user_id, "amount": 4.99})
    app.report(
        {
            "content_type": "message",
            "content_id": "m1",
            "reporter_id": user_id,
            "reason": "spam",
        }
    )
    return conversation


class DsarTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = seed_activity(self.app, self.character, "u1")

    def _dispatch(self, method, path, body=None, headers=None):
        status, payload = self.app.dispatch(method, path, body or {}, headers or {})
        return status, payload

    def test_export_contains_all_user_data(self):
        status, payload = self._dispatch("GET", "/v1/dsar/u1/export")
        self.assertEqual(status, 200)
        self.assertEqual(payload["user_id"], "u1")
        self.assertEqual(len(payload["memories"]), 1)
        self.assertEqual(len(payload["conversations"]), 1)
        self.assertEqual(len(payload["conversations"][0]["messages"]), 2)
        self.assertEqual(len(payload["transactions"]), 1)
        self.assertEqual(len(payload["moderation"]), 1)
        self.assertEqual(len(payload["relationships"]), 1)

    def test_export_returns_relationship_events_with_decoded_delta(self):
        # #777: ``delta_json`` is the storage shape, so exporting it verbatim
        # nests one JSON document inside another and the subject has to decode
        # twice to read a single delta.
        self.app.repo.apply_event(
            self.character["id"], "u1", "promise_kept", {"trust": 0.2},
            source_turn=3, conversation_id=self.conversation["id"],
        )
        status, payload = self._dispatch("GET", "/v1/dsar/u1/export")
        self.assertEqual(status, 200)
        event = payload["relationships"][0]["events"][-1]
        self.assertEqual(event["delta"], {"trust": 0.2})
        self.assertNotIn("delta_json", event)
        self.assertEqual(event["conversation_id"], self.conversation["id"])

    def test_export_excludes_other_users(self):
        other_conversation = seed_activity(self.app, self.character, "u2")
        status, payload = self._dispatch("GET", "/v1/dsar/u1/export")
        self.assertEqual(status, 200)
        self.assertEqual(
            [conversation["user_id"] for conversation in payload["conversations"]],
            ["u1"],
        )
        self.assertTrue(
            all(memory["meta"]["user_id"] == "u1" for memory in payload["memories"])
        )
        self.assertEqual(other_conversation["user_id"], "u2")

    def test_export_returns_only_the_subjects_blocks_across_tenants(self):
        self.app.repo.add_block("u1", "target-a", tenant_id="tenant-a")
        self.app.repo.add_block("u1", "target-b", tenant_id="tenant-b")
        self.app.repo.add_block("u2", "target-c", tenant_id="tenant-a")
        # The subject is only the target here: those rows are not theirs.
        self.app.repo.add_block("u2", "u1", tenant_id="tenant-b")

        status, payload = self._dispatch("GET", "/v1/dsar/u1/export")

        self.assertEqual(status, 200)
        self.assertFalse(payload["truncated"]["blocks"])
        self.assertEqual(
            {
                (row["tenant_id"], row["user_id"], row["target_id"])
                for row in payload["blocks"]
            },
            {("tenant-a", "u1", "target-a"), ("tenant-b", "u1", "target-b")},
        )
        self.assertEqual(len(payload["blocks"]), 2)
        for row in payload["blocks"]:
            self.assertEqual(
                set(row), {"tenant_id", "user_id", "target_id", "created_at"}
            )
            self.assertIsInstance(row["created_at"], float)

    def _seed_scoped_relics(self, app, user_id="u1"):
        relics = {}
        for scope, text in (
            ("user_profile", "I live in Berlin."),
            ("character", "Aurelia keeps the ledger."),
            ("conversation", "We talked about tea."),
        ):
            memory = Memory(
                id="relic_" + scope,
                kind="fact",
                text=text,
                importance=0.5,
                created_at=app.now(),
                meta={"user_id": user_id, "scope": scope},
            )
            app.repo.save_memory(memory)
            relics[scope] = memory.id
        return relics

    def _relic_texts(self, app):
        return {
            memory.text
            for memory in app.repo.list_memories(include_all=True)
            if memory.meta.get("user_id") == "u1"
        }

    def test_export_reports_per_scope_counts(self):
        relics = self._seed_scoped_relics(self.app)

        status, payload = self._dispatch("GET", "/v1/dsar/u1/export")
        self.assertEqual(status, 200)
        self.assertEqual(set(payload["scope_counts"]), set(SCOPES))
        for scope in relics:
            self.assertGreaterEqual(payload["scope_counts"][scope], 1)

    def test_erase_limited_to_named_scopes(self):
        relics = self._seed_scoped_relics(self.app)

        payload = self.app.dsar_erase("u1", scopes=["user_profile"])
        self.assertEqual(payload["erased"]["memories"], 1)

        remaining = {
            memory.id
            for memory in self.app.repo.list_memories(include_all=True)
        }
        self.assertNotIn(relics["user_profile"], remaining)
        self.assertIn(relics["character"], remaining)
        self.assertIn(relics["conversation"], remaining)

    def test_erase_leaves_unrequested_scopes_intact(self):
        self._seed_scoped_relics(self.app)
        before = self._relic_texts(self.app)

        self.app.dsar_erase("u1", scopes=["conversation"])

        after = self._relic_texts(self.app)
        self.assertIn("I live in Berlin.", after)
        self.assertIn("Aurelia keeps the ledger.", after)
        self.assertNotIn("We talked about tea.", after)
        self.assertEqual(before - {"We talked about tea."}, after)

    def test_scoped_erase_removes_write_decision_text(self):
        relics = self._seed_scoped_relics(self.app)
        erased_decision = self.app.repo.save_write_decision(
            {
                "memory_id": relics["conversation"],
                "user_id": "u1",
                "action": "written",
                "reason_code": "admitted",
                "text": "We talked about tea.",
            }
        )
        kept = self.app.repo.save_write_decision(
            {
                "memory_id": relics["user_profile"],
                "user_id": "u1",
                "action": "written",
                "reason_code": "admitted",
                "text": "I live in Berlin.",
            }
        )

        payload = self.app.dsar_erase("u1", scopes=["conversation"])
        self.assertEqual(payload["erased"]["write_decisions"], 1)

        remaining = self.app.repo.list_write_decisions(limit=1000)
        remaining_ids = {row["id"] for row in remaining}
        self.assertNotIn(erased_decision["id"], remaining_ids)
        self.assertIn(kept["id"], remaining_ids)
        self.assertNotIn(
            "We talked about tea.", [row["text"] for row in remaining]
        )
        remaining_memory_ids = {
            memory.id
            for memory in self.app.repo.list_memories(include_all=True)
        }
        self.assertNotIn(relics["conversation"], remaining_memory_ids)
        self.assertIn(relics["user_profile"], remaining_memory_ids)

    def test_scoped_erase_hides_write_decision_text_from_audit_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo = SqliteRepository(path)
            self.addCleanup(repo.close)
            app, _ = make_app(repository=repo)
            relics = self._seed_scoped_relics(app)
            repo.save_write_decision(
                {
                    "memory_id": relics["conversation"],
                    "user_id": "u1",
                    "action": "written",
                    "reason_code": "admitted",
                    "text": "We talked about tea.",
                }
            )

            app.dsar_erase("u1", scopes=["conversation"])

            remaining = repo.list_write_decisions(limit=1000)
            self.assertFalse(
                any(row.get("text") == "We talked about tea." for row in remaining)
            )
            out = io.StringIO()
            url = "sqlite:///" + path
            with patch.dict(os.environ, {"LARES_DATABASE_URL": url}, clear=False):
                with contextlib.redirect_stdout(out):
                    code = cli.main(["audit", "writes", "--json"])
            self.assertEqual(code, 0)
            self.assertNotIn("We talked about tea.", out.getvalue())
            self.assertEqual(json.loads(out.getvalue()), [])

    def test_scoped_erase_records_its_selection_in_the_marker(self):
        self._seed_scoped_relics(self.app)

        self.app.dsar_erase("u1", scopes=["user_profile"])

        marker = next(
            event
            for event in self.app.repo.list_events(limit=1000)
            if event["type"] == "dsar.erased"
        )
        self.assertEqual(marker["payload"]["scopes"], ["user_profile"])
        self.assertEqual(marker["payload"]["erased"]["memories"], 1)

    def test_erase_is_atomic_when_one_scope_fails(self):
        class FaultyConnection:
            """Proxy that fails on the embeddings delete, delegates the rest."""

            def __init__(self, real, fail_on):
                self._real = real
                self._fail_on = fail_on

            def execute(self, sql, *args, **kwargs):
                if isinstance(sql, str) and sql.startswith(self._fail_on):
                    raise RuntimeError("injected failure at embeddings delete")
                return self._real.execute(sql, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._real, name)

        app, character = make_app(repository=SqliteRepository(":memory:"))
        repo = app.repo
        self.addCleanup(repo.close)
        self._seed_scoped_relics(app)
        before = {
            memory.id
            for memory in repo.list_memories(include_all=True)
        }

        real_connection = repo._connection
        repo._connection = FaultyConnection(
            real_connection, "DELETE FROM memory_embeddings"
        )
        try:
            with self.assertRaises(RuntimeError):
                app.dsar_erase("u1", scopes=["user_profile"])
        finally:
            repo._connection = real_connection

        self.assertEqual(
            {memory.id for memory in repo.list_memories(include_all=True)},
            before,
        )
        self.assertFalse(
            any(
                event["type"] == "dsar.erased"
                for event in repo.list_events(limit=1000)
            )
        )

    def test_erase_does_not_mix_numbered_and_unnamed_placeholders(self):
        """Python 3.14 rejects mixing numbered with unnamed placeholders.

        The erase path used to bind a 1-tuple to a statement holding both an
        unnamed ``?`` and a numbered ``?``-plus-index placeholder; sqlite3
        only tolerated that with a deprecation warning, and 3.14 raises
        ``ProgrammingError`` instead. The event DELETE also has to keep
        matching by session *and* by payload owner.
        """
        app, character = make_app(repository=SqliteRepository(":memory:"))
        repo = app.repo
        self.addCleanup(repo.close)
        u1_conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        u2_conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u2"}
        )
        # u1 event reached through its session ...
        repo.append_event(
            {
                "type": "message.user",
                "session_id": u1_conversation["id"],
                "payload": {"text": "I prefer tea over coffee."},
                "created_at": app.now(),
            }
        )
        # ... and a u1 event with no session, only a payload owner.
        repo.append_event(
            {
                "type": "memory.written",
                "session_id": None,
                "payload": {"user_id": "u1"},
                "created_at": app.now(),
            }
        )
        # u2's event must survive.
        repo.append_event(
            {
                "type": "message.user",
                "session_id": u2_conversation["id"],
                "payload": {"text": "Coffee for me."},
                "created_at": app.now(),
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            status, payload = app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertEqual(payload["erased"]["events"], 2)

        remaining = repo.list_events(limit=100)
        self.assertEqual(
            sorted(event["type"] for event in remaining),
            ["dsar.erased", "message.user"],
        )
        erased_marker = next(
            event for event in remaining if event["type"] == "dsar.erased"
        )
        self.assertEqual(erased_marker["payload"]["user_id"], "u1")
        u2_events = [
            event
            for event in remaining
            if event["session_id"] == u2_conversation["id"]
        ]
        self.assertEqual(len(u2_events), 1)
        self.assertEqual(u2_events[0]["payload"]["text"], "Coffee for me.")

    def test_erase_removes_subject_outbox_events(self):
        for repository in (
            InMemoryRepository(),
            SqliteRepository(":memory:"),
        ):
            with self.subTest(repository=type(repository).__name__):
                self.addCleanup(repository.close)
                try:
                    app, _ = make_app(repository=repository)
                    kept = repository.append_outbox_event(
                        {
                            "type": "message.user",
                            "tenant_id": "default",
                            "occurred_at": 1.0,
                            "payload": {
                                "user_id": "u2",
                                "text": "u1 is mentioned in passing",
                            },
                        }
                    )
                    removed = repository.append_outbox_event(
                        {
                            "type": "message.user",
                            "tenant_id": "default",
                            "occurred_at": 1.0,
                            "payload": {
                                "user_id": "u1",
                                "conversation_id": "conv_u1",
                                "text": "My card is 4111 1111 1111 1111.",
                            },
                        }
                    )
                    repository.record_outbox_offset("probe", removed["id"])

                    status, payload = app.dispatch(
                        "POST", "/v1/dsar/u1/erase", {}
                    )

                    self.assertEqual(status, 200)
                    self.assertEqual(payload["erased"]["outbox"], 1)
                    remaining = repository.claim_outbox_events(
                        "probe", now=10.0
                    )
                    self.assertEqual(
                        [row["id"] for row in remaining], [kept["id"]]
                    )
                    self.assertNotIn(
                        removed["id"], [row["id"] for row in remaining]
                    )
                    self.assertNotIn(
                        "4111 1111 1111 1111",
                        str(remaining[0]["payload"]),
                    )
                    self.assertFalse(
                        repository.outbox_offset_recorded(
                            "probe", removed["id"]
                        )
                    )
                finally:
                    repository.close()

    def test_erase_removes_everything(self):
        seed_activity(self.app, self.character, "u2")

        status, payload = self._dispatch("POST", "/v1/dsar/u1/erase")
        self.assertEqual(status, 200)
        self.assertGreater(payload["erased"]["memories"], 0)
        self.assertGreater(payload["erased"]["messages"], 0)
        self.assertEqual(payload["erased"]["conversations"], 1)
        self.assertGreaterEqual(payload["erased"]["relationships"], 1)
        self.assertGreaterEqual(payload["erased"]["transactions"], 1)

        remaining_conversations = [
            conversation
            for conversation in self.app.repo.list_conversations()
        ]
        self.assertEqual(
            [conversation["user_id"] for conversation in remaining_conversations],
            ["u2"],
        )

        memories = self.app.repo.list_memories(include_all=True)
        self.assertTrue(
            all(memory.meta.get("user_id") != "u1" for memory in memories)
        )

        transactions = self.app.repo.list_transactions("u1", limit=100)
        self.assertEqual(transactions, [])

        events = self.app.repo.list_events(limit=1000)
        marker = next(
            event for event in events if event["type"] == "dsar.erased"
        )
        # The marker is written by the erase itself, counts included.
        self.assertEqual(marker["payload"]["user_id"], "u1")
        self.assertEqual(marker["payload"]["erased"], payload["erased"])

    def test_erase_is_atomic_when_a_delete_fails(self):
        """A mid-way failure must roll the whole erase back, marker included."""

        class FaultyConnection:
            """Proxy that fails on the messages DELETE, delegates the rest."""

            def __init__(self, real, fail_on):
                self._real = real
                self._fail_on = fail_on

            def execute(self, sql, *args, **kwargs):
                if isinstance(sql, str) and sql.startswith(self._fail_on):
                    raise RuntimeError("injected failure at messages delete")
                return self._real.execute(sql, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._real, name)

        app, character = make_app(repository=SqliteRepository(":memory:"))
        repo = app.repo
        self.addCleanup(repo.close)
        seed_activity(app, character, "u1")
        before = table_counts(repo)

        real_connection = repo._connection
        repo._connection = FaultyConnection(real_connection, "DELETE FROM messages")
        try:
            status, payload = app.dispatch("POST", "/v1/dsar/u1/erase", {})
        finally:
            repo._connection = real_connection

        self.assertEqual(status, 500)
        self.assertEqual(payload["error"]["code"], "internal_error")
        self.assertEqual(table_counts(repo), before)
        self.assertFalse(
            any(
                event["type"] == "dsar.erased"
                for event in repo.list_events(limit=1000)
            )
        )

    def test_erase_removes_embeddings(self):
        memories = self.app.repo.list_memories(include_all=True)
        self.assertTrue(
            self.app.repo.get_embeddings([memory.id for memory in memories])
        )

        status, payload = self._dispatch("POST", "/v1/dsar/u1/erase")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["erased"]["embeddings"], 1)
        self.assertEqual(
            self.app.repo.get_embeddings([memory.id for memory in memories]), {}
        )

    def test_erase_is_idempotent(self):
        status, first = self._dispatch("POST", "/v1/dsar/u1/erase")
        self.assertEqual(status, 200)
        status, second = self._dispatch("POST", "/v1/dsar/u1/erase")
        self.assertEqual(status, 200)
        self.assertEqual(sum(second["erased"].values()), 0)

    def test_erase_requires_owner_or_admin_when_auth_enabled(self):
        app, character = make_app(
            token="operator-secret", auth_secret="secret"
        )
        seed_activity(app, character, "u1")
        seed_activity(app, character, "u2")

        status, session = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "u1"},
            {"Authorization": "Bearer operator-secret"},
        )
        self.assertEqual(status, 201)
        owner = {"Authorization": f"Bearer {session['token']}"}

        status, _ = app.dispatch("GET", "/v1/dsar/u2/export", {}, owner)
        self.assertEqual(status, 403)

        status, payload = app.dispatch("GET", "/v1/dsar/u1/export", {}, owner)
        self.assertEqual(status, 200)
        self.assertEqual(payload["user_id"], "u1")

    def test_forged_session_cannot_reach_another_users_dsar(self):
        app, character = make_app(token="operator-secret", auth_secret="secret")
        seed_activity(app, character, "u1")
        seed_activity(app, character, "u2")

        status, payload = app.dispatch(
            "POST", "/v1/auth/session", {"user_id": "u2"}
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "authentication_required")

        status, session = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "u1"},
            {"Authorization": "Bearer operator-secret"},
        )
        self.assertEqual(status, 201)
        owner = {"Authorization": f"Bearer {session['token']}"}

        status, payload = app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "u2"},
            owner,
        )
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "forbidden")

        status, _ = app.dispatch("GET", "/v1/dsar/u2/export", {}, owner)
        self.assertEqual(status, 403)

    def test_static_token_is_operator_equivalent(self):
        app, character = make_app(token="operator-secret")
        seed_activity(app, character, "u1")
        status, payload = app.dispatch(
            "GET",
            "/v1/dsar/u1/export",
            {},
            {"Authorization": "Bearer operator-secret"},
        )
        self.assertEqual(status, 200)

    def test_sqlite_erasure(self):
        app, character = make_app(repository=SqliteRepository(":memory:"))
        self.addCleanup(app.repo.close)
        seed_activity(app, character, "u1")

        status, payload = app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertGreater(payload["erased"]["memories"], 0)
        self.assertEqual(payload["erased"]["conversations"], 1)

        status, export = app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["conversations"], [])
        self.assertEqual(export["memories"], [])


class DsarEraseLedgerTests(unittest.TestCase):
    """#612: a subject erase reports one key per real table, on every adapter.

    The parametrisation is the point: the key is added once per adapter, and a
    test that only constructed the in-memory repository would let the SQL pair
    drift apart from it again.
    """

    def _adapters(self):
        yield "memory", InMemoryRepository()

        sqlite = SqliteRepository(":memory:")
        self.addCleanup(sqlite.close)
        yield "sqlite", sqlite

        dsn = os.environ.get("LARES_TEST_POSTGRES_DSN")
        if not dsn:
            return
        from lares.postgres import PostgresRepository

        postgres = PostgresRepository(dsn)
        self.addCleanup(postgres.close)
        yield "postgres", postgres

    def test_the_table_a_subject_erase_cannot_reach_is_still_counted(self):
        for name, repository in self._adapters():
            with self.subTest(adapter=name):
                app, character = make_app(repository=repository)
                seed_activity(app, character, "u1")
                erased = app.dsar_erase("u1")["erased"]

                self.assertEqual(erased["lar_state"], 0)
                self.assertEqual(erased["memories"], 1, "the other counters moved")
                marker = next(
                    event
                    for event in repository.list_events()
                    if event["type"] == "dsar.erased"
                )
                self.assertEqual(marker["payload"]["erased"]["lar_state"], 0)
                self.assertIn("lar_state", dsar.ERASE_EXEMPTIONS)

class DsarSessionlessEventExportTests(unittest.TestCase):
    """#151: erase and export must attribute events with the same predicate.

    ``billing.*`` events carry no ``session_id``; the payload names the
    subject. Erase has always swept ``session_id OR payload.user_id``, while
    export walked only the subject's conversations, so rows the erase deleted
    were silently absent from the copy handed to the data subject.
    """

    def _export(self, app, user_id="u1"):
        status, export = app.dispatch("GET", f"/v1/dsar/{user_id}/export", {})
        self.assertEqual(status, 200)
        return export

    def _billing_events(self, export):
        return [
            event
            for event in export["events"]
            if str(event.get("type", "")).startswith("billing.")
        ]

    def test_sessionless_billing_events_are_exported(self):
        for repository in (InMemoryRepository(), SqliteRepository(":memory:")):
            with self.subTest(repository=type(repository).__name__):
                app, character = make_app(repository=repository)
                self.addCleanup(repository.close)
                conversation = app.create_conversation(
                    {"character_id": character["id"], "user_id": "u1"}
                )
                app.post_message(conversation["id"], {"text": "hello"})
                app.buy_coins({"user_id": "u1", "amount": 4.99})
                app.create_subscription({"user_id": "u1", "plan": "plus"})

                billing = self._billing_events(self._export(app))
                self.assertEqual(
                    sorted(event["type"] for event in billing),
                    ["billing.coins", "billing.subscribed"],
                )
                for event in billing:
                    self.assertEqual(event["payload"]["user_id"], "u1")
                    self.assertIsNone(event["session_id"])

    def test_other_users_sessionless_billing_is_not_exported(self):
        app, character = make_app()
        app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        app.buy_coins({"user_id": "u2", "amount": 1.0})

        export = self._export(app)
        self.assertNotIn(
            "billing.coins", [event["type"] for event in export["events"]]
        )
        self.assertFalse(
            [
                event
                for event in export["events"]
                if (event.get("payload") or {}).get("user_id") == "u2"
            ]
        )

    def test_event_matching_both_attributes_is_exported_once(self):
        app, character = make_app()
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        # Both sides of the predicate match: the session belongs to the
        # subject *and* the payload names the subject. A naive OR-join that
        # concatenates the two selections returns this row twice.
        app.repo.append_event(
            {
                "type": "message.assistant",
                "session_id": conversation["id"],
                "payload": {"user_id": "u1", "text": "matches both sides"},
                "created_at": app.now(),
            }
        )

        export = self._export(app)
        ids = [
            event["id"]
            for event in export["events"]
            if (event.get("payload") or {}).get("text") == "matches both sides"
        ]
        self.assertEqual(
            len(ids), 1, "dual-attributed row exported %d times" % len(ids)
        )

    def test_every_exported_event_is_erased_by_the_same_erase(self):
        app, character = make_app()
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        app.post_message(conversation["id"], {"text": "hello"})
        app.buy_coins({"user_id": "u1", "amount": 4.99})
        app.create_subscription({"user_id": "u1", "plan": "plus"})
        app.create_conversation(
            {"character_id": character["id"], "user_id": "u2"}
        )
        app.buy_coins({"user_id": "u2", "amount": 1.0})

        exported_ids = {event["id"] for event in self._export(app)["events"]}
        self.assertTrue(exported_ids)

        status, payload = app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)

        remaining = app.repo.list_events(limit=1000)
        remaining_ids = {event["id"] for event in remaining}
        # Compared by fresh event ids, not counts: erase writes its own
        # ``dsar.erased`` marker and export caps at 1000 rows, so count
        # equality is not the invariant (#151 acceptance #4).
        self.assertEqual(exported_ids & remaining_ids, set())
        self.assertGreaterEqual(payload["erased"]["events"], len(exported_ids))
        self.assertEqual(
            [
                event["payload"]["user_id"]
                for event in remaining
                if event["type"] == "billing.coins"
            ],
            ["u2"],
        )


if __name__ == "__main__":
    unittest.main()


class DsarShareExportTests(unittest.TestCase):
    """#464: export lists grants and per-scope counts without leaking text."""

    def setUp(self):
        from lares.memory import new_memory

        self.repo = InMemoryRepository()
        self.app, self.character = make_app(self.repo)
        self.other, _ = make_app(self.repo)
        self.user = "u-1"
        self.new_memory = new_memory

        # One profile fact, one character fact, and a relic that declares no
        # scope at all: the third case is why the counts come from the resolver
        # rather than from ``meta["scope"]``.
        self.profile_id = "mem-profile"
        self.repo.save_memory(
            new_memory(
                "fact",
                "the user lives in Berlin",
                id=self.profile_id,
                meta={"scope": "user_profile", "user_id": self.user},
            )
        )
        self.character_id = "mem-character"
        self.repo.save_memory(
            new_memory(
                "fact",
                "the user lives in Munich",
                id=self.character_id,
                meta={
                    "user_id": self.user,
                    "character_id": self.character["id"],
                },
            )
        )
        self.repo.grant_share(
            tenant_id="default",
            memory_id=self.profile_id,
            grantee_kind="character",
            grantee_id=self.character["id"],
            granted_by="operator",
        )

    def test_export_reports_scope_counts_and_shares(self):
        payload = self.app.dsar_export(self.user)

        # #466 keeps every scope in the map, zeros included; the character relic
        # above declares no scope and is counted where its provenance resolves.
        self.assertEqual(
            payload["scope_counts"],
            {"conversation": 0, "character": 1, "user_profile": 1, "world": 0},
        )

        self.assertEqual(len(payload["shares"]), 1)
        row = payload["shares"][0]
        self.assertEqual(row["memory_id"], self.profile_id)
        self.assertEqual(row["grantee_kind"], "character")
        self.assertEqual(row["direction"], "granted_by_subject")
        self.assertIn("shares", payload["truncated"])
        self.assertFalse(payload["truncated"]["shares"])

    def test_share_rows_carry_no_relic_text(self):
        payload = self.app.dsar_export(self.user)
        blob = repr(payload["shares"])
        self.assertNotIn("Berlin", blob)
        self.assertNotIn("Munich", blob)

    def test_grants_over_the_subjects_own_relics_are_listed_both_ways(self):
        """Who may read *my* relic is mine to know, even when the grantee is not me."""

        self.repo.grant_share(
            tenant_id="default",
            memory_id=self.character_id,
            grantee_kind="character",
            grantee_id="someone-else",
            granted_by="u-1",
        )
        payload = self.app.dsar_export(self.user)
        rows = [row for row in payload["shares"] if row["grantee_id"] == "someone-else"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["direction"], "granted_by_subject")

    def test_a_third_partys_grants_stay_out_of_the_export(self):
        stranger = self.new_memory(
            "fact",
            "a stranger's relic",
            id="mem-stranger",
            meta={"scope": "user_profile", "user_id": "u-9"},
        )
        self.repo.save_memory(stranger)
        self.repo.grant_share(
            tenant_id="default",
            memory_id="mem-stranger",
            grantee_kind="character",
            grantee_id="someone-else",
            granted_by="u-9",
        )
        payload = self.app.dsar_export(self.user)
        memory_ids = {row["memory_id"] for row in payload["shares"]}
        self.assertNotIn("mem-stranger", memory_ids)

    def test_a_character_grantee_with_the_subjects_id_is_not_the_subject(self):
        """A grantee kind is part of the identity: `user:u-1` is not `character:u-1`.

        Lares Dev 2's fix on this branch; pinned here so the id-only comparison
        cannot come back and label a stranger's character grant as the subject's
        own grant.
        """

        self.repo.grant_share(
            tenant_id="default",
            memory_id=self.character_id,
            grantee_kind="character",
            grantee_id=self.user,
            granted_by="operator",
        )
        payload = self.app.dsar_export(self.user)
        named = [
            row
            for row in payload["shares"]
            if row["direction"] == "granted_to_subject"
        ]
        self.assertEqual(named, [])

    def test_a_grant_naming_the_subject_is_listed_in_their_export(self):
        foreign = self.new_memory(
            "fact",
            "a stranger's relic",
            id="mem-foreign",
            meta={"scope": "user_profile", "user_id": "u-9"},
        )
        self.repo.save_memory(foreign)
        self.repo.grant_share(
            tenant_id="default",
            memory_id="mem-foreign",
            grantee_kind="user",
            grantee_id=self.user,
            granted_by="u-9",
        )
        payload = self.app.dsar_export(self.user)
        named = [row for row in payload["shares"] if row["grantee_id"] == self.user]
        self.assertEqual(len(named), 1)
        self.assertEqual(named[0]["direction"], "granted_to_subject")
        self.assertEqual(named[0]["memory_id"], "mem-foreign")


class DsarEraseShareTests(unittest.TestCase):
    """#462's behaviour, pinned: erase clears grants on both sides, and keeps
    somebody else's."""

    def setUp(self):
        from lares.memory import new_memory

        self.repo = InMemoryRepository()
        self.app, self.character = make_app(self.repo)
        self.new_memory = new_memory
        self.repo.save_memory(
            new_memory(
                "fact",
                "the subject's own relic",
                id="mem-subject",
                meta={"scope": "user_profile", "user_id": "u-1"},
            )
        )
        self.repo.save_memory(
            new_memory(
                "fact",
                "another subject's relic",
                id="mem-other",
                meta={"scope": "user_profile", "user_id": "u-2"},
            )
        )

    def test_erase_removes_the_subjects_grants_and_grants_over_their_relics(self):
        self.repo.grant_share(
            tenant_id="default",
            memory_id="mem-subject",
            grantee_kind="character",
            grantee_id=self.character["id"],
            granted_by="u-1",
        )
        self.repo.grant_share(
            tenant_id="default",
            memory_id="mem-other",
            grantee_kind="user",
            grantee_id="u-1",
            granted_by="u-2",
        )
        self.app.dsar_erase("u-1")

        rows = self.repo.list_shares(tenant_id="default", include_revoked=True)
        self.assertEqual(
            [row for row in rows if row["memory_id"] == "mem-subject"], []
        )
        self.assertEqual([row for row in rows if row["grantee_id"] == "u-1"], [])

    def test_erase_leaves_another_subjects_grants_intact(self):
        self.repo.grant_share(
            tenant_id="default",
            memory_id="mem-other",
            grantee_kind="character",
            grantee_id=self.character["id"],
            granted_by="u-2",
        )
        self.app.dsar_erase("u-1")

        rows = self.repo.list_shares(tenant_id="default", include_revoked=True)
        self.assertEqual(
            [(row["memory_id"], row["granted_by"]) for row in rows],
            [("mem-other", "u-2")],
        )


class DsarInflightTurnEraseTests(unittest.TestCase):
    """#567: an erase that lands mid-turn must survive the turn's settlement.

    The live frames are the client's; the store is the record that has to stay
    erased. The turn is driven by hand -- one frame, then the erase, then the
    rest -- so the ordering is exact and never a matter of timing.
    """

    TEXT = "Write the ledger down."

    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )

    def _erase(self):
        status, payload = self.app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["erased"]["conversations"], 1)
        return payload

    def test_erase_during_a_streamed_turn_does_not_resurrect_the_reply(self):
        handle = self.app.stream_message(
            self.conversation["id"], {"text": self.TEXT}
        )
        frames = handle.events
        self.assertEqual(next(frames)["event"], "chunk")

        self._erase()
        self.assertEqual(
            self.app.repo.list_messages(self.conversation["id"]), []
        )
        self.assertIsNone(self.app.repo.get_conversation(self.conversation["id"]))

        rest = list(frames)

        # The turn has nowhere to write, so it reports the loss instead of
        # selling a ``done`` for a reply no route can read back.
        self.assertNotIn("done", [frame["event"] for frame in rest])
        errors = [frame for frame in rest if frame["event"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["payload"]["code"], "not_found")

        # Nothing of the turn survived the erase: no message row, no
        # conversation row, no ``message.assistant`` event holding the turn.
        self.assertEqual(
            self.app.repo.list_messages(self.conversation["id"]), []
        )
        self.assertIsNone(self.app.repo.get_conversation(self.conversation["id"]))
        self.assertEqual(
            [
                event
                for event in self.app.repo.list_events(limit=1000)
                if event["type"] == "message.assistant"
            ],
            [],
        )
        for method, path in (
            ("GET", "/v1/conversations/" + self.conversation["id"]),
            ("GET", "/v1/conversations/" + self.conversation["id"] + "/messages"),
        ):
            status, _payload = self.app.dispatch(method, path, {})
            self.assertEqual(status, 404)

        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["conversations"], [])
        self.assertEqual(export["memories"], [])
        self.assertEqual(export["traces"], [])

        # The export is the DSAR face of the contract, so the text must not
        # reach it through any field the erase did not name: the turn's trace
        # carries the prompt verbatim in ``prompt_preview`` and ``user_id``
        # makes it the subject's.
        self.assertNotIn(self.TEXT, json.dumps(export))

    def test_erased_in_flight_turn_writes_no_trace_row(self):
        """#567: the trace is a channel, not just the message row.

        ``_finish_trace`` runs in the settlement's ``finally``, so it persists
        even when the settlement is refused. The row carries ``prompt_preview``
        built from the turn's messages and ``dsar_export`` selects traces by
        ``user_id``, so writing it would return the erased text.
        """

        handle = self.app.stream_message(
            self.conversation["id"], {"text": self.TEXT}
        )
        frames = handle.events
        self.assertEqual(next(frames)["event"], "chunk")

        self._erase()
        rest = list(frames)
        # The generator keeps streaming what it had; the last frame is the
        # refusal, whatever number of chunks preceded it.
        self.assertEqual(rest[-1]["event"], "error")
        self.assertEqual(rest[-1]["payload"]["code"], "not_found")

        rows = self.app.repo.list_turn_traces(limit=1000)
        self.assertEqual(
            [row for row in rows if row.get("conversation_id") == self.conversation["id"]],
            [],
        )
        # The invariant `dsar_erase` is held to (tests/test_dsar_coverage.py):
        # a whole-subject erase leaves no trace rows owned by the subject.
        self.assertEqual(self.app.repo.list_turn_traces(user_id="u1"), [])
        self.assertNotIn(self.TEXT, json.dumps(rows))

        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn(self.TEXT, json.dumps(export))


class _EraseInTheWriteWindow:
    """A store that runs the erase at the last moment before the write.

    ``#582`` is a race between two store calls, so a test that merely erases
    "during" the turn proves nothing: it has to land the erase in the gap the
    code leaves open. This wrapper answers whichever call the settlement makes
    to reach the store and runs the real erase just before it:

    * at the parent commit the settlement reads the conversation and then
      appends, so the erase fires when the read returns and the append lands
      after it -- the row the card is about;
    * at the fix there is no read to fire on, so it fires on the conditional
      append itself and the store then refuses the write.

    Either way the ordering is exact and never a matter of timing.
    """

    def __init__(self, repo, erase, conversation_id):
        self._repo = repo
        self._erase = erase
        self._conversation_id = conversation_id
        self._armed = False
        self.fired = False

    def arm(self):
        self._armed = True

    def __getattr__(self, name):
        return getattr(self._repo, name)

    def _fire(self, conversation_id):
        if self.fired or not self._armed:
            return
        if conversation_id != self._conversation_id:
            return
        self.fired = True
        self._erase()

    def get_conversation(self, conversation_id, tenant_id=None):
        row = self._repo.get_conversation(conversation_id, tenant_id)
        self._fire(conversation_id)
        return row

    def append_message_if_conversation_exists(self, message):
        self._fire(message["conversation_id"])
        return self._repo.append_message_if_conversation_exists(message)


class DsarEraseAppendWindowTests(unittest.TestCase):
    """#582: the existence check and the append are one store operation."""

    TEXT = "Write the ledger down."

    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )

    def _erase(self):
        status, payload = self.app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["erased"]["conversations"], 1)
        return payload

    def test_erase_between_the_check_and_the_insert_lands_no_row(self):
        conversation_id = self.conversation["id"]
        repo = self.app.repo
        probe = _EraseInTheWriteWindow(repo, self._erase, conversation_id)
        self.app.repo = probe
        try:
            handle = self.app.stream_message(conversation_id, {"text": self.TEXT})
            frames = handle.events
            # One frame first: by now the user's message is written and the
            # only store work left is the settlement.
            self.assertEqual(next(frames)["event"], "chunk")
            probe.arm()
            rest = list(frames)
        finally:
            self.app.repo = repo

        # The interleave has to have happened, or this test proves nothing.
        self.assertTrue(probe.fired)

        # The row is the defect: the append landed after the erase, so the
        # erased text is readable again through ``list_messages``.
        self.assertEqual(repo.list_messages(conversation_id), [])
        self.assertIsNone(repo.get_conversation(conversation_id))
        self.assertEqual(
            [
                event
                for event in repo.list_events(limit=1000)
                if event["type"] == "message.assistant"
            ],
            [],
        )

        # And the client was told the turn settled into a conversation that no
        # longer existed: no ``done``, one typed error.
        self.assertNotIn("done", [frame["event"] for frame in rest])
        errors = [frame for frame in rest if frame["event"] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["payload"]["code"], "not_found")

        # The message row is not the only channel: the trace carries the
        # prompt in ``prompt_preview`` and ``dsar_export`` selects traces by
        # ``user_id``, so the subject must own none and the export must hold
        # none of the text either.
        self.assertEqual(repo.list_turn_traces(user_id="u1"), [])
        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn(
            self.TEXT,
            json.dumps(repo.list_messages(conversation_id))
            + json.dumps(repo.list_events(limit=1000))
            + json.dumps(export),
        )




class _EraseInTheTraceWindow:
    """A store that runs the erase inside ``_finish_trace``, not around it.

    The trace channel is the message row's blind spot: ``_finish_trace`` read
    the conversation once and then wrote the trace later, and the row carries
    ``prompt_preview`` built from the turn's messages while ``dsar_export``
    selects traces by ``user_id``. This wrapper runs the real erase on the call
    ``_finish_trace`` makes between those two moments
    (``list_usage_records``), so the interleave is exact rather than timed.
    """

    def __init__(self, repo, erase, conversation_id):
        self._repo = repo
        self._erase = erase
        self._conversation_id = conversation_id
        self._armed = False
        self.fired = False

    def arm(self):
        self._armed = True

    def __getattr__(self, name):
        return getattr(self._repo, name)

    def list_usage_records(self, *args, **kwargs):
        conversation_id = kwargs.get("conversation_id")
        if conversation_id is None and args:
            conversation_id = args[0]
        if (
            not self.fired
            and self._armed
            and conversation_id == self._conversation_id
        ):
            self.fired = True
            self._erase()
        return self._repo.list_usage_records(*args, **kwargs)


class DsarEraseTraceWindowTests(unittest.TestCase):
    """#582: the trace existence check and the trace write are one operation."""

    TEXT = "Write the ledger down."

    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )

    def _erase(self):
        status, payload = self.app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["erased"]["conversations"], 1)
        return payload

    def test_erase_between_the_trace_check_and_the_trace_write_lands_no_row(self):
        conversation_id = self.conversation["id"]
        repo = self.app.repo
        probe = _EraseInTheTraceWindow(repo, self._erase, conversation_id)
        self.app.repo = probe
        try:
            handle = self.app.stream_message(conversation_id, {"text": self.TEXT})
            frames = handle.events
            self.assertEqual(next(frames)["event"], "chunk")
            probe.arm()
            rest = list(frames)
        finally:
            self.app.repo = repo

        # The interleave has to have happened, or this test proves nothing.
        self.assertTrue(probe.fired)
        # The erase lands after the settlement's append (the window is the
        # trace write that follows it), so the stream itself still finishes;
        # what must not survive is the trace row it writes afterwards.
        self.assertTrue(rest)

        # The trace row is the defect: it outlived the erase and carried the
        # prompt, and the export hands traces back by ``user_id``.
        self.assertEqual(
            [
                row
                for row in repo.list_turn_traces(limit=1000)
                if row.get("conversation_id") == conversation_id
            ],
            [],
        )
        self.assertEqual(repo.list_turn_traces(user_id="u1"), [])

        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn(self.TEXT, json.dumps(export))


class _FailingTraceGuard:
    """A store whose erase guard raises instead of refusing."""

    def __init__(self, repo, error):
        self._repo = repo
        self._error = error

    def __getattr__(self, name):
        return getattr(self._repo, name)

    def merge_turn_trace_if_conversation_exists(self, trace):
        raise self._error


class _RecordingMetrics:
    def __init__(self):
        self.counters = []

    def inc(self, name, value=1.0, labels=None):
        self.counters.append((name, dict(labels or {})))


class _ExplodingMetrics:
    """Raises on every counter, including the span and drop counters."""

    def inc(self, *args, **kwargs):
        raise RuntimeError("metrics down")


class _SpanCapExplodingMetrics(_RecordingMetrics):
    """Records counters but raises on the ``span_cap`` drop itself.

    This is the #593 counterexample: the failure happens inside
    ``TurnTrace._enforce_limits`` before any store write, so it is not a guard
    failure and must not be counted as one.
    """

    def inc(self, name, value=1.0, labels=None):
        if name == "lares_trace_dropped_total" and dict(labels or {}).get(
            "reason"
        ) == "span_cap":
            raise RuntimeError("counter down")
        super().inc(name, value, labels=labels)


class DsarConversationlessTraceTests(unittest.TestCase):
    """#592: a trace with no conversation is guarded through ``user_id``."""

    TEXT = "The erased secret phrase."

    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )

    def _trace(self, text=None):
        trace = TraceCollector(
            self.app.repo,
            turn_id="mcp:" + new_trace_id(),
            trace_id=new_trace_id(),
            tenant_id="default",
            user_id="u1",
            conversation_id=None,
            turn=0,
            metrics=self.app.metrics,
            clock=self.app.now,
            root_name="mcp.request",
        )
        with trace.span("tool.call", {"tool.argument_preview": text or self.TEXT}):
            pass
        return trace

    def test_a_trace_written_after_an_erase_is_refused_and_not_exported(self):
        trace = self._trace()
        status, _ = self.app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertIsNone(trace.finish())
        self.assertEqual(self.app.repo.list_turn_traces(user_id="u1"), [])

        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn(self.TEXT, json.dumps(export))

    def test_a_live_tool_call_still_records_its_trace_and_spans(self):
        trace = self._trace()
        record = trace.finish()
        self.assertIsNotNone(record)
        stored = self.app.repo.list_turn_traces(user_id="u1")
        self.assertEqual(len(stored), 1)
        self.assertIn(
            "tool.call", [span["name"] for span in stored[0]["spans"]]
        )
        self.assertIn(self.TEXT, json.dumps(stored[0]))


class _TraceDropCounter:
    """Collects counter calls so a test can see *why* a trace was dropped."""

    def __init__(self):
        self.records = []

    def inc(self, name, labels=None, **kwargs):
        self.records.append((name, dict(labels or {})))


class DsarErasureTest(unittest.TestCase):
    """#664: the erase predicate travels with the insert, not a prior read."""

    TEXT = "The erased tool argument."

    def test_erase_between_guard_and_write_does_not_store_trace(self):
        repository = SqliteRepository(":memory:")
        self.addCleanup(repository.close)
        app, _character = make_app(repository=repository)
        metrics = _TraceDropCounter()

        # The deterministic interleave: the guard read answers against the
        # pre-erase state, the real erase commits before the insert statement
        # runs, and the store must still refuse the row.
        original = repository._user_erased_since
        self.addCleanup(setattr, repository, "_user_erased_since", original)
        fired = {"done": False}

        def stale_guard(user_id, created_at):
            answer = original(user_id, created_at)
            if not fired["done"]:
                fired["done"] = True
                status, _ = app.dispatch("POST", "/v1/dsar/u1/erase", {})
                self.assertEqual(status, 200)
            return answer

        repository._user_erased_since = stale_guard

        trace = TraceCollector(
            repository,
            turn_id="mcp:" + new_trace_id(),
            trace_id=new_trace_id(),
            tenant_id="default",
            user_id="u1",
            conversation_id=None,
            turn=0,
            metrics=metrics,
            clock=app.now,
            root_name="mcp.request",
        )
        with trace.span("tool.call", {"tool.argument_preview": self.TEXT}):
            pass

        record = trace.finish()

        # The interleave has to have happened, or this test proves nothing.
        self.assertTrue(fired["done"])
        # A refusal, not an exception swallowed as ``write_failed``: the sink
        # has to have answered ``None`` itself.
        self.assertIn(
            ("lares_trace_dropped_total", {"reason": "user_erased"}),
            metrics.records,
        )
        self.assertIsNone(record)
        self.assertEqual(repository.list_turn_traces(user_id="u1"), [])

        status, export = app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn(self.TEXT, json.dumps(export))


class TraceGuardFailureTests(unittest.TestCase):
    """#593: a failing collector is logged, fails closed, never masks settle."""

    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )

    def _erase(self):
        status, _ = self.app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)

    def _trace(self, repository, metrics):
        return start_turn_trace(
            repository,
            conversation_id=self.conversation["id"],
            turn=1,
            tenant_id="default",
            user_id="u1",
            metrics=metrics,
        )

    def test_a_store_failure_is_counted_and_keeps_the_settle_error(self):
        repo = self.app.repo
        self._erase()
        metrics = _RecordingMetrics()
        service_metrics = _RecordingMetrics()
        self.app.metrics = service_metrics
        trace = self._trace(
            _FailingTraceGuard(repo, RuntimeError("store down")), metrics
        )
        with self.assertRaisesRegex(RuntimeError, "settle failed"):
            try:
                raise RuntimeError("settle failed")
            finally:
                self.app._finish_trace(trace)
        self.assertIn(
            ("lares_trace_dropped_total", {"reason": "write_failed"}),
            metrics.counters,
        )
        # F1: the raising erase guard is the collector's write failure, so the
        # service must not claim a ``finish_failed`` (or the old
        # ``guard_failed``) drop for it.
        self.assertEqual(
            [
                counter
                for counter in service_metrics.counters
                if counter[0] == "lares_trace_dropped_total"
            ],
            [],
        )
        self.assertEqual(repo.list_turn_traces(user_id="u1"), [])

    def test_a_limit_counter_failure_still_writes_the_row(self):
        # F1b/#593: the counter explodes in ``_enforce_limits`` before any
        # store write, on a healthy store and an intact conversation. That is
        # not a guard failure and it must not cost the turn its trace row.
        repo = self.app.repo
        service_metrics = _RecordingMetrics()
        self.app.metrics = service_metrics
        trace = self._trace(repo, _SpanCapExplodingMetrics())
        for index in range(MAX_SPANS + 2):
            with trace.span(f"noise{index}", {}):
                pass
        with self.assertRaisesRegex(RuntimeError, "settle failed"):
            try:
                raise RuntimeError("settle failed")
            finally:
                self.app._finish_trace(trace)
        rows = [
            row
            for row in repo.list_turn_traces(limit=1000)
            if row.get("conversation_id") == self.conversation["id"]
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["turn_id"], f"{self.conversation['id']}:1")
        self.assertEqual(
            [
                counter
                for counter in service_metrics.counters
                if counter[0] == "lares_trace_dropped_total"
            ],
            [],
        )

    def test_a_finish_failure_is_logged_and_counted_as_finish_failed(self):
        # The catch-all that keeps ``finish`` from masking the settle error is
        # still pinned: a finish that raises for a non-write reason is counted
        # as ``finish_failed`` and never as a guard failure.
        service_metrics = _RecordingMetrics()
        self.app.metrics = service_metrics
        trace = self._trace(self.app.repo, service_metrics)
        with patch.object(
            trace, "finish", side_effect=RuntimeError("finish down")
        ):
            with self.assertLogs("lares.service", level="WARNING") as logs:
                with self.assertRaisesRegex(RuntimeError, "settle failed"):
                    try:
                        raise RuntimeError("settle failed")
                    finally:
                        self.app._finish_trace(trace)
        self.assertTrue(
            any("trace finish failed" in line for line in logs.output)
        )
        self.assertIn(
            ("lares_trace_dropped_total", {"reason": "finish_failed"}),
            service_metrics.counters,
        )
        self.assertNotIn(
            ("lares_trace_dropped_total", {"reason": "guard_failed"}),
            service_metrics.counters,
        )

    def test_an_exploding_metrics_object_does_not_lose_the_row(self):
        # Same failure, raised by every single counter: the spans still close,
        # the limits still trim, and the row lands.
        repo = self.app.repo
        trace = self._trace(repo, _ExplodingMetrics())
        for index in range(MAX_SPANS + 2):
            with trace.span(f"noise{index}", {}):
                pass
        self.assertIsNotNone(trace.finish())
        rows = [
            row
            for row in repo.list_turn_traces(limit=1000)
            if row.get("conversation_id") == self.conversation["id"]
        ]
        self.assertEqual(len(rows), 1)


class _EraseBeforeReplaceMessages:
    """A store that runs the erase at the write ``regenerate`` makes.

    ``#583`` is a window between the read ``regenerate`` takes and the write it
    makes: the route loads the conversation and its messages, generates a new
    reply, and only then replaces the message list. This probe fires the real
    erase on that ``replace_messages`` call and then delegates, so the ordering
    is exact rather than timed:

    * at the parent commit the store writes the list anyway, so the erased
      conversation's messages come back -- the resurrection the card is about;
    * at the fix the existence check travels with the write and the store
      refuses, leaving the erase standing.

    The probe also answers ``replace_messages`` with the store's return value,
    so the route sees the refusal instead of guessing.
    """

    def __init__(self, repo, erase, conversation_id):
        self._repo = repo
        self._erase = erase
        self._conversation_id = conversation_id
        self._armed = False
        self.fired = False

    def arm(self):
        self._armed = True

    def __getattr__(self, name):
        return getattr(self._repo, name)

    def replace_messages(self, conversation_id, messages):
        if (
            not self.fired
            and self._armed
            and conversation_id == self._conversation_id
        ):
            self.fired = True
            self._erase()
        return self._repo.replace_messages(conversation_id, messages)


class DsarRegenerateEraseWindowTests(unittest.TestCase):
    """#583: ``regenerate`` may not write into a conversation erased mid-turn."""

    TEXT = "Write the ledger down."

    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )
        self.app.post_message(self.conversation["id"], {"text": self.TEXT})

    def _erase(self):
        status, payload = self.app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["erased"]["conversations"], 1)
        return payload

    def test_erase_between_the_read_and_the_write_keeps_the_conversation_gone(
        self,
    ):
        conversation_id = self.conversation["id"]
        repo = self.app.repo
        probe = _EraseBeforeReplaceMessages(repo, self._erase, conversation_id)
        self.app.repo = probe
        try:
            probe.arm()
            status, payload = self.app.dispatch(
                "POST", f"/v1/conversations/{conversation_id}/regenerate", {}
            )
        finally:
            self.app.repo = repo

        # The interleave has to have happened, or this test proves nothing.
        self.assertTrue(probe.fired)

        # The erase stands. The write the route made after it must not have
        # brought the conversation or its messages back.
        self.assertEqual(repo.list_messages(conversation_id), [])
        self.assertIsNone(repo.get_conversation(conversation_id))

        # A missing conversation is reported the way the settlement route
        # reports it (#567): a typed 404, not a 500 and not a silent success.
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

        # Neither the replaced reply nor a regenerated event may survive, and
        # the export must not hand the erased text back through any channel.
        events = [
            event
            for event in repo.list_events(limit=1000)
            if event.get("session_id") == conversation_id
        ]
        self.assertNotIn(
            "message.regenerated", [event["type"] for event in events]
        )
        self.assertNotIn("message.assistant", [event["type"] for event in events])
        self.assertEqual(repo.list_turn_traces(user_id="u1"), [])

        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["conversations"], [])
        self.assertEqual(export["memories"], [])
        self.assertEqual(export["traces"], [])
        self.assertNotIn(self.TEXT, json.dumps(export))

    def test_a_live_conversation_still_regenerates(self):
        """The guard is about a missing conversation, not about refusing writes.

        A blanket refusal would keep the erase safe and break the feature, so
        the fast path is asserted next to the race: the second reply replaces
        the first and the event is emitted.
        """

        conversation_id = self.conversation["id"]
        result = self.app.regenerate(conversation_id, {})

        self.assertEqual(result["turn"], 1)
        messages = self.app.repo.list_messages(conversation_id)
        self.assertEqual([message["role"] for message in messages], [
            "user",
            "assistant",
        ])
        self.assertEqual(messages[-1]["id"], result["message_id"])
        self.assertEqual(
            messages[-1]["text"], result["reply"]
        )
        self.assertIsNotNone(self.app.repo.get_conversation(conversation_id))
        self.assertIn(
            "message.regenerated",
            [
                event["type"]
                for event in self.app.repo.list_events(limit=1000)
                if event.get("session_id") == conversation_id
            ],
        )


class _EraseAtAnyReplaceMessages:
    """A store that runs the erase at the next ``replace_messages`` call.

    ``#606`` is the sibling window of ``#583``: ``rollback_conversation`` and
    ``branch_conversation`` still wrote their rows after a refused replace.
    The child of a fork does not exist when the probe is armed, so this one
    fires on the first replace whatever its conversation id.
    """

    def __init__(self, repo, erase):
        self._repo = repo
        self._erase = erase
        self._armed = False
        self.fired = False

    def arm(self):
        self._armed = True

    def __getattr__(self, name):
        return getattr(self._repo, name)

    def replace_messages(self, conversation_id, messages):
        if self._armed and not self.fired:
            self.fired = True
            self._erase()
        return self._repo.replace_messages(conversation_id, messages)


class _EraseBeforeMemoryWrite:
    """A store that runs the erase just before the first ``save_memory``.

    ``#606`` review F1: ``rollback_conversation`` reads the branch, then writes
    the tombstones. This is the erase that lands in that window. The write must
    not leave a row the export can read.
    """

    def __init__(self, repo, erase):
        self._repo = repo
        self._erase = erase
        self._armed = False
        self.fired = False

    def arm(self):
        self._armed = True

    def __getattr__(self, name):
        return getattr(self._repo, name)

    def _fire(self):
        if self._armed and not self.fired:
            self.fired = True
            self._erase()

    def save_memory(self, memory, **kwargs):
        self._fire()
        return self._repo.save_memory(memory, **kwargs)

    def save_memory_if_present(self, memory):
        # The conditional write is the one a rollback uses now (#606 F1/F2):
        # it must still fire the erase, so the interleave is the same.
        self._fire()
        return self._repo.save_memory_if_present(memory)


class _ScopedEraseAtWriteAndRefuseReplace:
    """A real scoped erase, then the guard refuses the replace.

    A scoped erase is relic-level: it leaves the conversation and the rows in
    other scopes in place (#466), so by itself it cannot make
    ``replace_messages`` return ``False``. The refusal is forced after the
    erase to exercise the undo path a refused rollback runs over a row the
    erase deliberately preserved (#606 review F2).
    """

    def __init__(self, repo, erase):
        self._repo = repo
        self._erase = erase
        self._armed = False
        self.fired = False

    def arm(self):
        self._armed = True

    def __getattr__(self, name):
        return getattr(self._repo, name)

    def _fire(self):
        if self._armed and not self.fired:
            self.fired = True
            self._erase()

    def save_memory(self, memory, **kwargs):
        self._fire()
        return self._repo.save_memory(memory, **kwargs)

    def save_memory_if_present(self, memory):
        self._fire()
        return self._repo.save_memory_if_present(memory)

    def replace_messages(self, conversation_id, messages):
        if self.fired:
            return False
        return self._repo.replace_messages(conversation_id, messages)


class DsarRollbackForkEraseWindowTests(unittest.TestCase):
    """#606: rollback and branch may not outlive an erase at their write."""

    TEXT = "Write the ledger down."
    #: The relic ``rollback`` tombstones, and the text the DSAR export must
    #: never hand back once the subject has erased it.
    MEMORY_TEXT = "secret diary line"

    def setUp(self):
        self.app, self.character = make_app()
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )
        self.app.post_message(self.conversation["id"], {"text": self.TEXT})
        self.memory = Memory(
            id="mem_rollback_diary",
            kind="fact",
            text=self.MEMORY_TEXT,
            importance=0.5,
            created_at=self.app.now(),
            branch_id=self.conversation["branch_id"],
            source_turn=1,
            meta={
                "user_id": "u1",
                "character_id": self.character["id"],
                "scope": "conversation",
            },
        )
        self.app.repo.save_memory(self.memory)

    def _erase(self):
        status, payload = self.app.dispatch("POST", "/v1/dsar/u1/erase", {})
        self.assertEqual(status, 200)
        self.assertGreaterEqual(payload["erased"]["conversations"], 1)
        return payload

    def _erase_at_replace(self, probe, path, body, expected_status):
        repo = self.app.repo
        self.app.repo = probe
        try:
            probe.arm()
            status, payload = self.app.dispatch("POST", path, body)
        finally:
            self.app.repo = repo

        # The interleave has to have happened, or this test proves nothing.
        self.assertTrue(probe.fired)
        self.assertEqual(status, expected_status)
        self.assertEqual(payload["error"]["code"], "not_found")

        conversation_id = self.conversation["id"]
        self.assertIsNone(repo.get_conversation(conversation_id))
        self.assertEqual(repo.list_messages(conversation_id), [])
        self.assertEqual(
            [row for row in repo.list_conversations() if row["user_id"] == "u1"], []
        )

        events = repo.list_events(limit=1000)
        self.assertNotIn(
            "conversation.rolled_back", [event["type"] for event in events]
        )
        self.assertNotIn(
            "conversation.branched", [event["type"] for event in events]
        )

        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["conversations"], [])
        self.assertEqual(export["memories"], [])
        self.assertNotIn(self.TEXT, json.dumps(export))
        self.assertNotIn(self.MEMORY_TEXT, json.dumps(export))

    def test_rollback_at_the_tombstone_write_does_not_resurrect_the_relic(self):
        """An erase that lands just before the tombstone write undoes it.

        ``rollback`` reads the branch, then writes the tombstones. An erase
        between those two steps selects the subject's rows and deletes them;
        the tombstone written afterwards is a new row with the same
        ``meta.user_id``, so the export hands the subject's text back even
        though the route answered 404 (measured: erase 200, rollback 404,
        export still listed the tombstoned relic). The guard is the write, and
        the rows this call wrote are removed when it refuses.
        """

        probe = _EraseBeforeMemoryWrite(self.app.repo, self._erase)
        repo = self.app.repo
        self.app.repo = probe
        try:
            probe.arm()
            status, payload = self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/rollback",
                {"to_turn": 0},
            )
        finally:
            self.app.repo = repo

        # The interleave has to have happened, or this test proves nothing.
        self.assertTrue(probe.fired)
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

        self.assertIsNone(repo.get_conversation(self.conversation["id"]))
        self.assertEqual(
            [row for row in repo.list_memories(include_all=True)
             if row.meta.get("user_id") == "u1"],
            [],
        )
        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["memories"], [])
        self.assertNotIn(self.MEMORY_TEXT, json.dumps(export))
        self.assertNotIn(
            "conversation.rolled_back",
            [
                event["type"]
                for event in repo.list_events(limit=1000)
                if event.get("session_id") == self.conversation["id"]
            ],
        )

    def test_a_refused_rollback_keeps_another_users_relic(self):
        """#606 review F1: the undo may not touch a row this call did not own.

        Every conversation shares branch ``"main"`` (``create_conversation``),
        so ``rollback_conversation`` reads another user's live relic too. An
        erase of u1 makes the guard refuse; undoing u1's tombstone write must
        not hard-delete the row u2 owns.
        """

        other = self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u2"}
        )
        private = Memory(
            id="mem_u2_private",
            kind="fact",
            text="u2 private line",
            importance=0.5,
            created_at=self.app.now(),
            branch_id=other["branch_id"],
            source_turn=1,
            meta={
                "user_id": "u2",
                "character_id": self.character["id"],
                "scope": "conversation",
            },
        )
        self.app.repo.save_memory(private)

        probe = _EraseBeforeMemoryWrite(self.app.repo, self._erase)
        repo = self.app.repo
        self.app.repo = probe
        try:
            probe.arm()
            status, payload = self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/rollback",
                {"to_turn": 0},
            )
        finally:
            self.app.repo = repo

        # The interleave has to have happened, or this test proves nothing.
        self.assertTrue(probe.fired)
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

        survivor = repo.get_memory("mem_u2_private", tenant_id=None)
        self.assertIsNotNone(survivor)
        self.assertEqual(survivor.status, "active")
        self.assertEqual(survivor.text, "u2 private line")
        status, export = self.app.dispatch("GET", "/v1/dsar/u2/export", {})
        self.assertEqual(status, 200)
        self.assertIn("u2 private line", json.dumps(export))

    def test_a_refused_rollback_keeps_a_relic_a_scoped_erase_preserved(self):
        """#606 review F2: a scoped erase's preserved row survives the undo.

        The scoped erase removes ``mem_scoped_world`` and deliberately keeps
        ``mem_rollback_diary`` (scope ``conversation``). The refused rollback
        has to put back the values it wrote over that preserved row, not delete
        the row.
        """

        world_relic = Memory(
            id="mem_scoped_world",
            kind="fact",
            text="scoped world line",
            importance=0.5,
            created_at=self.app.now(),
            branch_id=self.conversation["branch_id"],
            source_turn=1,
            meta={
                "user_id": "u1",
                "character_id": self.character["id"],
                "scope": "world",
            },
        )
        self.app.repo.save_memory(world_relic)

        def scoped_erase():
            payload = self.app.dsar_erase("u1", scopes=["world"])
            self.assertGreaterEqual(payload["erased"]["memories"], 1)
            return payload

        probe = _ScopedEraseAtWriteAndRefuseReplace(self.app.repo, scoped_erase)
        repo = self.app.repo
        self.app.repo = probe
        try:
            probe.arm()
            status, payload = self.app.dispatch(
                "POST",
                f"/v1/conversations/{self.conversation['id']}/rollback",
                {"to_turn": 0},
            )
        finally:
            self.app.repo = repo

        self.assertTrue(probe.fired)
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

        # The erase removed the world-scope relic and preserved the diary;
        # the refused rollback restores the diary instead of deleting it.
        self.assertIsNone(repo.get_memory("mem_scoped_world", tenant_id=None))
        survivor = repo.get_memory("mem_rollback_diary", tenant_id=None)
        self.assertIsNotNone(survivor)
        self.assertEqual(survivor.status, "active")
        self.assertNotIn("tombstone_reason", survivor.meta)
        self.assertEqual(survivor.text, self.MEMORY_TEXT)
        status, export = self.app.dispatch("GET", "/v1/dsar/u1/export", {})
        self.assertEqual(status, 200)
        self.assertIn(self.MEMORY_TEXT, json.dumps(export))
        self.assertNotIn("scoped world line", json.dumps(export))

    def test_rollback_at_the_write_does_not_resurrect_the_conversation(self):
        """The refused replace is the answer: no row re-insert, no event."""

        probe = _EraseBeforeReplaceMessages(
            self.app.repo, self._erase, self.conversation["id"]
        )
        self._erase_at_replace(
            probe,
            f"/v1/conversations/{self.conversation['id']}/rollback",
            {"to_turn": 0},
            404,
        )

    def test_branch_at_the_write_does_not_resurrect_the_child(self):
        """A fork whose child was erased is a missing conversation, not a 201."""

        probe = _EraseAtAnyReplaceMessages(self.app.repo, self._erase)
        self._erase_at_replace(
            probe,
            f"/v1/conversations/{self.conversation['id']}/branch",
            {},
            404,
        )

    def test_a_live_rollback_still_works(self):
        """A blanket refusal would break the feature, so the fast path is pinned."""

        conversation_id = self.conversation["id"]
        result = self.app.rollback_conversation(conversation_id, {"to_turn": 0})

        self.assertEqual(result["conversation"]["turn"], 0)
        self.assertIsNotNone(self.app.repo.get_conversation(conversation_id))
        self.assertIn(
            "conversation.rolled_back",
            [
                event["type"]
                for event in self.app.repo.list_events(limit=1000)
                if event.get("session_id") == conversation_id
            ],
        )

    def test_a_live_branch_still_works(self):
        """The fork fast path is asserted next to the race."""

        parent_id = self.conversation["id"]
        child = self.app.branch_conversation(parent_id, {})

        self.assertIsNotNone(self.app.repo.get_conversation(child["id"]))
        self.assertEqual(self.app.repo.get_conversation(child["id"])["parent_id"], parent_id)
        self.assertIn(
            "conversation.branched",
            [
                event["type"]
                for event in self.app.repo.list_events(limit=1000)
                if event.get("session_id") == child["id"]
            ],
        )
