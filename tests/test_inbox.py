import os
import sqlite3
import tempfile
import threading
import unittest

from lares.app import App
from lares.errors import ApiError, BadRequest, LaresError
from lares.inbox import (
    ACTIVE_INBOX_STATES,
    decode_cursor,
    effective_state,
    encode_cursor,
    format_inbox,
    merge_redelivery,
    normalize_item,
    run_inbox_suite,
)
from lares.repository import InMemoryRepository, SqliteRepository


class Clock:
    def __init__(self, value=1000.0):
        self.value = float(value)

    def __call__(self):
        return self.value


def candidate():
    return {
        "kind": "check_in",
        "relationship_gain": 0.9,
        "event_value": 0.9,
        "interruption_cost": 0.1,
        "cost": 0.1,
    }


def make_app(clock=None, **kwargs):
    app = App(clock=clock or Clock(), **kwargs)
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "greeting": "You're back.",
        }
    )
    return app, character


def decide(app, character_id, user_id="keeper", now=12 * 3600, **extra):
    payload = {
        "candidates": [candidate()],
        "state": {"quiet": [0, 0], "sent_today": 0},
        "character_id": character_id,
        "user_id": user_id,
        **extra,
    }
    return app.decide_proactive(payload, now=now)


class CursorTests(unittest.TestCase):
    def test_round_trip(self):
        cursor = encode_cursor(12.5, "ibx_1")
        self.assertEqual(decode_cursor(cursor), (12.5, "ibx_1"))

    def test_tampered_cursor_is_rejected(self):
        cursor = encode_cursor(12.5, "ibx_1")
        with self.assertRaises(BadRequest):
            decode_cursor(cursor[:-2] + "@@")
        with self.assertRaises(BadRequest):
            decode_cursor("")
        with self.assertRaises(BadRequest):
            decode_cursor("x" * 600)


class NormalizeTests(unittest.TestCase):
    def base(self):
        return {
            "tenant_id": "t",
            "user_id": "u",
            "character_id": "c",
            "decision_id": "pro_1",
            "kind": "check_in",
            "title": "A check-in",
            "body": "Hello",
            "created_at": 1.0,
        }

    def test_requires_owner_and_decision(self):
        for key in ("user_id", "character_id", "decision_id"):
            value = self.base()
            value.pop(key)
            with self.assertRaises(BadRequest):
                normalize_item(value)

    def test_rejects_bad_state_and_oversized_text(self):
        with self.assertRaises(BadRequest):
            normalize_item({**self.base(), "state": "pending"})
        with self.assertRaises(BadRequest):
            normalize_item({**self.base(), "title": "x" * 201})
        with self.assertRaises(BadRequest):
            normalize_item({**self.base(), "body": "x" * 4001})
        with self.assertRaises(BadRequest):
            normalize_item({**self.base(), "memory_ids": "mem_1"})
        with self.assertRaises(BadRequest):
            normalize_item(
                {**self.base(), "memory_ids": ["mem_" + "x" * 10] * 51}
            )

    def test_dedupes_memory_ids_and_caps_fields(self):
        item = normalize_item(
            {
                **self.base(),
                "memory_ids": ["mem_1", "mem_1", "mem_2"],
                "kind": "k" * 100,
            }
        )
        self.assertEqual(item["memory_ids"], ["mem_1", "mem_2"])
        self.assertEqual(len(item["kind"]), 40)


class LifecycleUnitTests(unittest.TestCase):
    def test_snooze_expiry_restores_unread(self):
        item = {"state": "snoozed", "snoozed_until": 10.0}
        self.assertEqual(effective_state(item, 9.0), "snoozed")
        self.assertEqual(effective_state(item, 10.0), "unread")
        self.assertEqual(
            effective_state({"state": "snoozed", "snoozed_until": None}, 10.0),
            "unread",
        )

    def test_redelivery_updates_copy_not_state(self):
        existing = {
            "id": "ibx_1",
            "tenant_id": "t",
            "user_id": "u",
            "character_id": "c",
            "decision_id": "pro_1",
            "kind": "check_in",
            "title": "Old",
            "body": "Old body",
            "memory_ids": ["mem_1"],
            "state": "read",
            "created_at": 1.0,
            "read_at": 2.0,
            "snoozed_until": None,
            "converted_conversation_id": None,
        }
        merged = merge_redelivery(
            existing,
            {
                **existing,
                "title": "New",
                "body": "New body",
                "memory_ids": ["mem_2"],
                "state": "unread",
            },
        )
        self.assertEqual(merged["id"], "ibx_1")
        self.assertEqual(merged["title"], "New")
        self.assertEqual(merged["memory_ids"], ["mem_2"])
        self.assertEqual(merged["state"], "read")
        self.assertEqual(merged["read_at"], 2.0)

    def test_suite_passes(self):
        report = run_inbox_suite()
        self.assertEqual(report["result"], "PASS")
        self.assertEqual(report["failed"], 0)

    def test_report_is_honest_about_a_failed_component(self):
        report = run_inbox_suite()
        broken = dict(report)
        broken["details"] = [dict(case) for case in report["details"]]
        broken["details"][0]["passed"] = False
        rendered = format_inbox(broken)
        self.assertIn("dedupe=0.000", rendered)
        self.assertIn("result     PASS", rendered)  # report object unchanged
        self.assertNotIn("dedupe=1.000", rendered)


class InboxAppTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(1000.0)
        self.app, self.character = make_app(self.clock)

    def test_cursor_is_stable_when_a_newer_item_arrives(self):
        older = decide(
            self.app, self.character["id"], now=12 * 3600
        )["inbox_item"]["id"]
        middle = decide(
            self.app, self.character["id"], now=12 * 3600 + 1
        )["inbox_item"]["id"]
        newest = decide(
            self.app, self.character["id"], now=12 * 3600 + 2
        )["inbox_item"]["id"]

        first = self.app.dispatch("GET", "/v1/inbox?limit=2")[1]
        self.assertEqual(
            [item["id"] for item in first["items"]], [newest, middle]
        )

        # A concurrent insert is newer than the cursor, so it cannot shift or
        # duplicate the older page: keyset pagination, not offset.
        decide(self.app, self.character["id"], now=12 * 3600 + 3)
        second = self.app.dispatch(
            "GET", f"/v1/inbox?limit=2&cursor={first['next_cursor']}"
        )[1]
        self.assertEqual([item["id"] for item in second["items"]], [older])
        self.assertIsNone(second["next_cursor"])

    def test_each_converted_item_owns_exactly_one_conversation(self):
        items = [
            decide(self.app, self.character["id"])["inbox_item"]["id"]
            for _ in range(3)
        ]
        conversations = set()
        for item_id in items:
            first = self.app.convert_inbox_item(item_id)
            second = self.app.convert_inbox_item(item_id)
            self.assertEqual(
                first["conversation"]["id"], second["conversation"]["id"]
            )
            conversations.add(first["conversation"]["id"])
        self.assertEqual(len(conversations), len(items))
        self.assertEqual(
            len(self.app.list_conversations(self.character["id"])),
            len(items),
        )

    def test_invalid_item_payload_does_not_write_a_decision(self):
        for extra in (
            {"memory_ids": ["mem_1"] * 51},
            {"memory_ids": "mem_1"},
            {"title": "x" * 201},
            {"body": "x" * 4001},
        ):
            with self.assertRaises(LaresError) as caught:
                decide(self.app, self.character["id"], **extra)
            self.assertEqual(caught.exception.status, 400)
        self.assertEqual(
            self.app.list_proactive(self.character["id"], limit=10), []
        )
        self.assertEqual(
            self.app.list_inbox({"user_id": "keeper"})["count"], 0
        )

    def test_no_selected_candidate_writes_history_but_no_item(self):
        result = self.app.decide_proactive(
            {
                "candidates": [
                    {
                        "kind": "check_in",
                        "relationship_gain": 0.0,
                        "event_value": 0.0,
                        "interruption_cost": 1.0,
                        "cost": 1.0,
                    }
                ],
                "state": {"quiet": [0, 0], "sent_today": 0, "opt_in": False},
                "character_id": self.character["id"],
                "user_id": "keeper",
            },
            now=12 * 3600,
        )
        self.assertNotIn("inbox_item", result)
        self.assertEqual(
            len(self.app.list_proactive(self.character["id"], limit=10)), 1
        )
        self.assertEqual(
            self.app.list_inbox({"user_id": "keeper"})["count"], 0
        )

    def test_state_filter_and_limit_are_applied(self):
        ids = [
            decide(self.app, self.character["id"])["inbox_item"]["id"]
            for _ in range(3)
        ]
        self.app.read_inbox_item(ids[0])
        read = self.app.list_inbox({"user_id": "keeper"}, state="read")
        self.assertEqual([item["id"] for item in read["items"]], [ids[0]])
        self.assertEqual(read["unread"], 2)
        limited = self.app.list_inbox({"user_id": "keeper"}, limit=1)
        self.assertEqual(limited["count"], 1)
        self.assertTrue(limited["next_cursor"])
        unlimited = self.app.list_inbox({"user_id": "keeper"}, limit=10_000)
        self.assertEqual(unlimited["count"], 3)
        with self.assertRaises(ApiError):
            self.app.list_inbox({"user_id": "keeper"}, state="pending")

    def test_proactive_decision_creates_one_unread_item(self):
        result = decide(
            self.app,
            self.character["id"],
            memory_ids=["mem_1", "mem_2"],
        )
        self.assertIn("inbox_item", result)
        item = result["inbox_item"]
        self.assertEqual(item["state"], "unread")
        self.assertEqual(item["kind"], "check_in")
        self.assertEqual(item["memory_ids"], ["mem_1", "mem_2"])
        self.assertIn("Aurelia", item["title"])

        listing = self.app.list_inbox({"user_id": "keeper"})
        self.assertEqual(listing["count"], 1)
        self.assertEqual(listing["unread"], 1)
        self.assertEqual(listing["items"][0]["id"], item["id"])
        self.assertIsNone(listing["next_cursor"])

    def test_redelivery_of_one_decision_updates_the_same_item(self):
        decision = decide(self.app, self.character["id"])
        repo = self.app.repo
        stored = repo.get_inbox_item(decision["inbox_item"]["id"])
        again = repo.save_inbox_item(
            {**stored, "title": "Updated title", "state": "unread"}
        )
        self.assertEqual(again["id"], stored["id"])
        self.assertEqual(again["title"], "Updated title")
        self.assertEqual(
            len(
                repo.list_inbox_items(
                    tenant_id="default", user_id="keeper"
                )["items"]
            ),
            1,
        )

    def test_read_is_idempotent_and_audited(self):
        item = decide(self.app, self.character["id"])["inbox_item"]
        events_before = len(self.app.dsar_export("keeper")["events"])

        first = self.app.read_inbox_item(item["id"])
        self.assertTrue(first["changed"])
        self.assertEqual(first["item"]["state"], "read")
        self.clock.value += 5
        second = self.app.read_inbox_item(item["id"])
        self.assertFalse(second["changed"])
        self.assertEqual(second["item"]["read_at"], first["item"]["read_at"])

        audit = [
            event
            for event in self.app.list_events(None, 100)
            if event["type"] == "inbox.read"
        ]
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["payload"]["policy"], "inbox-lifecycle")
        self.assertTrue(audit[0]["payload"]["decision_id"])
        self.assertEqual(
            len(self.app.dsar_export("keeper")["events"]), events_before + 1
        )

    def test_dismiss_and_snooze_state_machine(self):
        item = decide(self.app, self.character["id"])["inbox_item"]

        snoozed = self.app.snooze_inbox_item(item["id"], {"seconds": 60})
        self.assertEqual(snoozed["item"]["state"], "snoozed")
        self.assertEqual(
            self.app.list_inbox({"user_id": "keeper"})["unread"], 0
        )

        self.clock.value += 61
        listing = self.app.list_inbox({"user_id": "keeper"})
        self.assertEqual(listing["items"][0]["state"], "unread")
        self.assertEqual(listing["unread"], 1)

        dismissed = self.app.dismiss_inbox_item(item["id"])
        self.assertTrue(dismissed["changed"])
        self.assertEqual(dismissed["item"]["state"], "dismissed")
        again = self.app.dismiss_inbox_item(item["id"])
        self.assertFalse(again["changed"])

        with self.assertRaises(ApiError) as caught:
            self.app.read_inbox_item(item["id"])
        self.assertEqual(caught.exception.status, 409)
        with self.assertRaises(ApiError):
            self.app.snooze_inbox_item(item["id"], {"seconds": 60})

    def test_snooze_bounds_are_enforced(self):
        item = decide(self.app, self.character["id"])["inbox_item"]
        for payload in (
            {"seconds": 0},
            {"seconds": 90 * 24 * 3600 + 1},
            {"until": 1.0},
            {"seconds": "soon"},
        ):
            with self.assertRaises(ApiError) as caught:
                self.app.snooze_inbox_item(item["id"], payload)
            self.assertEqual(caught.exception.status, 400)

    def test_convert_creates_exactly_one_conversation(self):
        item = decide(self.app, self.character["id"])["inbox_item"]

        first = self.app.convert_inbox_item(item["id"])
        self.assertTrue(first["created"])
        self.assertEqual(first["item"]["state"], "converted")
        conversation_id = first["conversation"]["id"]
        self.assertEqual(
            first["item"]["converted_conversation_id"], conversation_id
        )

        second = self.app.convert_inbox_item(item["id"])
        self.assertFalse(second["created"])
        self.assertEqual(second["conversation"]["id"], conversation_id)
        self.assertEqual(
            [
                conversation["id"]
                for conversation in self.app.list_conversations(
                    self.character["id"]
                )
            ],
            [conversation_id],
        )

    def test_dismissed_item_cannot_be_converted(self):
        item = decide(self.app, self.character["id"])["inbox_item"]
        self.app.dismiss_inbox_item(item["id"])
        with self.assertRaises(ApiError) as caught:
            self.app.convert_inbox_item(item["id"])
        self.assertEqual(caught.exception.status, 409)
        self.assertEqual(caught.exception.code, "invalid_state")

    def test_cursor_pagination_is_stable(self):
        ids = []
        for index in range(5):
            self.clock.value += 1
            ids.append(
                decide(
                    self.app,
                    self.character["id"],
                    now=12 * 3600 + index,
                )["inbox_item"]["id"]
            )

        first = self.app.dispatch("GET", "/v1/inbox?limit=2")[1]
        self.assertEqual(len(first["items"]), 2)
        self.assertTrue(first["next_cursor"])
        second = self.app.dispatch(
            "GET", f"/v1/inbox?limit=2&cursor={first['next_cursor']}"
        )[1]
        third = self.app.dispatch(
            "GET", f"/v1/inbox?limit=2&cursor={second['next_cursor']}"
        )[1]
        seen = [
            item["id"]
            for page in (first, second, third)
            for item in page["items"]
        ]
        self.assertEqual(seen, list(reversed(ids)))
        self.assertIsNone(third["next_cursor"])

    def test_cursor_does_not_skip_equal_timestamps(self):
        ids = {
            decide(self.app, self.character["id"])["inbox_item"]["id"]
            for _ in range(5)
        }
        seen = []
        cursor = None
        while True:
            query = "/v1/inbox?limit=2"
            if cursor:
                query += f"&cursor={cursor}"
            page = self.app.dispatch("GET", query)[1]
            seen.extend(item["id"] for item in page["items"])
            cursor = page["next_cursor"]
            if not cursor:
                break
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), ids)

    def test_invalid_cursor_is_a_400(self):
        status, payload = self.app.dispatch("GET", "/v1/inbox?cursor=bad")
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "bad_request")

    def test_character_removal_is_explicit_but_still_clearable(self):
        item = decide(self.app, self.character["id"])["inbox_item"]
        self.app.repo.characters.pop(self.character["id"])

        status, payload = self.app.dispatch("GET", f"/v1/inbox/{item['id']}")
        self.assertEqual(status, 200)
        self.assertEqual(payload["item"]["state"], "character_unavailable")
        self.assertEqual(
            self.app.repo.get_inbox_item(item["id"])["state"],
            "character_unavailable",
        )

        status, payload = self.app.dispatch(
            "POST", f"/v1/inbox/{item['id']}/convert"
        )
        self.assertEqual(status, 409)
        self.assertEqual(payload["error"]["code"], "character_unavailable")
        with self.assertRaises(ApiError) as caught:
            self.app.snooze_inbox_item(item["id"], {"seconds": 60})
        self.assertEqual(caught.exception.code, "character_unavailable")

        status, payload = self.app.dispatch(
            "POST", f"/v1/inbox/{item['id']}/dismiss"
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["item"]["state"], "dismissed")

    def test_dsar_export_and_erase_include_inbox(self):
        decide(self.app, self.character["id"])
        export = self.app.dsar_export("keeper")
        self.assertEqual(len(export["inbox"]), 1)
        self.assertEqual(export["inbox"][0]["user_id"], "keeper")
        self.assertFalse(export["truncated"]["inbox"])

        erased = self.app.dsar_erase("keeper")["erased"]
        self.assertEqual(erased["inbox"], 1)
        self.assertEqual(self.app.list_inbox({"user_id": "keeper"})["count"], 0)


class InboxAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock(1000.0)
        self.app = App(token="dev", auth_secret="secret", clock=self.clock)

    def session(self, user_id, tenant_id="default", roles=("member",)):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": user_id, "tenant_id": tenant_id, "roles": list(roles)},
            headers={"Authorization": "Bearer dev"},
        )
        self.assertEqual(status, 201, payload)
        return {"Authorization": f"Bearer {payload['token']}"}

    def test_inbox_is_owner_scoped_and_tenant_scoped(self):
        owner = self.session("owner", "acme")
        other = self.session("other", "acme")
        outsider = self.session("owner", "other-tenant")

        status, character = self.app.dispatch(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."},
            owner,
        )
        self.assertEqual(status, 201)

        status, result = self.app.dispatch(
            "POST",
            "/v1/proactive/decide",
            {
                "candidates": [candidate()],
                "state": {"quiet": [0, 0], "sent_today": 0},
                "character_id": character["id"],
                "user_id": "owner",
            },
            owner,
        )
        self.assertEqual(status, 200, result)
        item_id = result["inbox_item"]["id"]

        status, listing = self.app.dispatch("GET", "/v1/inbox", headers=owner)
        self.assertEqual(status, 200)
        self.assertEqual(listing["count"], 1)

        status, listing = self.app.dispatch("GET", "/v1/inbox", headers=other)
        self.assertEqual(status, 200)
        self.assertEqual(listing["count"], 0)

        status, payload = self.app.dispatch(
            "GET", "/v1/inbox?user_id=owner", headers=other
        )
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "forbidden")

        status, payload = self.app.dispatch(
            "GET", f"/v1/inbox/{item_id}", headers=other
        )
        self.assertEqual(status, 403)

        status, payload = self.app.dispatch(
            "GET", f"/v1/inbox/{item_id}", headers=outsider
        )
        self.assertEqual(status, 404)

    def test_cannot_create_an_inbox_item_for_another_user(self):
        member = self.session("member", "acme")
        other = self.session("other", "acme")
        status, character = self.app.dispatch(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."},
            member,
        )
        self.assertEqual(status, 201)
        status, payload = self.app.dispatch(
            "POST",
            "/v1/proactive/decide",
            {
                "candidates": [candidate()],
                "state": {"quiet": [0, 0], "sent_today": 0},
                "character_id": character["id"],
                "user_id": "other",
            },
            member,
        )
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "forbidden")
        self.assertEqual(
            self.app.dispatch("GET", "/v1/inbox", headers=other)[1]["count"], 0
        )


class InboxPersistenceTests(unittest.TestCase):
    def test_existing_database_gets_the_inbox_table_on_open(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "lares.db")
        repo = SqliteRepository(path)
        repo.close()
        connection = sqlite3.connect(path)
        try:
            connection.execute("DROP TABLE inbox_items")
            connection.commit()
            names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        finally:
            connection.close()
        self.assertNotIn("inbox_items", names)

        reopened = SqliteRepository(path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.schema_version(), 8)
        item = reopened.save_inbox_item(
            {
                "tenant_id": "default",
                "user_id": "keeper",
                "character_id": "chr_1",
                "decision_id": "pro_upgrade",
                "kind": "check_in",
                "title": "Hello after upgrade",
                "created_at": 1.0,
            }
        )
        self.assertEqual(item["state"], "unread")
        self.assertEqual(
            reopened.list_inbox_items(
                tenant_id="default", user_id="keeper"
            )["items"][0]["id"],
            item["id"],
        )

    def test_sqlite_round_trip_release_and_convert(self):
        clock = Clock(1000.0)
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        app = App(repository=repo, clock=clock)
        character = app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        item = decide(app, character["id"])["inbox_item"]

        snoozed = app.snooze_inbox_item(item["id"], {"seconds": 30})
        self.assertEqual(snoozed["item"]["state"], "snoozed")
        clock.value += 31
        listed = app.list_inbox({"user_id": "keeper"})
        self.assertEqual(listed["items"][0]["state"], "unread")

        converted = app.convert_inbox_item(item["id"])
        self.assertTrue(converted["created"])
        stored = repo.get_inbox_item(item["id"])
        self.assertEqual(stored["state"], "converted")
        self.assertEqual(
            stored["converted_conversation_id"], converted["conversation"]["id"]
        )
        self.assertIsNotNone(
            repo.get_conversation(converted["conversation"]["id"])
        )

    def test_concurrent_redelivery_keeps_one_item(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        base = {
            "tenant_id": "default",
            "user_id": "keeper",
            "character_id": "chr_1",
            "decision_id": "pro_race",
            "kind": "check_in",
            "title": "Hello",
            "created_at": 1.0,
        }
        ids, errors = [], []

        def deliver(index):
            try:
                ids.append(
                    repo.save_inbox_item(
                        {**base, "title": f"delivery {index}"}
                    )["id"]
                )
            except Exception as error:  # pragma: no cover - surfaced below
                errors.append(error)

        threads = [
            threading.Thread(target=deliver, args=(index,)) for index in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(len(set(ids)), 1)
        self.assertEqual(
            repo.count_inbox_items(tenant_id="default", user_id="keeper"), 1
        )

    def test_concurrent_conversion_creates_one_conversation(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        item = repo.save_inbox_item(
            {
                "tenant_id": "default",
                "user_id": "keeper",
                "character_id": "chr_1",
                "decision_id": "pro_convert_race",
                "kind": "check_in",
                "title": "Hello",
                "created_at": 1.0,
            }
        )
        results, errors = [], []

        def convert(index):
            try:
                results.append(
                    repo.convert_inbox_item(
                        item["id"],
                        "default",
                        {
                            "id": f"conv_{index}",
                            "character_id": "chr_1",
                            "user_id": "keeper",
                            "branch_id": "main",
                            "parent_id": None,
                            "turn": 0,
                            "created_at": 2.0,
                            "tenant_id": "default",
                        },
                        2.0,
                    )
                )
            except Exception as error:  # pragma: no cover - surfaced below
                errors.append(error)

        threads = [
            threading.Thread(target=convert, args=(index,)) for index in range(6)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        self.assertEqual(sum(1 for result in results if result["created"]), 1)
        conversation_ids = {
            result["conversation"]["id"] for result in results
        }
        self.assertEqual(len(conversation_ids), 1)
        self.assertEqual(
            len(repo.list_conversations(character_id="chr_1")), 1
        )

    def test_sqlite_dedupe_key_includes_tenant(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        base = {
            "user_id": "u",
            "character_id": "c",
            "decision_id": "pro_1",
            "kind": "check_in",
            "title": "Hello",
            "created_at": 1.0,
        }
        first = repo.save_inbox_item({**base, "tenant_id": "a"})
        same = repo.save_inbox_item({**base, "tenant_id": "a", "title": "New"})
        other = repo.save_inbox_item({**base, "tenant_id": "b"})
        self.assertEqual(first["id"], same["id"])
        self.assertNotEqual(first["id"], other["id"])
        self.assertEqual(
            repo.list_inbox_items(tenant_id="a", user_id="u")["items"][0][
                "title"
            ],
            "New",
        )


class InboxRepositoryValidationTests(unittest.TestCase):
    def test_update_rejects_unknown_fields(self):
        repo = InMemoryRepository()
        item = repo.save_inbox_item(
            {
                "tenant_id": "t",
                "user_id": "u",
                "character_id": "c",
                "decision_id": "pro_1",
                "kind": "check_in",
                "title": "Hello",
                "created_at": 1.0,
            }
        )
        with self.assertRaises(BadRequest):
            repo.update_inbox_item(item["id"], "t", {"body": "nope"})
        self.assertEqual(
            repo.update_inbox_item("missing", "t", {"state": "read"}), None
        )
        self.assertEqual(ACTIVE_INBOX_STATES, ("unread", "read", "snoozed"))

    def test_tenant_mismatch_is_invisible(self):
        repo = InMemoryRepository()
        item = repo.save_inbox_item(
            {
                "tenant_id": "t",
                "user_id": "u",
                "character_id": "c",
                "decision_id": "pro_1",
                "kind": "check_in",
                "title": "Hello",
                "created_at": 1.0,
            }
        )
        self.assertIsNone(repo.get_inbox_item(item["id"], tenant_id="other"))
        self.assertEqual(
            repo.count_inbox_items(tenant_id="other", user_id="u"), 0
        )


if __name__ == "__main__":
    unittest.main()
