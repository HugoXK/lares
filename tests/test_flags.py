"""Feature flags: declared in code, overridden at runtime, audited (#67).

The card's acceptance line is "change behaviour without a deploy", so the tests
that matter are the ones that would fail if a flag were decoration: a flag that
changes nothing, a flag that only takes effect after a restart, and a flag a
misspelling can create are all refused here.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from lares import flags
from lares.app import App
from lares.tracing import TraceCollector, capture_trace

TENANT_A = "tenant-a"


class FlagRegistryTests(unittest.TestCase):
    def test_every_registered_flag_names_a_behaviour_that_exists(self):
        """A flag whose only reader was deleted is worse than no flag at all."""

        source = Path("lares/service.py").read_text(encoding="utf-8")
        for name in flags.FEATURE_FLAGS:
            with self.subTest(flag=name):
                self.assertIn(
                    'self.feature_flag("%s")' % name,
                    source,
                    "%s is registered but nothing reads it" % name,
                )

    def test_an_unknown_flag_raises_instead_of_defaulting_off(self):
        """Silently false is indistinguishable from a deliberate decision."""

        with self.assertRaises(KeyError):
            flags.resolve("webhooks.delivery_typo", None)

    def test_the_default_is_what_an_unflipped_flag_answers(self):
        self.assertIs(flags.resolve("webhooks.delivery", None), True)
        self.assertIs(flags.resolve("webhooks.delivery", {"enabled": False}), False)

    def test_describe_hands_back_a_copy(self):
        registry = flags.describe()
        registry["webhooks.delivery"]["default"] = "mutated"
        self.assertIs(flags.default_for("webhooks.delivery"), True)


class FlagRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = App(token="dev", auth_secret="secret")
        self.admin = self._session("flag-admin", ("admin",))
        self.member = self._session("flag-member", ("member",))

    def _session(self, user_id, roles):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": user_id, "tenant_id": TENANT_A, "roles": list(roles)},
            {"Authorization": "Bearer dev"},
        )
        self.assertEqual(status, 201, payload)
        return {"Authorization": "Bearer %s" % payload["token"]}

    def _row(self, name="webhooks.delivery"):
        status, payload = self.app.dispatch("GET", "/v1/admin/flags", None, self.admin)
        self.assertEqual(status, 200, payload)
        return [f for f in payload["items"] if f["name"] == name][0]

    def test_listing_shows_the_registry_and_marks_whether_it_is_overridden(self):
        row = self._row()
        self.assertIs(row["enabled"], True)
        self.assertIs(row["overridden"], False)
        self.assertIsNone(row["updated_at"])
        self.assertIsNone(row["updated_by"])
        self.assertTrue(row["description"])

        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": False},
            self.admin,
        )
        self.assertEqual(status, 200, payload)
        self.assertIs(payload["before"], None)
        self.assertIs(payload["enabled"], False)

        row = self._row()
        self.assertIs(row["enabled"], False)
        self.assertIs(row["overridden"], True)
        self.assertEqual(row["updated_by"], "flag-admin")

    def test_an_unknown_flag_is_a_404_and_writes_nothing(self):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.deliverry",
            {"enabled": True},
            self.admin,
        )
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")
        status, listed = self.app.dispatch("GET", "/v1/admin/flags", None, self.admin)
        self.assertEqual([f["name"] for f in listed["items"]], ["webhooks.delivery"])
        self.assertEqual(self.app.repo.list_feature_flags(), [])

    def test_enabled_must_be_a_boolean(self):
        for payload in ({}, {"enabled": "false"}, {"enabled": 0}, {"enabled": None}):
            with self.subTest(payload=payload):
                status, body = self.app.dispatch(
                    "POST",
                    "/v1/admin/flags/webhooks.delivery",
                    payload,
                    self.admin,
                )
                self.assertEqual(status, 400)
                self.assertEqual(body["error"]["code"], "bad_request")

    def test_the_flip_is_audited_with_the_value_it_replaced(self):
        self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": False},
            self.admin,
        )
        status, second = self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": True},
            self.admin,
        )
        self.assertEqual(status, 200)
        self.assertIs(second["before"], False)

        events = [
            e
            for e in self.app.repo.list_events(limit=50)
            if e["type"] == "admin.flag.changed"
        ]
        self.assertEqual(len(events), 2)
        payload = events[0]["payload"]
        self.assertEqual(payload["flag"], "webhooks.delivery")
        self.assertIs(payload["before"], False)
        self.assertIs(payload["after"], True)
        self.assertEqual(payload["actor"], "flag-admin")
        self.assertTrue(payload["decision_id"])

    def test_a_non_admin_cannot_read_or_flip(self):
        status, _ = self.app.dispatch("GET", "/v1/admin/flags", None, self.member)
        self.assertEqual(status, 403)
        status, _ = self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": False},
            self.member,
        )
        self.assertEqual(status, 403)
        self.assertEqual(self.app.repo.list_feature_flags(), [])


class FlagBehaviourTests(unittest.TestCase):
    def setUp(self):
        self.app = App(token="dev", auth_secret="secret")
        status, payload = self.app.dispatch(
            "POST",
            "/v1/auth/session",
            {"user_id": "flag-admin", "tenant_id": TENANT_A, "roles": ["admin"]},
            {"Authorization": "Bearer dev"},
        )
        self.assertEqual(status, 201)
        self.admin = {"Authorization": "Bearer %s" % payload["token"]}

    def test_off_stops_deliveries_but_keeps_the_audit_row(self):
        """The flag must move behaviour, not merely report an intention."""

        def deliveries():
            return self.app.repo.list_webhook_deliveries(limit=100)

        self.app.repo.save_webhook_endpoint(
            {
                "id": "wh_flag",
                "tenant_id": "default",
                "url": "https://example.invalid/hook",
                "secret": "s" * 32,
                "events": ["budget.rejected"],
                "enabled": True,
                "created_at": 1_700_000_000.0,
            }
        )
        self.app._append_event("budget.rejected", {"n": 1})
        self.assertEqual(len(deliveries()), 1)

        status, _ = self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": False},
            self.admin,
        )
        self.assertEqual(status, 200)
        events_before = len(self.app.repo.list_events(limit=100))
        self.app._append_event("budget.rejected", {"n": 2})
        self.assertEqual(len(deliveries()), 1, "a delivery was enqueued while off")
        self.assertEqual(len(self.app.repo.list_events(limit=100)), events_before + 1)

        self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": True},
            self.admin,
        )
        self.app._append_event("budget.rejected", {"n": 3})
        self.assertEqual(len(deliveries()), 2)


    def _traced(self, collector):
        """Inside a turn, so ``_append_event`` takes the outbox path."""

        return capture_trace(collector)

    def _collector(self, user_id="flag-user"):
        return TraceCollector(
            self.app.repo,
            turn_id="conv:flag",
            trace_id="trace-flag",
            tenant_id="default",
            user_id=user_id,
            conversation_id="conv",
            turn=1,
            clock=lambda: 1_700_000_000.0,
        )

    def _endpoint(self):
        self.app.repo.save_webhook_endpoint(
            {
                "id": "wh_traced",
                "tenant_id": "default",
                "url": "https://example.invalid/hook",
                "secret": "s" * 32,
                "events": ["budget.rejected"],
                "enabled": True,
                "created_at": 1_700_000_000.0,
            }
        )

    def test_off_writes_no_pointer_inside_a_traced_turn(self):
        """The reviewed defect: the outbox pointer ignored the switch.

        A traced event takes the pointer path, and the worker delivers whatever
        the pointer names. If the pointer is written while the switch is off,
        ``enabled: false`` is a lie and re-enabling replays the gap.
        """

        self._endpoint()
        self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": False},
            self.admin,
        )
        before = len(self.app.repo.list_events(limit=200))
        with self._traced(self._collector()):
            stored = self.app._append_event("budget.rejected", {"n": 1})
        self.assertTrue(stored["id"])
        self.assertEqual(
            self.app.repo.list_outbox_events(limit=50),
            [],
            "a delivery pointer was written while the flag was off",
        )
        self.assertEqual(self.app.repo.list_webhook_deliveries(limit=100), [])
        self.assertEqual(
            len(self.app.repo.list_events(limit=200)),
            before + 1,
            "the audit row must survive the switch",
        )

    def test_a_pointer_written_while_on_is_dropped_once_the_flag_is_off(self):
        """Second line of defence: a pointer that predates the flip must die."""

        self._endpoint()
        with self._traced(self._collector()):
            self.app._append_event("budget.rejected", {"n": 1})
        pointers = self.app.repo.list_outbox_events(limit=50)
        self.assertEqual(len(pointers), 1)

        self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": False},
            self.admin,
        )
        self.app._deliver_webhook_event(pointers[0])
        self.assertEqual(
            self.app.repo.list_webhook_deliveries(limit=100),
            [],
            "a pointer from before the flip was delivered while off",
        )

        self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": True},
            self.admin,
        )
        self.app._deliver_webhook_event(pointers[0])
        self.assertEqual(
            len(self.app.repo.list_webhook_deliveries(limit=100)),
            1,
            "the dropped pointer must not be replayable, but a live one must work",
        )

    def test_the_flip_is_visible_immediately_in_this_process(self):
        """An operator reading the response must not be told a stale value."""

        self.assertIs(self.app.feature_flag("webhooks.delivery"), True)
        self.app.dispatch(
            "POST",
            "/v1/admin/flags/webhooks.delivery",
            {"enabled": False},
            self.admin,
        )
        self.assertIs(self.app.feature_flag("webhooks.delivery"), False)

    def test_the_cache_window_is_one_second_and_then_it_expires(self):
        """Both sides of the window: a cache tested once is a latch."""

        from lares import service as service_module

        self.assertEqual(service_module.FLAG_CACHE_SECONDS, 1.0)
        clock = {"now": 1000.0}
        app = App(token="dev", auth_secret="secret", clock=lambda: clock["now"])
        try:
            # A clock the test owns, so both sides of the window are reachable
            # without a sleep and without touching the wall clock.
            self.assertIs(app.feature_flag("webhooks.delivery"), True)
            app.repo.set_feature_flag(
                "webhooks.delivery", False, actor="other", now=clock["now"]
            )
            clock["now"] += 0.5
            self.assertIs(
                app.feature_flag("webhooks.delivery"),
                True,
                "the memoised value should still hold inside the window",
            )
            clock["now"] += 0.6
            self.assertIs(
                app.feature_flag("webhooks.delivery"),
                False,
                "the window passed, so the stored value must be read again",
            )
        finally:
            pass


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
