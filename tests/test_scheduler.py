import contextlib
import io
import os
import tempfile
import unittest
from datetime import datetime
from unittest import mock
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from lares.cli import main as cli_main
from lares.repository import InMemoryRepository, SqliteRepository
from lares.scheduler import (
    TICK_LEASE_NAME,
    ProactiveScheduler,
    process_owner,
)
from lares.service import App


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.clock = {"t": 1000.0}
        self.app = App(
            repository=InMemoryRepository(), clock=lambda: self.clock["t"]
        )
        self.character = self.app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.post_message(
            self.conversation["id"],
            {"text": "I prefer tea."},
            now=self.clock["t"],
        )
        self.scheduler = ProactiveScheduler(
            self.app, min_idle=3600, quiet=(0, 0)
        )

    def test_not_idle_is_not_selected(self):
        result = self.scheduler.tick(now=self.clock["t"] + 10)
        self.assertEqual(result.scanned, 1)
        self.assertEqual(result.eligible, 0)
        self.assertEqual(result.selected, 0)

    def test_idle_conversation_is_selected_and_recorded(self):
        result = self.scheduler.tick(now=self.clock["t"] + 7200)
        self.assertEqual(result.eligible, 1)
        self.assertEqual(result.selected, 1)
        self.assertEqual(result.recorded, 1)
        self.assertEqual(len(self.app.list_proactive(self.character["id"])), 1)

    def test_quiet_hours_suppress_selection(self):
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 23)
        )
        result = scheduler.tick(now=12 * 3600)
        self.assertEqual(result.selected, 0)

    def test_second_process_skips_when_tick_lease_is_held(self):
        """A held ``worker.tick`` turns the second process into one skip line."""

        self.assertTrue(
            self.app.repo.acquire_lease(
                TICK_LEASE_NAME, "scheduler-a", 300.0, now=self.clock["t"]
            )
        )

        outcome = self.scheduler.tick_leased(
            ttl_seconds=300.0, now=self.clock["t"]
        )

        self.assertFalse(outcome.ran)
        self.assertIsNone(outcome.result)
        self.assertEqual(outcome.holder, "scheduler-a")
        self.assertEqual(
            outcome.skip_line(), "skipped: worker.tick held by scheduler-a"
        )
        self.assertIn(
            "lares_worker_tick_skipped_total 1", self.app.metrics.render()
        )

    def test_tick_releases_the_lease_when_the_scan_raises(self):
        """The holder releases in ``finally``: a raise must not wedge the tick."""

        with mock.patch.object(
            self.scheduler, "tick", side_effect=RuntimeError("scan")
        ):
            with self.assertRaises(RuntimeError):
                self.scheduler.tick_leased(
                    ttl_seconds=300.0, now=self.clock["t"]
                )

        self.assertIsNone(
            self.app.repo.lease_holder(TICK_LEASE_NAME, now=self.clock["t"])
        )
        self.assertTrue(
            self.app.repo.acquire_lease(
                TICK_LEASE_NAME, "someone-else", 300.0, now=self.clock["t"]
            )
        )

    def test_a_leased_tick_scans_once_and_frees_the_lease(self):
        outcome = self.scheduler.tick_leased(
            ttl_seconds=300.0, now=self.clock["t"] + 7200
        )

        self.assertTrue(outcome.ran)
        self.assertEqual(outcome.result.scanned, 1)
        self.assertIsNone(
            self.app.repo.lease_holder(
                TICK_LEASE_NAME, now=self.clock["t"] + 7200
            )
        )

    def test_the_skip_names_a_holder_that_lives_in_the_database(self):
        """A second process reads the holder from storage, not from memory."""

        with tempfile.TemporaryDirectory() as tmp:
            repo = SqliteRepository(os.path.join(tmp, "tick.db"))
            self.addCleanup(repo.close)
            app = App(repository=repo, clock=lambda: self.clock["t"])
            self.assertTrue(
                repo.acquire_lease(
                    TICK_LEASE_NAME, "node-b:77", 300.0, now=self.clock["t"]
                )
            )

            scheduler = ProactiveScheduler(
                app, min_idle=3600, quiet=(0, 0), lease_owner="node-a:11"
            )
            outcome = scheduler.tick_leased(
                ttl_seconds=300.0, now=self.clock["t"]
            )

        self.assertFalse(outcome.ran)
        self.assertEqual(outcome.holder, "node-b:77")

    def test_the_tick_lease_name_is_fixed_and_carries_no_subject(self):
        """Security: the row is process-only, which is why DSAR may exempt it."""

        captured = {}
        real = self.app.repo.acquire_lease

        def spy(name, owner, ttl_seconds, now=None):
            captured.update(name=name, owner=owner)
            return real(name, owner, ttl_seconds, now=now)

        with mock.patch.object(self.app.repo, "acquire_lease", side_effect=spy):
            self.scheduler.tick_leased(
                ttl_seconds=300.0, now=self.clock["t"]
            )

        self.assertEqual(TICK_LEASE_NAME, "worker.tick")
        self.assertEqual(captured["name"], TICK_LEASE_NAME)
        subjects = (
            self.character["id"],
            self.conversation["id"],
            self.conversation["user_id"],
        )
        for subject in subjects:
            self.assertNotIn(subject, captured["name"])
            self.assertNotIn(subject, captured["owner"])
        self.assertNotIn("@", captured["owner"])

    def test_the_owner_is_a_host_and_pid_not_a_person(self):
        owner = process_owner()

        host, _, pid = owner.rpartition(":")
        self.assertTrue(host)
        self.assertEqual(int(pid), os.getpid())
        self.assertNotIn("@", owner)
        self.assertEqual(
            ProactiveScheduler(self.app, quiet=(0, 0)).lease_owner, owner
        )

    def _decisions(self):
        return [
            row for row in self.app.list_proactive(self.character["id"], 1000)
            if row.get("kind") == "decision"
        ]

    def test_fixed_offset_quiet_hours_are_unchanged_without_timezone(self):
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(22, 23), tz_offset_hours=5.0
        )
        # 17:00 UTC + 5h is 22:00 local, so the legacy fixed offset is quiet.
        result = scheduler.tick(now=17 * 3600)
        self.assertEqual(result.selected, 0)
        self.assertEqual(result.timezone_source, "offset")

    def test_dst_spring_forward_sends_once(self):
        zone = ZoneInfo("America/New_York")
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(22, 8), timezone="America/New_York"
        )
        now = datetime(2026, 3, 8, 12, 0, tzinfo=zone).timestamp()
        window_key, send_at = scheduler._window(self.conversation["id"], now)
        self.assertIsNotNone(window_key)
        self.assertLessEqual(send_at, now)
        result = scheduler.tick(now=send_at + 60)
        self.assertEqual(result.decisions, 1)
        self.assertEqual(len(self._decisions()), 1)
        sent = self._decisions()[0]["created_at"]
        self.assertEqual(
            datetime.fromtimestamp(sent, tz=zone).strftime("%Y-%m-%d"),
            "2026-03-08",
        )

    def test_dst_fall_back_never_sends_twice(self):
        zone = ZoneInfo("America/New_York")
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 0), timezone="America/New_York"
        )
        first = datetime(2026, 11, 1, 1, 30, fold=0, tzinfo=zone).timestamp()
        second = datetime(2026, 11, 1, 1, 30, fold=1, tzinfo=zone).timestamp()
        self.assertNotEqual(first, second)
        window_key, send_at = scheduler._window(self.conversation["id"], first)
        self.assertIsNotNone(window_key)
        self.assertLessEqual(send_at, first)
        self.assertEqual(scheduler.tick(now=first).decisions, 1)
        self.assertEqual(scheduler.tick(now=second).decisions, 0)
        self.assertEqual(len(self._decisions()), 1)

    def test_tick_is_idempotent_per_window(self):
        zone = ZoneInfo("America/New_York")
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 0), timezone="America/New_York"
        )
        now = datetime(2026, 7, 1, 12, 0, tzinfo=zone).timestamp()
        window_key, send_at = scheduler._window(self.conversation["id"], now)
        self.assertIsNotNone(window_key)
        self.assertEqual(scheduler.tick(now=send_at + 60).decisions, 1)
        self.assertEqual(scheduler.tick(now=send_at + 60).decisions, 0)
        self.assertEqual(len(self._decisions()), 1)

    def test_a_crash_after_the_decision_cannot_send_twice_in_one_window(self):
        """#764: the window marker must not trail the persisted decision.

        The reservation is written before ``decide_proactive`` runs, so a
        process that dies after the decision was stored leaves the window
        claimed. The next tick skips it instead of sending a second time.
        """

        zone = ZoneInfo("America/New_York")
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 0), timezone="America/New_York"
        )
        now = datetime(2026, 3, 8, 12, 0, tzinfo=zone).timestamp()
        window_key, send_at = scheduler._window(self.conversation["id"], now)
        self.assertIsNotNone(window_key)
        persist = self.app.decide_proactive
        calls = []

        def dies_after_persisting(payload, *, now=None):
            result = persist(payload, now=now)
            calls.append(result)
            if len(calls) == 1:
                raise RuntimeError("process died after the decision was stored")
            return result

        with mock.patch.object(
            self.app, "decide_proactive", side_effect=dies_after_persisting
        ):
            with self.assertRaises(RuntimeError):
                scheduler.tick(now=send_at + 60)
            self.assertEqual(len(self._decisions()), 1)
            self.assertEqual(scheduler.tick(now=send_at + 120).decisions, 0)

        # The second tick never reached the decision at all: the window was
        # already reserved, which is the property under test.
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(self._decisions()), 1)

    def test_a_window_marker_survives_a_thousand_later_events(self):
        """#764: the marker is looked up by key, not by scanning the tail.

        The old check read the newest 1000 events for the character, so a busy
        window pushed the marker out of range and the next tick sent again.
        """

        zone = ZoneInfo("America/New_York")
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 0), timezone="America/New_York"
        )
        now = datetime(2026, 7, 1, 12, 0, tzinfo=zone).timestamp()
        window_key, send_at = scheduler._window(self.conversation["id"], now)
        self.assertIsNotNone(window_key)
        self.assertEqual(scheduler.tick(now=send_at + 60).decisions, 1)
        self.assertEqual(len(self._decisions()), 1)
        for index in range(1100):
            self.app.repo.append_proactive(
                {
                    "character_id": self.character["id"],
                    "user_id": self.conversation["user_id"],
                    "kind": "scheduler.tick",
                    "payload": {
                        "conversation_id": self.conversation["id"],
                        "window_key": f"older-window-{index}",
                        "timezone": "America/New_York",
                    },
                    "decision": {},
                    "created_at": send_at + 61 + index,
                }
            )
        self.assertEqual(scheduler.tick(now=send_at + 120).decisions, 0)
        # The 1000-row tail no longer contains the send, so count without it.
        rows = self.app.repo.list_proactive(self.character["id"], 5000)
        self.assertEqual(
            len([row for row in rows if row.get("kind") == "decision"]), 1
        )

    def test_jitter_is_deterministic_per_window(self):
        zone = ZoneInfo("America/New_York")
        now = datetime(2026, 7, 1, 12, 0, tzinfo=zone).timestamp()
        first = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 0), timezone="America/New_York"
        )
        second = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 0), timezone="America/New_York"
        )
        key_a, at_a = first._window(self.conversation["id"], now)
        key_b, at_b = second._window(self.conversation["id"], now)
        self.assertEqual((key_a, at_a), (key_b, at_b))
        key_c, at_c = first._window("another-conversation", now)
        self.assertEqual(key_a, key_c)
        self.assertNotEqual(at_a, at_c)

    def test_unknown_zone_exits_nonzero(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            with self.assertRaises(SystemExit) as raised:
                cli_main(["schedule", "--once", "--timezone", "Not/AZone"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Not/AZone", error.getvalue().strip().splitlines()[-1])

    def test_missing_tzdata_falls_back_to_offset(self):
        with mock.patch(
            "lares.scheduler.available_timezones", return_value=set()
        ), mock.patch(
            "lares.scheduler.ZoneInfo",
            side_effect=ZoneInfoNotFoundError("no system tzdata"),
        ):
            scheduler = ProactiveScheduler(
                self.app,
                min_idle=0,
                quiet=(0, 0),
                timezone="America/New_York",
            )
        self.assertIsNone(scheduler.zone)
        self.assertEqual(scheduler.timezone_source, "offset-fallback")
        result = scheduler.tick(now=self.clock["t"] + 7200)
        self.assertEqual(result.timezone_source, "offset-fallback")
        self.assertEqual(result.decisions, 1)

    def test_run_forever_reports_a_skip_and_keeps_going(self):
        self.assertTrue(
            self.app.repo.acquire_lease(
                TICK_LEASE_NAME, "scheduler-a", 300.0, now=self.clock["t"]
            )
        )
        seen = []
        rounds = {"n": 0}

        def stop():
            rounds["n"] += 1
            return rounds["n"] > 1

        with mock.patch("lares.scheduler.time.sleep"):
            self.scheduler.run_forever(
                60.0, stop=stop, on_skip=seen.append
            )

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].holder, "scheduler-a")


class ScheduleCliTests(unittest.TestCase):
    """The ``lares schedule`` command takes the lease and reports the skip."""

    def setUp(self):
        self.clock = {"t": 1000.0}
        self.app = App(
            repository=InMemoryRepository(), clock=lambda: self.clock["t"]
        )
        self.character = self.app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.post_message(
            self.conversation["id"],
            {"text": "I prefer tea."},
            now=self.clock["t"],
        )

    def _run(self, argv):
        out = io.StringIO()
        with mock.patch(
            "lares.factory.build_app", return_value=self.app
        ), contextlib.redirect_stdout(out):
            code = cli_main(argv)
        return code, out.getvalue()

    def test_schedule_once_reports_the_skip_and_exits_zero(self):
        self.assertTrue(
            self.app.repo.acquire_lease(
                TICK_LEASE_NAME, "node-b:77", 300.0, now=self.clock["t"]
            )
        )

        code, out = self._run(["schedule", "--once"])

        self.assertEqual(code, 0)
        self.assertEqual(
            out.strip(), "skipped: worker.tick held by node-b:77"
        )
        self.assertEqual(
            self.app.repo.lease_holder(TICK_LEASE_NAME, now=self.clock["t"]),
            "node-b:77",
        )

    def test_schedule_once_scans_when_the_lease_is_free(self):
        code, out = self._run(["schedule", "--once"])

        self.assertEqual(code, 0)
        self.assertIn("SchedulerResult(scanned=1", out)
        self.assertIsNone(
            self.app.repo.lease_holder(TICK_LEASE_NAME, now=self.clock["t"])
        )

    def test_lease_ttl_defaults_to_twice_the_interval(self):
        captured = {}
        real = self.app.repo.acquire_lease

        def spy(name, owner, ttl_seconds, now=None):
            captured["ttl"] = ttl_seconds
            return real(name, owner, ttl_seconds, now=now)

        with mock.patch.object(self.app.repo, "acquire_lease", side_effect=spy):
            code, _ = self._run(["schedule", "--once", "--interval", "90"])

        self.assertEqual(code, 0)
        self.assertEqual(captured["ttl"], 180.0)

    def test_lease_ttl_flag_overrides_the_default(self):
        captured = {}
        real = self.app.repo.acquire_lease

        def spy(name, owner, ttl_seconds, now=None):
            captured["ttl"] = ttl_seconds
            return real(name, owner, ttl_seconds, now=now)

        with mock.patch.object(self.app.repo, "acquire_lease", side_effect=spy):
            code, _ = self._run(
                ["schedule", "--once", "--interval", "90", "--lease-ttl", "7"]
            )

        self.assertEqual(code, 0)
        self.assertEqual(captured["ttl"], 7.0)

    def test_the_help_names_the_lease_flag_on_one_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as raised:
                cli_main(["schedule", "--help"])

        self.assertEqual(raised.exception.code, 0)
        lines = [line for line in out.getvalue().splitlines() if "lease" in line]
        self.assertEqual(len(lines), 1, out.getvalue())
        self.assertIn("--lease-ttl", lines[0])


if __name__ == "__main__":
    unittest.main()
