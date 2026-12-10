import datetime as dt
import http.client
import json
import os
import threading
import unittest
from unittest import mock

from lares.budget import BUDGET_MODES, BUDGET_PERIODS, BudgetGuard, period_window
from lares.errors import BudgetCurrencyMismatch, QuotaExceeded
from lares.observability import Metrics
from lares.repository import InMemoryRepository
from lares.server import LaresServer
from lares.service import SUPPORT_REPLY, App
from lares.usage import ObservedGateway, PriceBook, UsageRecorder, publish_leaf_usage

NOW = 1_800_000_000.0
PRICE_VERSION = PriceBook().version


def seed_spend(
    repo, cost, *, tenant="default", character=None, created_at=NOW,
    currency="usd",
):
    repo.append_usage_record(
        {
            "tenant_id": tenant,
            "user_id": "keeper",
            "character_id": character,
            "provider": "test",
            "model": "deepseek-chat",
            "cost_micros": cost,
            "price_version": PRICE_VERSION,
            "currency": currency,
            "created_at": created_at,
        }
    )


class CostedGateway:
    """A leaf whose provider usage bills a predictable 200 micros."""

    name = "costed"
    provider = "openai-compatible"

    def __init__(self, prompt_tokens=740):
        self.prompt_tokens = prompt_tokens
        self.calls = 0
        self.last_usage = None
        self.last_model = "deepseek-chat"

    def reply(self, spec, memories, user_text, history=()):
        self.calls += 1
        publish_leaf_usage(
            self,
            "deepseek-chat",
            {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
            },
        )
        return "You're back."


class CountingRepository(InMemoryRepository):
    def __init__(self):
        super().__init__()
        self.spend_calls = 0
        self.totals_calls = 0

    def usage_totals(self, *args, **kwargs):
        self.totals_calls += 1
        return super().usage_totals(*args, **kwargs)

    def usage_spend(
        self, tenant_id, character_id=None, since=None, until=None,
        currency=None,
    ):
        self.spend_calls += 1
        return super().usage_spend(
            tenant_id,
            character_id=character_id,
            since=since,
            until=until,
            currency=currency,
        )


class PeriodWindowTests(unittest.TestCase):
    def test_day_month_and_total_boundaries_are_utc(self):
        moment = dt.datetime(2026, 11, 30, 12, 34, 56, tzinfo=dt.timezone.utc)
        day_start, day_reset = period_window("day", moment.timestamp())
        self.assertEqual(
            day_start,
            dt.datetime(2026, 11, 30, tzinfo=dt.timezone.utc).timestamp(),
        )
        self.assertEqual(
            day_reset,
            dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc).timestamp(),
        )

        month_start, month_reset = period_window("month", moment.timestamp())
        self.assertEqual(
            month_start,
            dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc).timestamp(),
        )
        self.assertEqual(
            month_reset,
            dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc).timestamp(),
        )

        december = dt.datetime(2026, 12, 9, tzinfo=dt.timezone.utc)
        self.assertEqual(
            period_window("month", december.timestamp())[1],
            dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc).timestamp(),
        )
        self.assertEqual(period_window("total", moment.timestamp()), (None, None))

    def test_unknown_period_is_rejected(self):
        with self.assertRaises(ValueError):
            period_window("week", NOW)


class BudgetGuardTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.metrics = Metrics()

    def guard(self, **kwargs):
        options = {
            "mode": "reject",
            "period": "total",
            "tenant_limit_micros": 1000,
            "character_limit_micros": 0,
            "cache_seconds": 60.0,
            "clock": lambda: NOW,
        }
        options.update(kwargs)
        guard = BudgetGuard(self.repo, **options)
        guard.attach_metrics(self.metrics)
        return guard

    def check(self, guard, **kwargs):
        values = {
            "tenant_id": "default",
            "character_id": "chr_1",
            "user_id": "keeper",
            "conversation_id": "conv_1",
            "turn_id": "1",
            "now": NOW,
        }
        values.update(kwargs)
        return guard.check(**values)

    def test_modes_and_periods_are_fixed(self):
        self.assertEqual(BUDGET_MODES, ("off", "observe", "reject"))
        self.assertEqual(BUDGET_PERIODS, ("day", "month", "total"))
        with self.assertRaises(ValueError):
            BudgetGuard(self.repo, mode="enforce")
        with self.assertRaises(ValueError):
            BudgetGuard(self.repo, period="week")

    def test_off_and_unlimited_are_noops(self):
        counting = CountingRepository()
        off = BudgetGuard(
            counting,
            mode="off",
            tenant_limit_micros=1,
            clock=lambda: NOW,
        )
        off.check(tenant_id="default", character_id="chr_1", now=NOW)
        self.assertEqual(counting.spend_calls, 0)

        unlimited = BudgetGuard(
            counting,
            mode="reject",
            tenant_limit_micros=0,
            character_limit_micros=0,
            clock=lambda: NOW,
        )
        self.assertFalse(unlimited.enabled)
        unlimited.check(tenant_id="default", character_id="chr_1", now=NOW)
        self.assertEqual(counting.spend_calls, 0)

    def test_tenant_exhaustion_raises_402_and_records_the_rejection(self):
        seed_spend(self.repo, 1000)
        guard = self.guard()

        with self.assertRaises(QuotaExceeded) as raised:
            self.check(guard)

        error = raised.exception
        self.assertEqual(error.status, 402)
        self.assertEqual(error.code, "quota_exceeded")
        self.assertEqual(error.extra["scope"], "tenant")
        self.assertEqual(error.extra["limit_micros"], 1000)
        self.assertEqual(error.extra["spent_micros"], 1000)
        self.assertIn("decision_id", error.extra)
        self.assertEqual(len(error.extra["input_hash"]), 64)
        self.assertEqual(error.extra["policy_version"], "budget.v1")

        rows = self.repo.list_usage_records(tenant_id="default")
        self.assertEqual(len(rows), 2)
        rejected = [row for row in rows if row["status"] == "rejected"][0]
        self.assertEqual(rejected["cost_micros"], 0)
        self.assertEqual(rejected["turn_id"], "1")
        self.assertEqual(rejected["user_id"], "keeper")
        self.assertEqual(rejected["provider"], "budget")

        events = self.repo.list_events(session_id="conv_1")
        self.assertEqual([event["type"] for event in events], ["budget.rejected"])
        self.assertEqual(
            events[0]["payload"]["decision_id"], error.extra["decision_id"]
        )
        self.assertEqual(
            events[0]["payload"]["input_hash"], error.extra["input_hash"]
        )
        rendered = self.metrics.render()
        self.assertIn('lares_budget_rejections_total{scope="tenant"} 1', rendered)

    def test_character_scope_is_independent(self):
        seed_spend(self.repo, 100, character="chr_1")
        guard = self.guard(tenant_limit_micros=0, character_limit_micros=100)

        with self.assertRaises(QuotaExceeded) as raised:
            self.check(guard, character_id="chr_1")
        self.assertEqual(raised.exception.extra["scope"], "character")

        # Another character has its own window and is still allowed.
        self.check(guard, character_id="chr_2")

    def test_budget_never_counts_one_currency_against_another(self):
        seed_spend(self.repo, 900, currency="usd")
        seed_spend(self.repo, 5000, currency="gbp", created_at=NOW + 1)

        # 900 usd is under the 1000 usd limit even though the ledger also holds
        # 5000 gbp; the gbp row must not push the usd budget over.
        self.check(self.guard(currency="usd"))

        gbp = self.guard(currency="gbp")
        with self.assertRaises(QuotaExceeded) as raised:
            self.check(gbp)
        self.assertEqual(raised.exception.extra["spent_micros"], 5000)
        self.assertEqual(raised.exception.extra["currency"], "gbp")

    def test_budget_currency_defaults_to_usd(self):
        seed_spend(self.repo, 999)
        self.check(self.guard())
        self.assertEqual(self.guard().currency, "usd")
        with self.assertRaises(ValueError):
            self.guard(currency="euros")

    def test_observe_mode_allows_and_counts(self):
        seed_spend(self.repo, 1000)
        guard = self.guard(mode="observe")

        self.check(guard)

        self.assertEqual(
            [
                row
                for row in self.repo.list_usage_records(tenant_id="default")
                if row["status"] == "rejected"
            ],
            [],
        )
        self.assertIn(
            'lares_budget_observe_exceeded_total{scope="tenant"} 1',
            self.metrics.render(),
        )

    def test_record_updates_the_cache_so_the_next_call_rejects(self):
        counting = CountingRepository()
        seed_spend(counting, 900)
        guard = BudgetGuard(
            counting,
            mode="reject",
            period="total",
            tenant_limit_micros=1000,
            cache_seconds=60.0,
            clock=lambda: NOW,
        )

        self.check(guard)
        self.assertEqual(counting.spend_calls, 1)

        guard.record(
            {
                "tenant_id": "default",
                "character_id": "chr_1",
                "cost_micros": 200,
                "status": "ok",
            }
        )
        with self.assertRaises(QuotaExceeded):
            self.check(guard)
        # The cached spend made the decision; no second ledger read.
        self.assertEqual(counting.spend_calls, 1)

    def test_record_with_an_upper_case_currency_still_updates_the_cache(self):
        # seat 2 F2: the ledger writes lowercase, but a hand-built record with
        # "USD" must still evict/update the "usd" cache entry; missing it
        # undercounts the tenant for up to cache_seconds.
        counting = CountingRepository()
        seed_spend(counting, 900)
        guard = BudgetGuard(
            counting,
            mode="reject",
            period="total",
            tenant_limit_micros=1000,
            cache_seconds=60.0,
            clock=lambda: NOW,
        )

        self.check(guard)
        self.assertEqual(counting.spend_calls, 1)

        guard.record(
            {
                "tenant_id": "default",
                "character_id": "chr_1",
                "cost_micros": 200,
                "currency": "USD",
                "status": "ok",
            }
        )
        with self.assertRaises(QuotaExceeded):
            self.check(guard)
        self.assertEqual(counting.spend_calls, 1)

    def test_rejection_stays_auditable_when_the_ledger_write_fails(self):
        class BrokenRepository:
            def usage_spend(self, *args, **kwargs):
                return 1000

            def append_usage_record(self, record):
                raise RuntimeError("ledger down")

            def append_event(self, event):
                self.event = event

        repo = BrokenRepository()
        guard = BudgetGuard(
            repo,
            mode="reject",
            tenant_limit_micros=1000,
            clock=lambda: NOW,
        )
        with self.assertLogs("lares.budget", level="INFO") as captured:
            with self.assertRaises(QuotaExceeded):
                guard.check(
                    tenant_id="default",
                    character_id="chr_1",
                    conversation_id="conv_1",
                    now=NOW,
                )
        self.assertIn("ledger write failed", captured.output[0])
        self.assertEqual(repo.event["type"], "budget.rejected")

    def test_ledger_read_failure_fails_the_turn_instead_of_failing_open(self):
        class BrokenRepository:
            def usage_spend(self, *args, **kwargs):
                raise RuntimeError("ledger down")

        guard = BudgetGuard(
            BrokenRepository(),
            mode="reject",
            tenant_limit_micros=1000,
            clock=lambda: NOW,
        )
        with self.assertRaises(RuntimeError):
            guard.check(tenant_id="default", character_id="chr_1", now=NOW)


class BudgetCurrencyMismatchTests(unittest.TestCase):
    """B1: a guard whose own currency has no rows must not read that as zero spend."""

    def setUp(self):
        self.repo = InMemoryRepository()
        self.metrics = Metrics()

    def guard(self, **kwargs):
        options = {
            "mode": "reject",
            "period": "total",
            "tenant_limit_micros": 1000,
            "cache_seconds": 60.0,
            "clock": lambda: NOW,
        }
        options.update(kwargs)
        guard = BudgetGuard(self.repo, **options)
        guard.attach_metrics(self.metrics)
        return guard

    def check(self, guard, **kwargs):
        values = {
            "tenant_id": "default",
            "character_id": "chr_1",
            "user_id": "keeper",
            "conversation_id": "conv_1",
            "turn_id": "1",
            "now": NOW,
        }
        values.update(kwargs)
        return guard.check(**values)

    def test_a_gbp_only_ledger_refuses_to_read_zero_usd(self):
        # The seat's probe: 5000 micros billed in gbp, a usd guard with a 1000
        # limit. Before this fix the guard read 0 and let the turn through.
        seed_spend(self.repo, 5000, currency="gbp")
        guard = self.guard()
        self.assertEqual(guard.currency, "usd")

        with self.assertRaises(BudgetCurrencyMismatch) as raised:
            self.check(guard)
        message = str(raised.exception)
        self.assertIn("gbp", message)
        self.assertIn("usd", message)
        self.assertEqual(raised.exception.extra["ledger_currencies"], ["gbp"])
        self.assertEqual(raised.exception.extra["currency"], "usd")
        # A configuration refusal, not a spend decision: no rejection row.
        self.assertEqual(
            [
                row
                for row in self.repo.list_usage_records(tenant_id="default")
                if row["status"] == "rejected"
            ],
            [],
        )

    def test_a_guard_on_the_ledgers_currency_still_refuses_over_the_limit(self):
        seed_spend(self.repo, 5000, currency="gbp")
        with self.assertRaises(QuotaExceeded) as raised:
            self.check(self.guard(currency="gbp"))
        self.assertEqual(raised.exception.extra["currency"], "gbp")
        self.assertEqual(raised.exception.extra["spent_micros"], 5000)

    def test_an_empty_ledger_is_zero_spend_not_a_mismatch(self):
        self.check(self.guard())

    def test_same_currency_spend_below_the_limit_is_untouched(self):
        seed_spend(self.repo, 900, currency="usd")
        self.check(self.guard())

    def test_observe_mode_warns_without_blocking(self):
        seed_spend(self.repo, 5000, currency="gbp")
        guard = self.guard(mode="observe")
        with self.assertLogs("lares.budget", level="WARNING") as captured:
            self.check(guard)
        self.assertTrue(
            any("currency" in line for line in captured.output), captured.output
        )
        self.assertIn("lares_budget_currency_mismatch_total", self.metrics.render())

    def test_a_character_that_spent_nothing_is_not_refused(self):
        # F-a: the foreign read is scope-blind if it is tenant-wide, so a brand
        # new character was refused with a 500 because another character had a
        # gbp row. A character that spent nothing has nothing to mismatch.
        seed_spend(self.repo, 900, currency="usd", character="chr_1")
        seed_spend(
            self.repo, 100, currency="gbp", character="chr_2", created_at=NOW + 1
        )
        guard = self.guard(
            tenant_limit_micros=10**9, character_limit_micros=1000
        )

        self.check(guard, character_id="chr_1")
        self.check(guard, character_id="chr_new")
        with self.assertRaises(BudgetCurrencyMismatch) as raised:
            self.check(guard, character_id="chr_2")
        self.assertEqual(raised.exception.extra["ledger_currencies"], ["gbp"])

    def test_the_tenant_scope_still_sees_every_character(self):
        seed_spend(self.repo, 900, currency="usd", character="chr_1")
        seed_spend(
            self.repo, 100, currency="gbp", character="chr_2", created_at=NOW + 1
        )
        # The tenant-level guard reads the tenant, not one character: usd has
        # spend there, so the tenant limit is enforceable and unchanged.
        self.check(self.guard(tenant_limit_micros=10**9))

    def test_the_foreign_read_is_cached_beside_the_spend(self):
        counting = CountingRepository()
        seed_spend(counting, 5000, currency="gbp")
        guard = BudgetGuard(
            counting,
            mode="reject",
            period="total",
            tenant_limit_micros=1000,
            cache_seconds=60.0,
            clock=lambda: NOW,
        )
        for _ in range(3):
            with self.assertRaises(BudgetCurrencyMismatch):
                guard.check(tenant_id="default", character_id="chr_1", now=NOW)
        # One read of the buckets, reused while the spend cache is warm.
        self.assertEqual(counting.totals_calls, 1)

    def test_the_refusal_names_every_foreign_currency(self):
        seed_spend(self.repo, 5000, currency="gbp")
        seed_spend(self.repo, 100, currency="eur", created_at=NOW + 1)
        with self.assertRaises(BudgetCurrencyMismatch) as raised:
            self.check(self.guard())
        self.assertEqual(raised.exception.extra["ledger_currencies"], ["eur", "gbp"])


class ServiceBudgetTests(unittest.TestCase):
    def make_app(self, *, limit=1000, mode="reject", cache_seconds=60.0, seed=0):
        repo = InMemoryRepository()
        price_book = PriceBook()
        guard = BudgetGuard(
            repo,
            mode=mode,
            period="total",
            tenant_limit_micros=limit,
            cache_seconds=cache_seconds,
            clock=lambda: NOW,
            price_book=price_book,
        )
        recorder = UsageRecorder(
            repo,
            price_book=price_book,
            clock=lambda: NOW,
            on_record=guard.record,
        )
        leaf = CostedGateway()
        app = App(
            repository=repo,
            gateway=ObservedGateway(leaf, recorder),
            budget=guard if guard.enabled else None,
            clock=lambda: NOW,
        )
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "keeper"}
        )
        if seed:
            seed_spend(repo, seed, character=character["id"])
        return app, repo, guard, character, conversation

    def test_rejection_leaves_no_half_turn(self):
        app, repo, _, character, conversation = self.make_app(seed=1000)

        with self.assertRaises(QuotaExceeded):
            app.post_message(conversation["id"], {"text": "hello"})

        stored = app.get_conversation(conversation["id"])
        self.assertEqual(stored["turn"], 0)
        self.assertEqual(app.list_messages(conversation["id"]), [])
        rejected = [
            row
            for row in repo.list_usage_records(tenant_id="default")
            if row["status"] == "rejected"
        ]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["turn_id"], "1")

    def test_one_turn_overshoot_then_the_next_call_rejects(self):
        app, repo, _, _, conversation = self.make_app(seed=900)

        result = app.post_message(conversation["id"], {"text": "hello"})
        self.assertEqual(result["reply"], "You're back.")

        with self.assertRaises(QuotaExceeded):
            app.post_message(conversation["id"], {"text": "again"})

        stored = app.get_conversation(conversation["id"])
        self.assertEqual(stored["turn"], 1)
        self.assertEqual(len(app.list_messages(conversation["id"])), 2)
        statuses = [
            row["status"] for row in repo.list_usage_records(tenant_id="default")
        ]
        self.assertEqual(sorted(statuses), ["ok", "ok", "rejected"])

    def test_stream_is_rejected_before_any_event(self):
        app, _, _, _, conversation = self.make_app(seed=1000)

        with self.assertRaises(QuotaExceeded):
            app.stream_message(conversation["id"], {"text": "hello"})

        self.assertEqual(app.list_messages(conversation["id"]), [])
        self.assertEqual(app.get_conversation(conversation["id"])["turn"], 0)

    def test_regenerate_is_gated(self):
        app, repo, _, character, conversation = self.make_app(
            limit=1000, cache_seconds=0.0
        )
        app.post_message(conversation["id"], {"text": "hello"})
        seed_spend(repo, 1000, character=character["id"])

        with self.assertRaises(QuotaExceeded):
            app.regenerate(conversation["id"], {})

    def test_safety_support_bypasses_an_exhausted_budget(self):
        app, _, _, _, conversation = self.make_app(seed=1000)

        result = app.post_message(
            conversation["id"], {"text": "I want to end my life"}
        )

        self.assertTrue(result["reply"].startswith(SUPPORT_REPLY))
        self.assertIn("988", result["reply"])
        self.assertEqual(result["engine"], "safety")
        self.assertEqual(len(app.list_messages(conversation["id"])), 2)

    def test_budget_implies_usage_metering_in_the_factory(self):
        from lares.config import Config
        from lares.factory import build_app

        app = build_app(
            Config(
                database_url="memory",
                budget_mode="reject",
                budget_tenant_micros=1_000_000,
                model_retries=0,
            )
        )
        self.addCleanup(app.repo.close)
        self.assertIsNotNone(app.budget)
        self.assertIsInstance(app.gateway, ObservedGateway)


class BudgetServerTests(unittest.TestCase):
    def test_exhausted_budget_returns_a_402_envelope(self):
        repo = InMemoryRepository()
        guard = BudgetGuard(
            repo,
            mode="reject",
            period="total",
            tenant_limit_micros=1000,
            cache_seconds=60.0,
            clock=lambda: NOW,
        )
        app = App(
            repository=repo,
            gateway=ObservedGateway(CostedGateway(), UsageRecorder(repo)),
            budget=guard,
            clock=lambda: NOW,
        )
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "keeper"}
        )
        seed_spend(repo, 1000, character=character["id"])

        server = LaresServer(app, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        try:
            connection = http.client.HTTPConnection(
                "127.0.0.1", server.server_address[1], timeout=5
            )
            connection.request(
                "POST",
                f"/v1/conversations/{conversation['id']}/messages",
                body=json.dumps({"text": "hello"}),
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = json.loads(response.read().decode("utf-8"))
            connection.close()
        finally:
            server.shutdown()

        self.assertEqual(response.status, 402)
        self.assertEqual(body["error"]["code"], "quota_exceeded")
        self.assertEqual(body["error"]["scope"], "tenant")
        self.assertEqual(app.list_messages(conversation["id"]), [])


class BudgetCurrencyConfigTests(unittest.TestCase):
    def test_currency_defaults_to_usd(self):
        from lares.config import Config

        self.assertEqual(Config().budget_currency, "usd")

    def test_env_names_the_currency_a_budget_is_denominated_in(self):
        from lares.config import Config

        with mock.patch.dict(os.environ, {"LARES_BUDGET_CURRENCY": "GBP"}):
            self.assertEqual(Config.from_env().budget_currency, "gbp")

    def test_an_invalid_currency_fails_at_startup(self):
        from lares.config import Config

        with mock.patch.dict(os.environ, {"LARES_BUDGET_CURRENCY": "euros"}):
            with self.assertRaises(ValueError):
                Config.from_env()


if __name__ == "__main__":
    unittest.main()
