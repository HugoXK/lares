import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch

from lares.cli import main
from lares.errors import BadRequest
from lares.repository import InMemoryRepository, SqliteRepository
from lares.usage_report import (
    build_usage_audit,
    build_usage_report,
    format_usage_report,
    format_window,
    parse_window,
)


def _stamp(*parts):
    return datetime(*parts, tzinfo=timezone.utc).timestamp()


def _record(
    repo,
    *,
    tenant="a",
    character=None,
    model="deepseek-chat",
    cost=850,
    prompt=1000,
    completion=500,
    estimated=0,
    status="ok",
    created_at=10.0,
    currency="usd",
):
    return repo.append_usage_record(
        {
            "tenant_id": tenant,
            "character_id": character,
            "provider": "openai-compatible",
            "model": model,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": 0,
            "cost_micros": cost,
            "price_version": "test-v1",
            "currency": currency,
            "estimated": estimated,
            "status": status,
            "created_at": created_at,
        }
    )


class DayBucketTests(unittest.TestCase):
    """A row is bucketed by the second it was written, never by a rounding."""

    def setUp(self):
        self.repo = SqliteRepository(":memory:")
        self.window = {
            "since": parse_window("2026-11-30"),
            "until": parse_window("2026-12-01", end_of_day=True),
        }
        # SQLite's strftime rounds to milliseconds: 23:59:59.9996Z rolls into
        # the next day.  The card's 999 ms sample and 00:00:00.0001Z keep theirs.
        for cost, moment in (
            (10, datetime(2026, 11, 30, 23, 59, 59, 999600)),
            (11, datetime(2026, 11, 30, 23, 59, 59, 999000)),
            (20, datetime(2026, 12, 1, 0, 0, 0, 100)),
        ):
            _record(self.repo, cost=cost, created_at=moment.replace(tzinfo=timezone.utc).timestamp())

    def tearDown(self):
        self.repo.close()

    def test_day_buckets_truncate_to_the_written_second_and_reconcile(self):
        days = {row["group"]: row for row in self.repo.usage_totals("a", group_by="day")}
        self.assertEqual(sorted(days), ["2026-11-30", "2026-12-01"])
        self.assertEqual((days["2026-11-30"]["records"], days["2026-11-30"]["cost_micros"]), (2, 21))
        self.assertEqual(days["2026-12-01"]["records"], 1)
        self.assertEqual([r["group"] for r in self.repo.usage_totals("a", group_by="month")], ["2026-11", "2026-12"])
        report = build_usage_report(self.repo, tenant="a", group_by="day", **self.window)
        model = build_usage_report(self.repo, tenant="a", group_by="model", **self.window)
        self.assertEqual(report["totals"], model["totals"])
        self.assertEqual(
            sum(row["cost_micros"] for row in report["rows"]),
            model["totals"]["cost_micros"],
        )


class WindowTests(unittest.TestCase):
    def test_date_start_is_utc_midnight(self):
        self.assertEqual(parse_window("2026-11-01"), _stamp(2026, 11, 1))

    def test_date_end_covers_the_whole_day(self):
        start = _stamp(2026, 11, 30)
        self.assertAlmostEqual(
            parse_window("2026-11-30", end_of_day=True), start + 86399.999999, places=5
        )

    def test_iso_and_epoch_are_accepted(self):
        self.assertEqual(
            parse_window("2026-11-30T12:00:00Z"), _stamp(2026, 11, 30, 12)
        )
        self.assertEqual(parse_window("100.5"), 100.5)

    def test_open_and_invalid_bounds(self):
        self.assertIsNone(parse_window(None))
        self.assertIsNone(parse_window(""))
        with self.assertRaises(BadRequest):
            parse_window("not-a-date")
        with self.assertRaises(BadRequest):
            parse_window("nan")

    def test_format_window_is_utc(self):
        self.assertEqual(format_window(None), "-")
        self.assertEqual(format_window(_stamp(2026, 11, 30, 12)), "2026-11-30T12:00:00Z")


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        _record(self.repo, character="c1", cost=850, estimated=1)
        _record(
            self.repo,
            character="c1",
            model="deepseek-reasoner",
            cost=0,
            prompt=0,
            completion=0,
            estimated=1,
            status="error",
            created_at=11.0,
        )

    def test_totals_match_the_ledger(self):
        report = build_usage_report(self.repo, tenant="a", group_by="model")
        ledger_cost = sum(
            row["cost_micros"] for row in self.repo.list_usage_records(tenant_id="a")
        )
        self.assertEqual(report["totals"]["cost_micros"], ledger_cost)
        self.assertEqual(report["totals"]["records"], 2)
        self.assertEqual(report["totals"]["unbilled_records"], 1)
        self.assertEqual(report["totals"]["estimated_records"], 2)
        self.assertEqual(report["totals"]["estimated_cost_micros"], 850)
        self.assertEqual(report["totals"]["cost"], 0.00085)
        self.assertEqual(report["totals"]["estimated_ratio"], 1.0)
        self.assertEqual(report["totals"]["currency"], "usd")
        self.assertEqual(
            [row["group"] for row in report["rows"]],
            ["deepseek-chat", "deepseek-reasoner"],
        )

    def test_character_grouping_marks_missing_character(self):
        _record(self.repo, character=None, model="reference", cost=0, created_at=12.0)
        report = build_usage_report(
            self.repo, tenant="a", group_by="character"
        )
        groups = {row["group"]: row for row in report["rows"]}
        self.assertEqual(groups["c1"]["records"], 2)
        self.assertEqual(groups["unknown"]["records"], 1)

    def test_currency_is_reported_and_mixed_is_flagged(self):
        _record(
            self.repo, model="eur-model", cost=100, created_at=12.0,
            currency="eur",
        )
        report = build_usage_report(self.repo, tenant="a", group_by="model")
        groups = {row["group"]: row for row in report["rows"]}
        self.assertEqual(groups["eur-model"]["currency"], "eur")
        self.assertEqual(groups["deepseek-chat"]["currency"], "usd")
        self.assertEqual(report["totals"]["currency"], "mixed")
        self.assertIn("currency=mixed", format_usage_report(report))

    def test_window_is_inclusive_for_a_date_end(self):
        late = _stamp(2026, 11, 30, 23, 59, 59)
        _record(self.repo, cost=10, created_at=late)
        _record(self.repo, cost=99, created_at=_stamp(2026, 12, 1))
        report = build_usage_report(
            self.repo,
            tenant="a",
            since=parse_window("2026-11-30"),
            until=parse_window("2026-11-30", end_of_day=True),
            group_by="day",
        )
        self.assertEqual(report["totals"]["records"], 1)
        self.assertEqual(report["totals"]["cost_micros"], 10)
        self.assertEqual(report["rows"][0]["group"], "2026-11-30")

    def test_unknown_group_by_is_rejected(self):
        with self.assertRaises(BadRequest):
            build_usage_report(self.repo, tenant="a", group_by="secret")

    def test_human_output_sanitizes_remote_labels(self):
        _record(self.repo, model="bad\nmodel", cost=0, created_at=13.0)
        report = build_usage_report(self.repo, tenant="a", group_by="model")
        text = format_usage_report(report)
        self.assertIn("bad?model", text)
        self.assertNotIn("bad\nmodel", text)
        self.assertIn("TOTAL", text)


class AuditTests(unittest.TestCase):
    def test_per_tenant_spend_unbilled_and_estimate_exposure(self):
        repo = InMemoryRepository()
        _record(repo, tenant="a", cost=850, estimated=0)
        _record(
            repo,
            tenant="a",
            model="deepseek-reasoner",
            cost=0,
            estimated=1,
            status="error",
            created_at=11.0,
        )
        _record(repo, tenant="b", cost=150, estimated=1, created_at=12.0)

        audit = build_usage_audit(repo)
        tenants = {row["tenant"]: row for row in audit["tenants"]}
        self.assertEqual(sorted(tenants), ["a", "b"])
        self.assertEqual(tenants["a"]["cost_micros"], 850)
        self.assertEqual(tenants["a"]["unbilled_records"], 1)
        self.assertEqual(tenants["a"]["estimated_records"], 1)
        self.assertEqual(tenants["a"]["unreconciled_estimated_micros"], 0)
        self.assertEqual(tenants["b"]["unreconciled_estimated_micros"], 150)
        self.assertEqual(audit["totals"]["cost_micros"], 1000)
        self.assertEqual(audit["totals"]["unbilled_records"], 1)
        self.assertEqual(audit["totals"]["estimated_cost_micros"], 150)

    def test_empty_ledger_is_a_zero_report(self):
        audit = build_usage_audit(InMemoryRepository())
        self.assertEqual(audit["tenants"], [])
        self.assertEqual(audit["totals"]["records"], 0)
        self.assertEqual(audit["totals"]["cost"], 0.0)


class CliTests(unittest.TestCase):
    def _run(self, argv, repo):
        out, err = io.StringIO(), io.StringIO()
        with patch("lares.factory.build_repository", return_value=repo):
            with redirect_stdout(out), redirect_stderr(err):
                code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_report_json_matches_the_ledger(self):
        repo = InMemoryRepository()
        _record(repo, cost=850)
        code, out, _ = self._run(
            ["usage", "report", "--tenant", "a", "--group-by", "model", "--json"],
            repo,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["totals"]["cost_micros"], 850)
        self.assertEqual(payload["rows"][0]["group"], "deepseek-chat")

    def test_report_human_output_has_a_total(self):
        repo = InMemoryRepository()
        _record(repo, cost=850)
        code, out, _ = self._run(
            ["usage", "report", "--tenant", "a", "--from", "2026-01-01"], repo
        )
        self.assertEqual(code, 0)
        self.assertIn("TOTAL", out)
        self.assertIn("cost", out)

    def test_report_rejects_an_invalid_window(self):
        code, _, err = self._run(
            ["usage", "report", "--from", "yesterday"], InMemoryRepository()
        )
        self.assertEqual(code, 2)
        self.assertIn("invalid timestamp", err)

    def test_report_rejects_an_inverted_window(self):
        code, _, err = self._run(
            [
                "usage", "report",
                "--from", "2026-12-02",
                "--to", "2026-12-01",
            ],
            InMemoryRepository(),
        )
        self.assertEqual(code, 2)
        self.assertIn("must not be after", err)

    def test_audit_usage_json_lists_tenants(self):
        repo = InMemoryRepository()
        _record(repo, tenant="a", cost=850)
        _record(repo, tenant="b", cost=150, created_at=11.0)
        code, out, _ = self._run(["audit", "usage", "--json"], repo)
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual([row["tenant"] for row in payload["tenants"]], ["a", "b"])
        self.assertEqual(payload["totals"]["cost_micros"], 1000)

    def test_action_is_required(self):
        code, _, _ = self._run(["usage"], InMemoryRepository())
        self.assertEqual(code, 2)
        code, _, _ = self._run(["audit"], InMemoryRepository())
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
