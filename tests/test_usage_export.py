import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch

from lares.cli import main
from lares.errors import BadRequest
from lares.repository import InMemoryRepository
from lares.usage_export import (
    build_stripe_export,
    export_csv,
    load_customer_map,
    meter_identifier,
    render_export,
    verify_stripe_export,
)
from lares.usage_report import build_usage_report


def _stamp(*parts):
    return datetime(*parts, tzinfo=timezone.utc).timestamp()


def _record(repo, *, tenant="a", cost=850, estimated=0, status="ok", created_at=None):
    return repo.append_usage_record(
        {
            "tenant_id": tenant,
            "character_id": "c1",
            "provider": "openai-compatible",
            "model": "deepseek-chat",
            "prompt_tokens": 1000 if cost else 0,
            "completion_tokens": 500 if cost else 0,
            "cost_micros": cost,
            "price_version": "test-v1",
            "estimated": estimated,
            "status": status,
            "created_at": created_at if created_at is not None else _stamp(2026, 1, 15),
        }
    )


CUSTOMERS = {"a": "cus_a", "b": "cus_b", "c": "cus_c"}
NOW = _stamp(2026, 2, 10)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        _record(self.repo, tenant="a", cost=850, estimated=1)
        _record(self.repo, tenant="a", cost=100, created_at=_stamp(2026, 2, 2))
        _record(self.repo, tenant="b", cost=150, estimated=1)
        _record(self.repo, tenant="c", cost=0)

    def _export(self, customers=CUSTOMERS):
        return build_stripe_export(
            self.repo, customer_map=customers, now=NOW
        )

    def test_one_event_per_finished_tenant_and_month(self):
        document = self._export()
        self.assertEqual(len(document["rows"]), 4)
        # NOW is 2026-02-10: February has not ended, so only January is billed.
        self.assertEqual(len(document["events"]), 2)
        pairs = [(row["tenant"], row["period"]) for row in document["rows"]]
        self.assertIn(("a", "2026-01"), pairs)
        self.assertIn(("a", "2026-02"), pairs)
        january = next(
            event for event in document["events"]
            if event["payload"]["stripe_customer_id"] == "cus_a"
            and event["payload"]["value"] == "0.000850"
        )
        self.assertEqual(january["event_name"], "lares_usage")
        self.assertEqual(
            january["payload"]["timestamp"], int(_stamp(2026, 2, 1))
        )

    def test_unfinished_month_is_reconciled_but_not_billed(self):
        document = self._export()
        february = next(
            row for row in document["rows"]
            if (row["tenant"], row["period"]) == ("a", "2026-02")
        )
        # The partial total is visible to finance, but it must not reach Stripe
        # under the whole-month identifier.
        self.assertEqual(february["cost_micros"], 100)
        self.assertIsNone(february["identifier"])
        self.assertIsNone(february["customer_id"])
        self.assertEqual(
            document["unfinished_periods"],
            [{"tenant": "a", "period": "2026-02"}],
        )
        self.assertFalse(
            any(
                event["payload"]["value"] == "0.000100"
                for event in document["events"]
            )
        )
        # Two runs of the same window therefore agree event-for-event.
        self.assertEqual(document["events"], self._export()["events"])

    def test_finished_month_is_billed_once_the_month_ends(self):
        # Same ledger, a clock one month later: February is now complete and
        # carries the full-month identifier.
        document = build_stripe_export(
            self.repo,
            customer_map=CUSTOMERS,
            now=_stamp(2026, 3, 10),
        )
        self.assertEqual(document["unfinished_periods"], [])
        self.assertEqual(len(document["events"]), 3)
        february = next(
            event for event in document["events"]
            if event["payload"]["value"] == "0.000100"
        )
        self.assertEqual(
            february["identifier"], meter_identifier("a", "2026-02", "lares_usage")
        )
        self.assertEqual(
            february["payload"]["timestamp"], int(_stamp(2026, 3, 1))
        )

    def test_totals_match_the_usage_report(self):
        document = self._export()
        report = build_usage_report(self.repo, tenant="a", group_by="month")
        self.assertEqual(document["totals"]["cost_micros"], 1100)
        self.assertEqual(report["totals"]["cost_micros"], 950)
        self.assertEqual(
            document["totals"]["cost_micros"],
            sum(row["cost_micros"] for row in document["rows"]),
        )
        self.assertEqual(document["totals"]["records"], 4)
        self.assertEqual(document["totals"]["estimated_records"], 2)
        self.assertEqual(document["totals"]["estimated_cost_micros"], 1000)

    def test_identifier_is_stable_and_stripe_shaped(self):
        first = self._export()
        second = self._export()
        self.assertEqual(first["events"], second["events"])
        identifier = first["events"][0]["identifier"]
        self.assertEqual(
            identifier, meter_identifier("a", "2026-01", "lares_usage")
        )
        self.assertLessEqual(len(identifier), 100)

    def test_checksum_detects_edits(self):
        document = self._export()
        self.assertTrue(verify_stripe_export(document))
        document["rows"][0]["cost_micros"] += 1
        self.assertFalse(verify_stripe_export(document))
        self.assertFalse(verify_stripe_export({}))
        self.assertFalse(verify_stripe_export("not-a-document"))

    def test_checksum_covers_the_billable_events(self):
        document = self._export()
        document["events"][0]["payload"]["value"] = "9.999999"
        self.assertFalse(verify_stripe_export(document))
        document = self._export()
        document["events"][0]["payload"]["stripe_customer_id"] = "cus_other"
        self.assertFalse(verify_stripe_export(document))
        document = self._export()
        document["events"] = []
        self.assertFalse(verify_stripe_export(document))

    def test_checksum_covers_every_field_but_itself(self):
        document = self._export()
        document["provider"] = "someone-else"
        self.assertFalse(verify_stripe_export(document))
        document = self._export()
        document["missing_customers"] = ["a"]
        self.assertFalse(verify_stripe_export(document))
        document = self._export()
        document["events"][0]["payload"]["timestamp"] += 1
        self.assertFalse(verify_stripe_export(document))

    def test_partial_month_window_is_rejected(self):
        windows = (
            (_stamp(2026, 1, 10), _stamp(2026, 1, 25)),
            (_stamp(2026, 1, 1), _stamp(2026, 1, 15)),
            (_stamp(2026, 1, 10), _stamp(2026, 2, 1) - 1e-6),
        )
        for since, until in windows:
            with self.assertRaises(BadRequest) as caught:
                build_stripe_export(
                    self.repo,
                    since=since,
                    until=until,
                    customer_map=CUSTOMERS,
                    now=NOW,
                )
            self.assertIn("whole UTC months", str(caught.exception))

    def test_month_aligned_window_is_accepted(self):
        document = build_stripe_export(
            self.repo,
            since=_stamp(2026, 1, 1),
            until=_stamp(2026, 2, 1) - 1e-6,
            customer_map=CUSTOMERS,
            now=NOW,
        )
        self.assertEqual(len(document["rows"]), 3)
        self.assertEqual({row["period"] for row in document["rows"]}, {"2026-01"})

    def test_zero_cost_periods_emit_no_event(self):
        document = self._export()
        row = next(row for row in document["rows"] if row["tenant"] == "c")
        self.assertEqual(row["cost_micros"], 0)
        self.assertIsNone(row["identifier"])
        self.assertEqual(document["zero_cost_periods"], 1)
        self.assertFalse(
            any(
                event["payload"]["stripe_customer_id"] == "cus_c"
                for event in document["events"]
            )
        )

    def test_missing_customers_are_reported(self):
        document = self._export(customers={"a": "cus_a"})
        self.assertEqual(document["missing_customers"], ["b"])
        # b has spend and no customer; of a's months only the finished one bills.
        self.assertEqual(len(document["events"]), 1)

    def test_csv_rows_sum_to_the_totals(self):
        document = self._export()
        text = export_csv(document)
        lines = [line for line in text.splitlines() if line]
        self.assertEqual(lines[0].split(",")[0], "tenant")
        self.assertEqual(len(lines), 5)
        self.assertIn("cus_a", text)
        self.assertEqual(
            sum(row["cost_micros"] for row in document["rows"]), 1100
        )

    def test_render_is_valid_json(self):
        document = self._export()
        decoded = json.loads(render_export(document))
        self.assertEqual(decoded["provider"], "stripe")
        self.assertTrue(verify_stripe_export(decoded))

    def test_ledger_currency_is_carried_into_the_export(self):
        repo = InMemoryRepository()
        repo.append_usage_record(
            {
                "tenant_id": "a",
                "provider": "p",
                "model": "deepseek-chat",
                "prompt_tokens": 10,
                "cost_micros": 250,
                "price_version": "eur-v1",
                "currency": "eur",
                "estimated": 0,
                "created_at": _stamp(2026, 1, 15),
            }
        )
        document = build_stripe_export(
            repo, customer_map={"a": "cus_a"}, now=NOW
        )
        self.assertEqual(document["currency"], "eur")
        self.assertEqual(document["rows"][0]["currency"], "eur")
        self.assertEqual(document["rows"][0]["cost"], 0.00025)
        self.assertEqual(document["events"][0]["payload"]["value"], "0.000250")

    def test_mixed_currency_windows_are_refused(self):
        repo = InMemoryRepository()
        for currency in ("usd", "eur"):
            repo.append_usage_record(
                {
                    "tenant_id": "a",
                    "provider": "p",
                    "model": "deepseek-chat",
                    "prompt_tokens": 10,
                    "cost_micros": 100,
                    "price_version": currency + "-v1",
                    "currency": currency,
                    "estimated": 0,
                    "created_at": _stamp(2026, 1, 15),
                }
            )
        with self.assertRaises(BadRequest):
            build_stripe_export(repo, customer_map={"a": "cus_a"}, now=NOW)

    def test_zero_cost_foreign_currency_row_still_refuses_the_export(self):
        # seat 2 F1: the currency declaration must cover every row that reaches
        # `rows`, not only the ones worth money. A gbp error row at cost 0 used
        # to slip past the refusal because `currencies` was built from
        # `cost_micros > 0`, producing a `currency: usd` document holding a gbp
        # row.
        repo = InMemoryRepository()
        repo.append_usage_record(
            {
                "tenant_id": "a",
                "provider": "p",
                "model": "deepseek-chat",
                "prompt_tokens": 10,
                "cost_micros": 5_000_000,
                "price_version": "usd-v1",
                "currency": "usd",
                "estimated": 0,
                "created_at": _stamp(2026, 1, 15),
            }
        )
        repo.append_usage_record(
            {
                "tenant_id": "a",
                "provider": "p",
                "model": "deepseek-chat",
                "prompt_tokens": 0,
                "cost_micros": 0,
                "price_version": "gbp-v1",
                "currency": "gbp",
                "estimated": 0,
                "created_at": _stamp(2026, 1, 16),
            }
        )
        with self.assertRaises(BadRequest) as raised:
            build_stripe_export(repo, customer_map={"a": "cus_a"}, now=NOW)
        message = str(raised.exception)
        self.assertIn("gbp", message)
        self.assertIn("usd", message)

    def test_a_single_currency_with_a_zero_cost_row_still_exports(self):
        # The refusal is about mixing, not about zero-cost rows: one currency
        # plus a free row is a normal month.
        repo = InMemoryRepository()
        for cost, stamp in ((5_000_000, _stamp(2026, 1, 15)), (0, _stamp(2025, 12, 15))):
            repo.append_usage_record(
                {
                    "tenant_id": "a",
                    "provider": "p",
                    "model": "deepseek-chat",
                    "prompt_tokens": 10,
                    "cost_micros": cost,
                    "price_version": "usd-v1",
                    "currency": "usd",
                    "estimated": 0,
                    "created_at": stamp,
                }
            )
        document = build_stripe_export(
            repo, customer_map={"a": "cus_a"}, now=NOW
        )
        self.assertEqual(document["currency"], "usd")
        self.assertEqual(document["zero_cost_periods"], 1)
        self.assertEqual(len(document["rows"]), 2)

    def test_csv_neutralizes_formula_injection(self):
        repo = InMemoryRepository()
        _record(repo, tenant="=SUM(A1)", cost=100)
        document = build_stripe_export(
            repo, customer_map={"=SUM(A1)": "@cmd"}, now=NOW
        )
        text = export_csv(document)
        self.assertIn("'=SUM(A1)", text)
        self.assertIn("'@cmd", text)
        self.assertNotIn(",=SUM(A1)", text)


class CustomerMapTests(unittest.TestCase):
    def test_loads_a_json_object(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as handle:
            json.dump({"a": "cus_a"}, handle)
            path = handle.name
        try:
            self.assertEqual(load_customer_map(path), {"a": "cus_a"})
        finally:
            os.unlink(path)

    def test_rejects_invalid_maps(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as handle:
            handle.write("[]")
            path = handle.name
        try:
            with self.assertRaises(BadRequest):
                load_customer_map(path)
        finally:
            os.unlink(path)
        with self.assertRaises(BadRequest):
            load_customer_map("/nonexistent/customers.json")


class CliExportTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        _record(self.repo, tenant="a", cost=850)
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def _customers_file(self):
        path = os.path.join(self.tempdir.name, "customers.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"a": "cus_a"}, handle)
        return path

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch("lares.factory.build_repository", return_value=self.repo):
            with redirect_stdout(out), redirect_stderr(err):
                code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_a_verifiable_file(self):
        out_path = os.path.join(self.tempdir.name, "stripe.json")
        code, out, _ = self._run(
            [
                "usage", "export",
                "--customers", self._customers_file(),
                "--out", out_path,
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("wrote 1 rows / 1 events", out)
        with open(out_path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
        self.assertTrue(verify_stripe_export(document))
        self.assertEqual(document["events"][0]["payload"]["value"], "0.000850")

    def test_missing_customer_is_an_error_without_the_flag(self):
        out_path = os.path.join(self.tempdir.name, "stripe.json")
        code, _, err = self._run(
            ["usage", "export", "--out", out_path]
        )
        self.assertEqual(code, 2)
        self.assertIn("no Stripe customer id", err)
        self.assertFalse(os.path.exists(out_path))

    def test_allow_missing_customers_still_exports_rows(self):
        code, out, err = self._run(
            ["usage", "export", "--allow-missing-customers", "--format", "csv"]
        )
        self.assertEqual(code, 0)
        self.assertIn("tenant,period,currency", out)
        self.assertIn("warning: no customer id", err)

    def test_invalid_window_is_clean(self):
        code, _, err = self._run(
            ["usage", "export", "--from", "not-a-date"]
        )
        self.assertEqual(code, 2)
        self.assertIn("invalid timestamp", err)

    def test_partial_month_window_is_a_clean_error(self):
        out_path = os.path.join(self.tempdir.name, "stripe.json")
        code, _, err = self._run(
            [
                "usage", "export",
                "--from", "2026-01-10",
                "--to", "2026-01-25",
                "--customers", self._customers_file(),
                "--out", out_path,
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("whole UTC months", err)
        self.assertFalse(os.path.exists(out_path))

    def test_month_aligned_window_writes_the_file(self):
        out_path = os.path.join(self.tempdir.name, "stripe.json")
        code, out, _ = self._run(
            [
                "usage", "export",
                "--from", "2026-01-01",
                "--to", "2026-01-31",
                "--customers", self._customers_file(),
                "--out", out_path,
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("wrote 1 rows / 1 events", out)
        with open(out_path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
        self.assertTrue(verify_stripe_export(document))


if __name__ == "__main__":
    unittest.main()
