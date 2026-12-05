import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch

from lares.cli import main
from lares.errors import BadRequest
from lares.repository import InMemoryRepository
from lares.usage_reconcile import (
    InvoiceError,
    build_reconciliation,
    check_period,
    parse_invoice,
)

SINCE = 1000.0
UNTIL = 2000.0
HEADER = "model,prompt_tokens,completion_tokens,cost,currency,period_start,period_end"


def _record(
    repo,
    *,
    tenant="a",
    character=None,
    model="deepseek-chat",
    cost=850,
    prompt=1000,
    completion=500,
    created_at=1500.0,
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
            "estimated": 0,
            "status": "ok",
            "created_at": created_at,
        }
    )


def _csv(*lines, header=HEADER):
    return (header + "\r\n" + "\r\n".join(lines) + "\r\n").encode("utf-8")


def _line(model="deepseek-chat", cost="0.000850", currency="usd",
          start="1000", end="2000", prompt="1000", completion="500"):
    return f"{model},{prompt},{completion},{cost},{currency},{start},{end}"


class ParseInvoiceTests(unittest.TestCase):
    def test_bom_and_crlf_are_accepted(self):
        payload = b"\xef\xbb\xbf" + _csv(_line())
        invoice = parse_invoice(payload)
        self.assertEqual(invoice["lines"][0]["cost_micros"], 850)
        self.assertEqual(invoice["period"], (SINCE, UNTIL))

    def test_blank_lines_are_skipped(self):
        payload = _csv("", _line(), "   ", _line(model="other"))
        invoice = parse_invoice(payload)
        self.assertEqual(len(invoice["lines"]), 2)

    def test_unknown_column_is_refused_by_name(self):
        payload = _csv(_line(), header=HEADER + ",tax")
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("unknown column(s): tax", str(raised.exception))

    def test_missing_column_is_refused_by_name(self):
        payload = _csv(_line(), header=HEADER.replace(",currency", ""))
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("missing column(s): currency", str(raised.exception))

    def test_duplicate_column_is_refused(self):
        payload = _csv(_line(), header=HEADER + ",model")
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("repeats the column 'model'", str(raised.exception))

    def test_a_short_row_is_refused_with_its_number(self):
        payload = _csv("deepseek-chat,1000,500,0.00085,usd")
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("invoice row 2: expected 7 fields, found 5", str(raised.exception))

    def test_a_sub_micro_cost_is_refused_not_rounded(self):
        payload = _csv(_line(cost="0.0000004"))
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("finer than one micro", str(raised.exception))

    def test_a_negative_cost_is_refused(self):
        payload = _csv(_line(cost="-1"))
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("must not be negative", str(raised.exception))

    def test_an_unknown_currency_code_is_refused(self):
        payload = _csv(_line(currency="usdollar"))
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("not a three-letter code", str(raised.exception))

    def test_currency_case_is_normalized(self):
        payload = _csv(_line(currency="USD"))
        invoice = parse_invoice(payload)
        self.assertEqual(invoice["lines"][0]["currency"], "usd")

    def test_a_non_numeric_token_count_is_refused(self):
        payload = _csv(_line(prompt="many"))
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("must be a whole number", str(raised.exception))

    def test_a_changing_period_inside_one_invoice_is_refused(self):
        payload = _csv(_line(), _line(model="other", start="1001"))
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(payload)
        self.assertIn("period does not match", str(raised.exception))

    def test_an_empty_invoice_is_refused(self):
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(b"")
        self.assertIn("no header row", str(raised.exception))

    def test_a_header_only_invoice_is_refused(self):
        with self.assertRaises(InvoiceError) as raised:
            parse_invoice(_csv().replace(b"\r\n\r\n", b"\r\n"))
        self.assertIn("no data rows", str(raised.exception))

    def test_an_offset_that_names_the_same_instant_is_accepted(self):
        payload = _csv(_line(start="1970-01-01T02:16:40+02:00", end="2000"))
        invoice = parse_invoice(payload)
        self.assertAlmostEqual(invoice["period"][0], SINCE, places=6)

    def test_an_offset_that_shifts_the_window_is_refused(self):
        payload = _csv(_line(start="1970-01-01T00:16:40+02:00", end="2000"))
        invoice = parse_invoice(payload)
        with self.assertRaises(InvoiceError) as raised:
            check_period(invoice, since=SINCE, until=UNTIL)
        self.assertIn("does not match the requested window", str(raised.exception))


class PeriodTests(unittest.TestCase):
    def setUp(self):
        self.invoice = parse_invoice(_csv(_line()))

    def test_an_open_window_is_refused(self):
        with self.assertRaises(InvoiceError) as raised:
            check_period(self.invoice, since=None, until=UNTIL)
        self.assertIn("needs both --from and --to", str(raised.exception))

    def test_a_matching_window_passes(self):
        check_period(self.invoice, since=SINCE, until=UNTIL)

    def test_a_shifted_window_is_refused(self):
        with self.assertRaises(InvoiceError):
            check_period(self.invoice, since=SINCE + 1, until=UNTIL)


class BuildReconciliationTests(unittest.TestCase):
    def _invoice(self, *lines):
        return parse_invoice(_csv(*lines))

    def test_an_exact_match_is_ok(self):
        repo = InMemoryRepository()
        _record(repo, cost=850)
        result = build_reconciliation(
            repo, tenant="a", invoice=self._invoice(_line()),
            since=SINCE, until=UNTIL,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["differences"], [])

    def test_two_opposite_errors_do_not_cancel(self):
        repo = InMemoryRepository()
        _record(repo, model="m1", cost=100)
        _record(repo, model="m2", cost=200, created_at=1501.0)
        invoice = self._invoice(
            _line(model="m1", cost="0.000150"),
            _line(model="m2", cost="0.000150"),
        )
        result = build_reconciliation(
            repo, tenant="a", invoice=invoice, since=SINCE, until=UNTIL
        )
        # +25 and -25; a grand-total check would read 300 == 300 and pass.
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["differences"]), 2)
        self.assertEqual(
            sorted(row["delta_micros"] for row in result["differences"]), [-50, 50]
        )

    def test_tolerance_is_per_triple(self):
        repo = InMemoryRepository()
        _record(repo, cost=100)
        _record(repo, model="m2", cost=200, created_at=1501.0)
        invoice = self._invoice(
            _line(model="deepseek-chat", cost="0.000105"),
            _line(model="m2", cost="0.000200"),
        )
        result = build_reconciliation(
            repo, tenant="a", invoice=invoice, since=SINCE, until=UNTIL,
            tolerance_micros=10,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["matched"], 2)

    def test_both_directions_are_reported_separately(self):
        repo = InMemoryRepository()
        _record(repo, model="ledger-only", cost=500)
        invoice = self._invoice(_line(model="invoice-only", cost="0.000700"))
        result = build_reconciliation(
            repo, tenant="a", invoice=invoice, since=SINCE, until=UNTIL
        )
        self.assertFalse(result["ok"])
        self.assertEqual(
            [row["model"] for row in result["ledger_only"]], ["ledger-only"]
        )
        self.assertEqual(
            [row["model"] for row in result["invoice_only"]], ["invoice-only"]
        )

    def test_currencies_are_separate_triples(self):
        repo = InMemoryRepository()
        _record(repo, cost=850)
        _record(repo, cost=100, currency="gbp", created_at=1501.0)
        invoice = self._invoice(
            _line(cost="0.000850"),
            _line(cost="0.000100", currency="gbp"),
        )
        result = build_reconciliation(
            repo, tenant="a", invoice=invoice, since=SINCE, until=UNTIL
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["matched"], 2)

    def test_the_invoice_never_rewrites_the_ledger(self):
        repo = InMemoryRepository()
        _record(repo, cost=850)
        before = len(repo.list_usage_records(tenant_id="a", limit=10))
        build_reconciliation(
            repo, tenant="a",
            invoice=self._invoice(_line(cost="0.000900")),
            since=SINCE, until=UNTIL,
        )
        after = len(repo.list_usage_records(tenant_id="a", limit=10))
        self.assertEqual(before, after)

    def test_the_ledger_is_read_once(self):
        class CountingRepository(InMemoryRepository):
            totals_calls = 0

            def usage_totals(self, *args, **kwargs):
                type(self).totals_calls += 1
                return super().usage_totals(*args, **kwargs)

        repo = CountingRepository()
        CountingRepository.totals_calls = 0
        _record(repo, cost=850)
        build_reconciliation(
            repo, tenant="a",
            invoice=self._invoice(
                _line(cost="0.000850"), _line(model="invoice-only")
            ),
            since=SINCE, until=UNTIL,
        )
        self.assertEqual(CountingRepository.totals_calls, 1)

    def test_the_window_excludes_rows_outside_it(self):
        repo = InMemoryRepository()
        _record(repo, cost=850, created_at=999.0)
        result = build_reconciliation(
            repo, tenant="a", invoice=self._invoice(_line()),
            since=SINCE, until=UNTIL,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(
            [row["model"] for row in result["invoice_only"]], ["deepseek-chat"]
        )

    def test_a_negative_tolerance_is_refused(self):
        repo = InMemoryRepository()
        with self.assertRaises(BadRequest):
            build_reconciliation(
                repo, tenant="a", invoice=self._invoice(_line()),
                since=SINCE, until=UNTIL, tolerance_micros=-1,
            )


class CliTests(unittest.TestCase):
    def _run(self, argv, repo):
        out, err = io.StringIO(), io.StringIO()
        with patch("lares.factory.build_repository", return_value=repo):
            with redirect_stdout(out), redirect_stderr(err):
                code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def _write(self, payload):
        import tempfile
        from pathlib import Path

        handle = tempfile.NamedTemporaryFile(
            mode="wb", suffix=".csv", delete=False
        )
        handle.write(payload)
        handle.close()
        return Path(handle.name)

    def _argv(self, path, *extra):
        return [
            "usage", "reconcile", "--invoice", str(path), "--tenant", "a",
            "--from", str(SINCE), "--to", str(UNTIL), *extra,
        ]

    def test_an_exact_match_exits_zero(self):
        repo = InMemoryRepository()
        _record(repo, cost=850)
        path = self._write(_csv(_line()))
        code, out, _ = self._run(self._argv(path, "--json"), repo)
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        code, out, _ = self._run(self._argv(path), repo)
        self.assertEqual(code, 0)
        self.assertIn("OK: the invoice and the ledger agree", out)

    def test_a_difference_exits_one_and_names_both_sides(self):
        repo = InMemoryRepository()
        _record(repo, cost=850)
        path = self._write(_csv(_line(cost="0.000900")))
        code, out, _ = self._run(self._argv(path), repo)
        self.assertEqual(code, 1)
        self.assertIn("Differences", out)
        self.assertIn("ledger 850", out)
        self.assertIn("invoice 900", out)
        self.assertIn("delta -50", out)

    def test_a_malformed_invoice_exits_two(self):
        repo = InMemoryRepository()
        path = self._write(_csv(_line(), header=HEADER + ",tax"))
        code, _, err = self._run(self._argv(path), repo)
        self.assertEqual(code, 2)
        self.assertIn("unknown column(s): tax", err)

    def test_a_period_mismatch_exits_two(self):
        repo = InMemoryRepository()
        path = self._write(_csv(_line(start="1001")))
        code, _, err = self._run(self._argv(path), repo)
        self.assertEqual(code, 2)
        self.assertIn("does not match the requested window", err)

    def test_the_documented_date_pair_accepts_a_next_midnight_period_end(self):
        repo = InMemoryRepository()
        _record(
            repo,
            cost=850,
            created_at=datetime(2026, 11, 15, tzinfo=timezone.utc).timestamp(),
        )
        path = self._write(
            _csv(
                _line(
                    start="2026-11-01T00:00:00Z",
                    end="2026-12-01T00:00:00Z",
                )
            )
        )
        code, out, err = self._run(
            [
                "usage", "reconcile", "--invoice", str(path), "--tenant", "a",
                "--from", "2026-11-01", "--to", "2026-11-30", "--json",
            ],
            repo,
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["matched"], 1)

    def test_a_one_day_date_pair_ends_at_the_following_midnight(self):
        # A date-only --to names a half-open day: --to 2026-12-01 is
        # [2026-12-01T00:00:00Z, 2026-12-02T00:00:00Z), not 23:59:59.
        repo = InMemoryRepository()
        _record(
            repo,
            cost=850,
            created_at=datetime(2026, 12, 1, 12, tzinfo=timezone.utc).timestamp(),
        )
        path = self._write(
            _csv(
                _line(
                    start="2026-12-01T00:00:00Z",
                    end="2026-12-02T00:00:00Z",
                )
            )
        )
        code, out, err = self._run(
            [
                "usage", "reconcile", "--invoice", str(path), "--tenant", "a",
                "--from", "2026-12-01", "--to", "2026-12-01", "--json",
            ],
            repo,
        )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["ok"])

    def test_a_next_midnight_outside_the_requested_range_exits_two(self):
        repo = InMemoryRepository()
        path = self._write(
            _csv(
                _line(
                    start="2026-11-01T00:00:00Z",
                    end="2026-12-02T00:00:00Z",
                )
            )
        )
        code, _, err = self._run(
            [
                "usage", "reconcile", "--invoice", str(path), "--tenant", "a",
                "--from", "2026-11-01", "--to", "2026-11-30",
            ],
            repo,
        )
        self.assertEqual(code, 2)
        self.assertIn("does not match the requested window", err)
        self.assertIn("half-open", err)

    def test_a_missing_invoice_file_exits_two(self):
        repo = InMemoryRepository()
        code, _, err = self._run(
            ["usage", "reconcile", "--invoice", "/nonexistent/x.csv",
             "--tenant", "a", "--from", str(SINCE), "--to", str(UNTIL)],
            repo,
        )
        self.assertEqual(code, 2)
        self.assertIn("cannot read invoice", err)

    def test_a_negative_tolerance_exits_two(self):
        repo = InMemoryRepository()
        path = self._write(_csv(_line()))
        code, _, err = self._run(
            self._argv(path, "--tolerance-micros", "-1"), repo
        )
        self.assertEqual(code, 2)
        self.assertIn("must not be negative", err)

    def test_human_output_reports_both_direction_sections(self):
        repo = InMemoryRepository()
        _record(repo, model="ledger-only", cost=500)
        path = self._write(_csv(_line(model="invoice-only", cost="0.000700")))
        code, out, _ = self._run(self._argv(path), repo)
        self.assertEqual(code, 1)
        self.assertIn("Ledger only", out)
        self.assertIn("Invoice only", out)
        self.assertIn("matched: 0", out)


if __name__ == "__main__":
    unittest.main()
