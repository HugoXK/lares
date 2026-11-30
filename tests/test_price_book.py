import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from lares.cli import main
from lares.errors import BadRequest
from lares.repository import InMemoryRepository, SqliteRepository
from lares.usage import (
    PRICE_BOOK_VERSION,
    ModelPrice,
    PriceBook,
    UsageRecorder,
    normalize_model_price,
)


def _card(**overrides):
    value = {
        "model": "deepseek-chat",
        "version": "v2",
        "input_per_mtok": 300_000,
        "output_per_mtok": 1_200_000,
        "cached_per_mtok": 30_000,
        "currency": "eur",
        "effective_at": 1_000.0,
    }
    value.update(overrides)
    return value


class EffectivePriceBookTests(unittest.TestCase):
    def test_built_in_book_is_unchanged_without_rows(self):
        version, price = PriceBook().price("deepseek-chat")
        self.assertEqual(version, PRICE_BOOK_VERSION)
        self.assertEqual(price, ModelPrice(270_000, 1_100_000, 27_000))
        self.assertEqual(PriceBook().currency("deepseek-chat"), "usd")

    def test_effective_date_selects_the_card_in_force(self):
        book = PriceBook(entries=[_card()])
        _, before = book.price("deepseek-chat", at=999.0)
        self.assertEqual(before.input_per_mtok, 270_000)
        self.assertEqual(book.currency("deepseek-chat", at=999.0), "usd")

        version, during = book.price("deepseek-chat", at=1_000.0)
        self.assertEqual(version, "v2")
        self.assertEqual(during.input_per_mtok, 300_000)
        self.assertEqual(book.currency("deepseek-chat", at=5_000.0), "eur")

    def test_later_card_wins_and_ties_break_on_version(self):
        book = PriceBook(
            entries=[
                _card(version="v2", effective_at=1_000.0),
                _card(version="v3", effective_at=2_000.0, input_per_mtok=400_000),
                _card(version="v3b", effective_at=2_000.0, input_per_mtok=450_000),
            ]
        )
        version, price = book.price("deepseek-chat", at=2_500.0)
        self.assertEqual(version, "v3b")
        self.assertEqual(price.input_per_mtok, 450_000)

    def test_a_future_only_card_is_not_applied_early(self):
        book = PriceBook(
            prices={},
            entries=[
                _card(model="future-model", effective_at=9_000.0),
                _card(model="*", version="wild", effective_at=9_000.0),
            ],
        )
        version, price = book.price("future-model", at=1_000.0)
        self.assertEqual(price, ModelPrice(0, 0, 0))
        self.assertEqual(version, PRICE_BOOK_VERSION)

    def test_routed_names_keep_the_tail_lookup(self):
        book = PriceBook(entries=[_card()])
        version, price = book.price("deepseek/deepseek-chat", at=1_500.0)
        self.assertEqual(version, "v2")
        self.assertEqual(price.cached_per_mtok, 30_000)

    def test_a_database_row_replaces_the_same_built_in_card(self):
        book = PriceBook(
            entries=[
                _card(
                    version=PRICE_BOOK_VERSION,
                    effective_at=0.0,
                    input_per_mtok=999,
                    currency="usd",
                )
            ]
        )
        version, price = book.price("deepseek-chat", at=0.0)
        self.assertEqual(version, PRICE_BOOK_VERSION)
        self.assertEqual(price.input_per_mtok, 999)

    def test_unknown_models_stay_zero_priced_and_labelled(self):
        book = PriceBook(entries=[_card()])
        version, price = book.price("local/unknown", at=1_500.0)
        self.assertEqual(price, ModelPrice(0, 0, 0))
        self.assertEqual(version, PRICE_BOOK_VERSION)
        self.assertEqual(book.label("local/unknown"), "*")


class NormalizePriceTests(unittest.TestCase):
    def test_defaults_currency_and_effective_instant(self):
        value = normalize_model_price(
            {
                "model": "m",
                "version": "v1",
                "input_per_mtok": 1,
                "output_per_mtok": 2,
            }
        )
        self.assertEqual(value["currency"], "usd")
        self.assertEqual(value["effective_at"], 0.0)
        self.assertEqual(value["cached_per_mtok"], 0)

    def test_rejects_malformed_cards(self):
        good = _card()
        for broken in (
            {**good, "model": ""},
            {**good, "version": " "},
            {**good, "input_per_mtok": "lots"},
            {**good, "input_per_mtok": -5},
            {**good, "currency": "euros"},
            {**good, "currency": "EU"},
            {**good, "effective_at": "soon"},
            {**good, "effective_at": -1},
            {**good, "effective_at": float("nan")},
        ):
            with self.subTest(broken=broken):
                with self.assertRaises(BadRequest):
                    normalize_model_price(broken)


class RecorderPriceBookTests(unittest.TestCase):
    def test_recorder_stamps_the_card_in_force(self):
        repo = InMemoryRepository()
        repo.upsert_model_price(_card(effective_at=0.0, currency="gbp"))
        books = {
            0.0: PriceBook(entries=repo.list_model_prices()),
        }
        first = UsageRecorder(repo, price_book=books[0.0], clock=lambda: 0.0)
        row = first.record_attempt(
            provider="p", model="deepseek-chat", prompt_tokens=1_000_000
        )
        self.assertEqual(row["currency"], "gbp")
        self.assertEqual(row["price_version"], "v2")
        self.assertEqual(row["cost_micros"], 300_000)


class PriceCliTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch("lares.factory.build_repository", return_value=self.repo):
            with redirect_stdout(out), redirect_stderr(err):
                code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_set_then_list_round_trips(self):
        code, out, err = self._run(
            [
                "usage", "price", "set",
                "--model", "deepseek-chat",
                "--version", "v2",
                "--input-per-mtok", "300000",
                "--output-per-mtok", "1200000",
                "--cached-per-mtok", "30000",
                "--currency", "eur",
                "--effective-at", "2026-01-01",
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("saved deepseek-chat version v2", out)
        self.assertIn("restart long-running replicas", err)

        code, out, _ = self._run(["usage", "price", "list", "--json"])
        self.assertEqual(code, 0)
        rows = json.loads(out)
        self.assertEqual(rows[0]["currency"], "eur")
        self.assertEqual(rows[0]["input_per_mtok"], 300_000)

    def test_list_human_output_without_rows(self):
        code, out, _ = self._run(["usage", "price", "list"])
        self.assertEqual(code, 0)
        self.assertIn("input/Mtok", out)
        self.assertIn("built-in defaults", out)

    def test_invalid_currency_is_a_clean_error(self):
        code, _, err = self._run(
            [
                "usage", "price", "set",
                "--model", "m",
                "--version", "v1",
                "--input-per-mtok", "1",
                "--output-per-mtok", "1",
                "--currency", "US",
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("ISO code", err)

    def test_an_existing_version_cannot_change_meaning(self):
        argv = [
            "usage", "price", "set",
            "--model", "m",
            "--version", "v1",
            "--input-per-mtok", "1",
            "--output-per-mtok", "1",
        ]
        self.assertEqual(self._run(argv)[0], 0)
        argv[argv.index("--input-per-mtok") + 1] = "2"
        code, _, err = self._run(argv)
        self.assertEqual(code, 2)
        self.assertIn("publish a new version", err)

    def test_invalid_effective_date_is_a_clean_error(self):
        code, _, err = self._run(
            [
                "usage", "price", "set",
                "--model", "m",
                "--version", "v1",
                "--input-per-mtok", "1",
                "--output-per-mtok", "1",
                "--effective-at", "not-a-date",
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("invalid", err)


class LegacySqliteUpgradeTests(unittest.TestCase):
    def test_an_existing_usage_table_gains_currency(self):
        import sqlite3

        from lares.repository import USAGE_SCHEMA

        legacy_schema = USAGE_SCHEMA.replace(
            "    currency TEXT NOT NULL DEFAULT 'usd',\n", ""
        )
        self.assertNotIn("currency TEXT", legacy_schema)
        with tempfile.TemporaryDirectory() as directory:
            path = directory + "/legacy.db"
            connection = sqlite3.connect(path)
            connection.executescript(legacy_schema)
            connection.commit()
            connection.close()

            repo = SqliteRepository(path)
            try:
                columns = {
                    row["name"]
                    for row in repo._connection.execute(
                        "PRAGMA table_info(usage_records)"
                    ).fetchall()
                }
                self.assertIn("currency", columns)
                row = repo.append_usage_record(
                    {
                        "tenant_id": "a",
                        "provider": "p",
                        "model": "m",
                        "price_version": "v1",
                        "currency": "jpy",
                        "created_at": 1.0,
                    }
                )
                self.assertEqual(row["currency"], "jpy")
            finally:
                repo.close()


if __name__ == "__main__":
    unittest.main()
