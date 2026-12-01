"""Effective-dated price cards: validation, immutability, and resolution."""

import unittest

from lares.errors import BadRequest
from lares.repository import InMemoryRepository
from lares.usage import (
    DEFAULT_PRICE_BOOK,
    PRICE_BOOK_VERSION,
    ModelPrice,
    PriceBook,
    UsageRecorder,
    model_price_changed,
    normalize_model_price,
)

CARD = {
    "model": "deepseek-chat",
    "version": "2026-12-01",
    "currency": "usd",
    "input_per_mtok": 300_000,
    "output_per_mtok": 1_200_000,
    "cached_per_mtok": 30_000,
    "effective_at": 100.0,
}


class PriceBookEffectiveDatingTest(unittest.TestCase):
    def test_cutover_at_effective_at_is_inclusive(self):
        book = PriceBook(entries=[{**CARD, "model": "m", "version": "v2"}])
        self.assertEqual(book.lookup("m", at=99.999).price, ModelPrice())
        at_cutover = book.lookup("m", at=100.0)
        self.assertEqual(at_cutover.price.input_per_mtok, 300_000)
        self.assertEqual(at_cutover.version, "v2")

    def test_future_card_is_inactive(self):
        book = PriceBook(entries=[{**CARD, "model": "future", "version": "v9"}])
        card = book.lookup("future", at=99.0)
        self.assertEqual(card.price, ModelPrice())
        self.assertEqual(card.version, PRICE_BOOK_VERSION)

    def test_newest_winning_card_wins(self):
        book = PriceBook(
            entries=[
                {**CARD, "model": "m", "version": "v1", "effective_at": 100.0,
                 "input_per_mtok": 100_000},
                {**CARD, "model": "m", "version": "v2", "effective_at": 200.0,
                 "input_per_mtok": 200_000},
            ]
        )
        self.assertEqual(book.lookup("m", at=150.0).version, "v1")
        self.assertEqual(book.lookup("m", at=250.0).version, "v2")
        self.assertEqual(book.lookup("m", at=250.0).price.input_per_mtok, 200_000)

    def test_builtin_baseline_before_first_card(self):
        baseline = DEFAULT_PRICE_BOOK["deepseek-chat"]
        book = PriceBook(
            entries=[{**CARD, "model": "deepseek-chat", "version": "v2",
                      "effective_at": 100.0, "input_per_mtok": 999_999}]
        )
        before = book.lookup("deepseek-chat", at=0.0)
        self.assertEqual(before.version, PRICE_BOOK_VERSION)
        self.assertEqual(before.price, baseline)
        self.assertEqual(book.lookup("deepseek-chat", at=100.0).version, "v2")

    def test_winning_version_is_stamped(self):
        book = PriceBook(entries=[{**CARD, "model": "m", "version": "v2",
                                   "effective_at": 10.0}])
        version, price = book.price("m", at=10.0)
        self.assertEqual(version, "v2")
        self.assertEqual(price.input_per_mtok, 300_000)

    def test_invalid_row_messages(self):
        without = {
            field: {key: val for key, val in CARD.items() if key != field}
            for field in ("currency", "input_per_mtok", "output_per_mtok")
        }
        cases = [
            ({}, "model price requires a model"),
            ({"model": "m"}, "model price requires a version"),
            ({"model": "m", "version": "v"},
             "model price requires a currency"),
            (without["currency"], "model price requires a currency"),
            ({**CARD, "currency": ""}, "model price requires a currency"),
            (without["input_per_mtok"],
             "model price input_per_mtok must be an integer"),
            (without["output_per_mtok"],
             "model price output_per_mtok must be an integer"),
            ({**CARD, "input_per_mtok": True},
             "model price input_per_mtok must be an integer"),
            ({**CARD, "input_per_mtok": "300000"},
             "model price input_per_mtok must be an integer"),
            ({**CARD, "input_per_mtok": 3.9},
             "model price input_per_mtok must be an integer"),
            ({**CARD, "input_per_mtok": float("inf")},
             "model price input_per_mtok must be an integer"),
            ({**CARD, "currency": "US"},
             "model price currency must be a three-letter ISO code"),
            ({**CARD, "currency": "usd1"},
             "model price currency must be a three-letter ISO code"),
            ({**CARD, "input_per_mtok": -1},
             "model price input_per_mtok must not be negative"),
            ({**CARD, "output_per_mtok": -1},
             "model price output_per_mtok must not be negative"),
            ({**CARD, "effective_at": True},
             "model price effective_at must be a timestamp"),
            ({**CARD, "effective_at": "soon"},
             "model price effective_at must be a timestamp"),
            ({**CARD, "effective_at": float("inf")},
             "model price effective_at must be a non-negative timestamp"),
            ({**CARD, "effective_at": float("nan")},
             "model price effective_at must be a non-negative timestamp"),
            ({**CARD, "effective_at": -1.0},
             "model price effective_at must be a non-negative timestamp"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                with self.assertRaises(BadRequest) as caught:
                    normalize_model_price(record)
                self.assertEqual(str(caught.exception), message)

    def test_non_mapping_row_is_rejected(self):
        for record in (None, 3, ["model"]):
            with self.subTest(record=record):
                with self.assertRaises(BadRequest) as caught:
                    normalize_model_price(record)
                self.assertEqual(
                    str(caught.exception), "model price must be a mapping"
                )

    def test_effective_at_none_is_the_epoch(self):
        value = normalize_model_price({**CARD, "effective_at": None})
        self.assertEqual(value["effective_at"], 0.0)
        value = normalize_model_price({**CARD, "effective_at": 0})
        self.assertEqual(value["effective_at"], 0.0)

    def test_zero_is_a_real_rate(self):
        value = normalize_model_price(
            {**CARD, "input_per_mtok": 0, "output_per_mtok": 0,
             "cached_per_mtok": 0}
        )
        self.assertEqual(value["input_per_mtok"], 0)

    def test_published_card_is_immutable(self):
        published = normalize_model_price(CARD)
        self.assertFalse(
            model_price_changed(published, normalize_model_price(dict(CARD)))
        )
        for field, value in (
            ("input_per_mtok", 300_001),
            ("currency", "eur"),
            ("effective_at", 101.0),
        ):
            with self.subTest(field=field):
                changed = normalize_model_price({**CARD, field: value})
                self.assertTrue(model_price_changed(published, changed))


class RecorderPricingClockTest(unittest.TestCase):
    """The row a recorder writes must be priced with the clock it stamps."""

    def _record(self, clock, entries):
        repo = InMemoryRepository()
        recorder = UsageRecorder(
            repo,
            price_book=PriceBook(entries=entries),
            clock=lambda: clock,
        )
        record = recorder.record_attempt(
            provider="p", model="deepseek-chat", prompt_tokens=1_000_000
        )
        self.assertIsNotNone(record)
        return record

    def test_future_card_does_not_price_a_zero_clock_attempt(self):
        baseline = DEFAULT_PRICE_BOOK["deepseek-chat"]
        record = self._record(
            0.0,
            [{**CARD, "model": "deepseek-chat", "version": "v9",
              "effective_at": 100.0, "input_per_mtok": 999_999,
              "output_per_mtok": 999_999, "cached_per_mtok": 999_999}],
        )
        self.assertEqual(record["created_at"], 0.0)
        self.assertEqual(record["price_version"], PRICE_BOOK_VERSION)
        self.assertEqual(
            record["cost_micros"], baseline.input_per_mtok * 1_000_000 // 1_000_000
        )

    def test_effective_card_prices_and_stamps_the_same_instant(self):
        record = self._record(
            100.0,
            [{**CARD, "model": "deepseek-chat", "version": "v9",
              "effective_at": 100.0, "input_per_mtok": 999_999,
              "output_per_mtok": 999_999, "cached_per_mtok": 999_999}],
        )
        self.assertEqual(record["created_at"], 100.0)
        self.assertEqual(record["price_version"], "v9")
        self.assertEqual(record["cost_micros"], 999_999)


if __name__ == "__main__":
    unittest.main()
