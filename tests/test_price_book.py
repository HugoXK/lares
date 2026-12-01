"""Effective-dated price cards: validation, immutability, and resolution."""

import unittest

from lares.errors import BadRequest
from lares.usage import (
    DEFAULT_PRICE_BOOK,
    PRICE_BOOK_VERSION,
    ModelPrice,
    PriceBook,
    model_price_changed,
    normalize_model_price,
)

CARD = {
    "model": "deepseek-chat",
    "version": "2026-12-01",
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
        cases = [
            ({}, "model price requires model and version"),
            ({"model": "m"}, "model price requires model and version"),
            ({**CARD, "currency": "US"},
             "model price currency must be a three-letter ISO code"),
            ({**CARD, "currency": "usd1"},
             "model price currency must be a three-letter ISO code"),
            ({**CARD, "input_per_mtok": -1},
             "model price input_per_mtok must not be negative"),
            ({**CARD, "output_per_mtok": "x"},
             "model price output_per_mtok must be an integer"),
            ({**CARD, "effective_at": "soon"},
             "model price effective_at must be a timestamp"),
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


if __name__ == "__main__":
    unittest.main()
