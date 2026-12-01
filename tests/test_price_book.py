"""Effective-dated price cards: resolution, row validation, immutability.

A price change must not rewrite history: a ledger row keeps the version of the
card that priced it, so this module pins the instant each card wins, the
built-in baseline it falls back to, and the fixed message every malformed row
produces.
"""

import unittest

from lares.errors import BadRequest
from lares.repository import InMemoryRepository
from lares.usage import (
    DEFAULT_PRICE_BOOK,
    PRICE_BOOK_VERSION,
    ModelPrice,
    PriceBook,
    PriceEntry,
    UsageRecorder,
    model_price_changed,
    normalize_model_price,
)

DAY = 86_400.0
# 2026-01-01T00:00:00Z, an arbitrary cutover used by the dated cards below.
CUTOVER = 1_767_225_600.0


def card(**overrides):
    record = {
        "model": "deepseek-chat",
        "version": "2026-01-01",
        "currency": "usd",
        "input_per_mtok": 300_000,
        "output_per_mtok": 1_200_000,
        "cached_per_mtok": 30_000,
        "effective_at": CUTOVER,
    }
    record.update(overrides)
    return record


class PriceEntryTest(unittest.TestCase):
    def test_entry_defaults_are_epoch_and_usd(self):
        entry = PriceEntry(model="m", version="v", price=ModelPrice(1, 2, 3))
        self.assertEqual(entry.currency, "usd")
        self.assertEqual(entry.effective_at, 0.0)


class NormalizeModelPriceTest(unittest.TestCase):
    def test_row_is_normalized_to_micros_and_lowercase_currency(self):
        value = normalize_model_price(card(currency="EUR", effective_at="100"))
        self.assertEqual(value["currency"], "eur")
        self.assertEqual(value["effective_at"], 100.0)
        self.assertEqual(value["input_per_mtok"], 300_000)
        self.assertIsInstance(value["input_per_mtok"], int)

    def test_invalid_row_messages(self):
        cases = [
            (card(model="  "), "model price requires a model"),
            (card(version=""), "model price requires a version"),
            (card(currency="euro"), "model price currency must be a three-letter ISO code"),
            (card(input_per_mtok=-1), "model price input_per_mtok must not be negative"),
            (card(output_per_mtok="cheap"), "model price output_per_mtok must be an integer"),
            (card(cached_per_mtok=True), "model price cached_per_mtok must be an integer"),
            (card(effective_at="later"), "model price effective_at must be a timestamp"),
            (
                card(effective_at=float("nan")),
                "model price effective_at must be a non-negative timestamp",
            ),
            (
                card(effective_at=-1.0),
                "model price effective_at must be a non-negative timestamp",
            ),
        ]
        for record, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(BadRequest) as raised:
                    normalize_model_price(record)
                self.assertEqual(str(raised.exception), message)

    def test_malformed_row_never_yields_a_zero_priced_model(self):
        with self.assertRaises(BadRequest):
            PriceBook(entries=[card(input_per_mtok="nope")])


class ImmutabilityTest(unittest.TestCase):
    def test_published_card_is_immutable(self):
        existing = normalize_model_price(card())
        self.assertFalse(model_price_changed(existing, dict(existing)))
        for field, value in (
            ("input_per_mtok", 1),
            ("currency", "eur"),
            ("effective_at", 0.0),
        ):
            changed = dict(existing)
            changed[field] = value
            with self.subTest(field=field):
                self.assertTrue(model_price_changed(existing, changed))


class BackCompatTest(unittest.TestCase):
    def test_default_book_keeps_the_flat_table_behaviour(self):
        book = PriceBook()
        self.assertEqual(book.version, PRICE_BOOK_VERSION)
        for name, price in DEFAULT_PRICE_BOOK.items():
            with self.subTest(model=name):
                self.assertEqual(book.price(name), (PRICE_BOOK_VERSION, price))
                self.assertEqual(book.label(name), name)

    def test_routed_name_and_unknown_model_still_resolve(self):
        book = PriceBook()
        self.assertEqual(book.label("deepseek/deepseek-chat"), "deepseek-chat")
        version, price = book.price("deepseek/deepseek-chat", at=CUTOVER)
        self.assertEqual((version, price), (PRICE_BOOK_VERSION, DEFAULT_PRICE_BOOK["deepseek-chat"]))
        self.assertEqual(book.label("brand-new-model"), "*")
        self.assertEqual(book.price("brand-new-model")[1], ModelPrice())

    def test_built_in_cards_are_effective_from_the_epoch(self):
        book = PriceBook()
        entry = book.lookup("deepseek-chat", at=0.0)
        self.assertEqual(entry.version, PRICE_BOOK_VERSION)
        self.assertEqual(entry.effective_at, 0.0)


class EffectiveDatingTest(unittest.TestCase):
    def test_cutover_at_effective_at_is_inclusive(self):
        book = PriceBook(entries=[card()])
        before = book.lookup("deepseek-chat", at=CUTOVER - 1)
        at = book.lookup("deepseek-chat", at=CUTOVER)
        self.assertEqual(before.version, PRICE_BOOK_VERSION)
        self.assertEqual(at.version, "2026-01-01")
        self.assertEqual(at.price.input_per_mtok, 300_000)

    def test_future_card_is_inactive(self):
        future = CUTOVER + 30 * DAY
        book = PriceBook(entries=[card(effective_at=future)])
        now = book.lookup("deepseek-chat", at=future - 1)
        self.assertEqual(now.version, PRICE_BOOK_VERSION)
        self.assertEqual(now.price, DEFAULT_PRICE_BOOK["deepseek-chat"])
        self.assertEqual(book.lookup("deepseek-chat", at=future).version, "2026-01-01")

    def test_newest_winning_card_wins(self):
        book = PriceBook(
            entries=[
                card(version="v1", input_per_mtok=100),
                card(version="v2", input_per_mtok=200),
                card(version="v3", input_per_mtok=300, effective_at=CUTOVER + DAY),
            ]
        )
        self.assertEqual(book.lookup("deepseek-chat", at=CUTOVER).version, "v2")
        self.assertEqual(book.lookup("deepseek-chat", at=CUTOVER + DAY).version, "v3")
        self.assertEqual(
            book.lookup("deepseek-chat", at=CUTOVER + 10 * DAY).price.input_per_mtok, 300
        )

    def test_builtin_baseline_before_first_card(self):
        book = PriceBook(entries=[card(effective_at=CUTOVER + DAY)])
        baseline = book.lookup("deepseek-chat", at=CUTOVER)
        self.assertEqual(baseline.version, PRICE_BOOK_VERSION)
        self.assertEqual(baseline.price.input_per_mtok, 270_000)
        self.assertEqual(baseline.effective_at, 0.0)

    def test_future_only_model_is_zero_priced_not_early_billed(self):
        book = PriceBook(entries=[card(effective_at=CUTOVER + DAY)])
        entry = book.lookup("reference", at=CUTOVER)
        self.assertEqual(entry.price, ModelPrice())

    def test_currency_follows_the_winning_card(self):
        book = PriceBook(entries=[card(currency="eur")])
        self.assertEqual(book.currency("deepseek-chat", at=CUTOVER - 1), "usd")
        self.assertEqual(book.currency("deepseek-chat", at=CUTOVER), "eur")

    def test_winning_version_is_stamped(self):
        repository = InMemoryRepository()
        book = PriceBook(entries=[card(effective_at=CUTOVER)])
        recorder = UsageRecorder(repository, price_book=book, clock=lambda: CUTOVER)
        row = recorder.record_attempt(
            provider="deepseek", model="deepseek-chat", prompt_tokens=1_000_000
        )
        self.assertEqual(row["price_version"], "2026-01-01")
        self.assertEqual(row["created_at"], CUTOVER)
        self.assertEqual(row["cost_micros"], 300_000)

    def test_baseline_version_is_stamped_before_the_cutover(self):
        repository = InMemoryRepository()
        book = PriceBook(entries=[card(effective_at=CUTOVER)])
        recorder = UsageRecorder(
            repository, price_book=book, clock=lambda: CUTOVER - 1
        )
        row = recorder.record_attempt(
            provider="deepseek", model="deepseek-chat", prompt_tokens=1_000_000
        )
        self.assertEqual(row["price_version"], PRICE_BOOK_VERSION)
        self.assertEqual(row["cost_micros"], 270_000)


if __name__ == "__main__":
    unittest.main()
