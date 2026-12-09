"""P45: deterministic PII detection and per-surface redaction (#48)."""

import unittest

from lares.pii import _valid_cn_id, detect, redact

CANARIES = {
    "email": "canary@example.com",
    "phone": "+12024567890",
    "card": "4111 1111 1111 1111",
    "gov_id": "123-45-6789",
    "iban": "GB82WEST12345698765432",
}


def classes_of(text):
    return [item["pii_class"] for item in detect(text)]


class DetectorTests(unittest.TestCase):
    def test_each_class_is_detected_with_an_original_span(self):
        for pii_class, text in CANARIES.items():
            with self.subTest(pii_class=pii_class):
                haystack = "before " + text + " after"
                found = [
                    item
                    for item in detect(haystack)
                    if item["pii_class"] == pii_class
                ]
                self.assertEqual(len(found), 1, detect(haystack))
                start, end = found[0]["span"]
                self.assertEqual(haystack[start:end], text)
                self.assertGreaterEqual(found[0]["confidence"], 0.8)

    def test_luhn_and_checksums_reject_near_misses(self):
        self.assertEqual(classes_of("4111 1111 1111 1112"), [])
        self.assertEqual(classes_of("123-45-0000"), [])
        self.assertEqual(classes_of("000-12-3456"), [])
        self.assertEqual(classes_of("666-12-3456"), [])
        self.assertEqual(classes_of("900-12-3456"), [])
        invalid_cn = "110105194912310021"
        self.assertFalse(_valid_cn_id(invalid_cn))
        self.assertEqual(classes_of(invalid_cn), [])
        self.assertEqual(classes_of("GB00WEST12345698765432"), [])

    def test_full_width_digits_and_zero_width_find_the_same_value(self):
        cases = {
            "email": "ｕｓｅｒ＠ｅｘａｍｐｌｅ．ｃｏｍ",
            "phone": "１３８００１３８０００",
            "card": "４１１１１１１１１１１１１１１１",
            "gov_id": "１１０１０５１９４９１２３１００２Ｘ",
        }
        for pii_class, text in cases.items():
            with self.subTest(pii_class=pii_class):
                self.assertIn(pii_class, classes_of(text))

        obfuscated = {
            "email": "zero\u200bwidth@example.com",
            "phone": "138\u200b0013\u200b8000",
            "card": "4111\u200b1111\u200b1111\u200b1111",
            "gov_id": "1101051949\u200b1231002X",
        }
        for pii_class, text in obfuscated.items():
            with self.subTest(pii_class=pii_class):
                self.assertIn(pii_class, classes_of(text))

    def test_overlapping_card_and_cn_id_keeps_the_government_id(self):
        # An 18-digit CN id is Luhn-valid often enough that a card-first
        # detector would mislabel about one in ten of them.
        text = "11010519491231002X"
        self.assertEqual(classes_of(text), ["gov_id"])

    def test_policy_surfaces_are_versioned_and_distinct(self):
        text = "card 4111 1111 1111 1111 and mail a@example.com"
        logs, log_classes = redact(text, "logs")
        traces, trace_classes = redact(text, "traces")
        exports, export_classes = redact(text, "exports")
        self.assertEqual(log_classes, ["card", "email"])
        self.assertEqual(trace_classes, log_classes)
        self.assertEqual(export_classes, log_classes)
        self.assertNotIn(CANARIES["card"], logs)
        self.assertNotIn(CANARIES["email"], logs)
        self.assertIn("[redacted:card]", logs)
        # Traces keep the last four characters of each span.
        self.assertIn("[redacted:card:1111]", traces)
        self.assertIn("[redacted:email:.com]", traces)
        self.assertNotIn(CANARIES["card"], traces)
        # Exports keep the value and report the classes for consent handling.
        self.assertEqual(exports, text)
        with self.assertRaises(ValueError):
            redact(text, "no-such-surface")


if __name__ == "__main__":
    unittest.main(verbosity=2)


# Thirteen-digit epoch-millisecond values that satisfy Luhn. A detector keyed
# on Luhn alone reports every one of them as a payment card, so a log line
# loses its timestamp (review F1 on #562).
LUHN_VALID_EPOCH_MS = (
    "1672542000000",
    "1672552800000",
    "1686787200000",
    "1709845200000",
    "1732082400000",
    "1738605600000",
    "1757376000000",
)


class CardFalsePositiveTests(unittest.TestCase):
    """F1: a digit run is a card only when its issuer prefix says so."""

    def test_an_epoch_millisecond_value_is_not_a_card(self):
        for value in LUHN_VALID_EPOCH_MS:
            with self.subTest(value=value):
                self.assertEqual(classes_of("at=%s" % value), [], value)

    def test_a_real_log_line_keeps_its_timestamp(self):
        line = "event=proactive_decision at=1732082400000 user=u1 latency_ms=12"
        self.assertEqual(detect(line), [])
        self.assertEqual(redact(line, "logs")[0], line)

    def test_a_thirteen_digit_visa_is_still_a_card(self):
        # The issuer prefix is the discriminator, not the length: 13-digit
        # Visa numbers are real cards and must keep working.
        found = detect("card 4111111111119")
        self.assertEqual([item["pii_class"] for item in found], ["card"])
        self.assertEqual(found[0]["span"], (5, 18))

    def test_an_issuer_prefixed_non_luhn_run_is_not_a_card(self):
        self.assertEqual(classes_of("4111 1111 1111 1112"), [])


class WrittenFormTests(unittest.TestCase):
    """F2/F3: the printed forms of the same value are the same class."""

    def test_a_grouped_iban_is_detected_with_its_spaces(self):
        text = "IBAN: GB82 WEST 1234 5698 7654 32"
        found = detect(text)
        self.assertEqual([item["pii_class"] for item in found], ["iban"])
        start, end = found[0]["span"]
        self.assertEqual(text[start:end], "GB82 WEST 1234 5698 7654 32")
        redacted, classes = redact(text, "logs")
        self.assertNotIn("GB82", redacted)
        self.assertEqual(classes, ["iban"])

    def test_a_lowercase_iban_is_detected(self):
        self.assertEqual(
            classes_of("iban gb82 west 1234 5698 7654 32"), ["iban"]
        )
        self.assertEqual(classes_of("iban gb82west12345698765432"), ["iban"])

    def test_a_spaced_cjk_phone_is_a_phone(self):
        self.assertEqual(classes_of("call 138 0013 8000"), ["phone"])

    def test_a_spaced_ssn_is_a_government_id(self):
        self.assertEqual(classes_of("ssn 123 45 6789"), ["gov_id"])

    def test_an_obfuscated_span_maps_back_to_the_original_string(self):
        # NFKC expands the ligature; ``redact`` slices the original string at
        # this span, so the span has to name the original characters.
        text = "mail u\ufb01x@example.com"
        found = detect(text)
        self.assertEqual([item["pii_class"] for item in found], ["email"])
        start, end = found[0]["span"]
        self.assertEqual(text[start:end], "u\ufb01x@example.com")
