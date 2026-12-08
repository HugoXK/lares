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
