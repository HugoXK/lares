"""P45: deterministic PII detection and per-surface redaction (#48)."""

import io
import json
import logging
import os
import tempfile
import unittest
from unittest import mock

from lares.cli import main
from lares.errors import BadRequest
from lares.observability import JsonFormatter, PlainFormatter, log_event
from lares.pii import (
    _valid_cn_id,
    _valid_iban,
    detect,
    evaluate_corpora,
    redact,
    scan_lines,
    scan_records,
)
from lares.repository import InMemoryRepository, SqliteRepository
from lares.tracing import TraceCollector
from lares.usage_report import parse_window

HERE = os.path.dirname(os.path.abspath(__file__))
POSITIVE = os.path.join(HERE, "fixtures", "pii_positive.jsonl")
BENIGN = os.path.join(HERE, "fixtures", "pii_benign.jsonl")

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

    def test_committed_corpora_meet_recall_and_false_positive_floors(self):
        report = evaluate_corpora(POSITIVE, BENIGN)
        self.assertTrue(report["recall_ok"], report["recall"])
        self.assertTrue(report["fpr_ok"], report)
        for pii_class, value in report["recall"].items():
            self.assertGreaterEqual(value, 0.95, pii_class)
        self.assertLess(report["fpr"], 0.02)
        self.assertGreater(report["benign"], 0)


class LogRedactionTests(unittest.TestCase):
    def _logger(self, stream):
        logger = logging.getLogger("lares.test.pii")
        logger.handlers[:] = []
        logger.propagate = False
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        return logger

    def test_formatter_redacts_the_message_fields_and_exception(self):
        stream = io.StringIO()
        logger = self._logger(stream)
        log_event(
            logger,
            "mail " + CANARIES["email"] + " card " + CANARIES["card"],
            nested={"phone": CANARIES["phone"], "rows": [CANARIES["gov_id"]]},
        )
        try:
            raise RuntimeError("leaked " + CANARIES["iban"])
        except RuntimeError:
            logger.exception("failed for %s", CANARIES["email"])
        raw = stream.getvalue()
        for value in CANARIES.values():
            self.assertNotIn(value, raw)
        self.assertIn("[redacted:email]", raw)
        self.assertIn("[redacted:card]", raw)

    def test_every_log_event_is_covered_without_touching_the_call_site(self):
        stream = io.StringIO()
        logger = self._logger(stream)
        for value in CANARIES.values():
            log_event(logger, "value %s", contact=value)
        raw = stream.getvalue()
        for value in CANARIES.values():
            self.assertNotIn(value, raw)


class PlainLogRedactionTests(unittest.TestCase):
    """F1 (CR at 9701b989): LARES_LOG_JSON=false is a supported surface."""

    def _logger(self, stream):
        logger = logging.getLogger("lares.test.pii.plain")
        logger.handlers[:] = []
        logger.propagate = False
        handler = logging.StreamHandler(stream)
        handler.setFormatter(
            PlainFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        return logger

    def test_the_plain_formatter_redacts_every_class(self):
        stream = io.StringIO()
        logger = self._logger(stream)
        # One value per line: the classes are independent here, and a phone
        # printed directly before a spaced card is a separate ordering question
        # in pii.json that this slice does not change.
        for value in CANARIES.values():
            log_event(logger, "value " + value)
        try:
            raise RuntimeError("leaked " + CANARIES["iban"])
        except RuntimeError:
            logger.exception("failed")
        raw = stream.getvalue()
        for value in CANARIES.values():
            self.assertNotIn(value, raw)
        for token in (
            "[redacted:email]",
            "[redacted:phone]",
            "[redacted:card]",
            "[redacted:gov_id]",
            "[redacted:iban]",
        ):
            self.assertIn(token, raw)


class TraceRedactionTests(unittest.TestCase):
    def test_an_identifier_key_still_keeps_the_documented_tail(self):
        # F2: ``*_id`` keys take the identifier path, which skipped the policy,
        # so the natural spellings of card/gov/IBAN attributes stored raw while
        # the docs promised a tail. Opaque handles must still survive.
        collector = TraceCollector(
            InMemoryRepository(),
            turn_id="conv_1:0",
            trace_id="a" * 32,
            tenant_id="default",
            user_id="u1",
            conversation_id="conv_1",
        )
        with collector.span(
            "chat.turn",
            {
                "gov_id": CANARIES["gov_id"],
                "card_id": CANARIES["card"],
                "iban_id": CANARIES["iban"],
                "conversation_id": "conv_423730561100",
            },
        ):
            pass
        raw = json.dumps(collector.finish())
        for value in (
            CANARIES["gov_id"],
            CANARIES["card"],
            CANARIES["iban"],
        ):
            self.assertNotIn(value, raw)
        self.assertIn("[redacted:card:1111]", raw)
        self.assertIn("conv_423730561100", raw)

    def test_span_attributes_never_store_the_canaries(self):
        collector = TraceCollector(
            InMemoryRepository(),
            turn_id="conv_1:0",
            trace_id="a" * 32,
            tenant_id="default",
            user_id="u1",
            conversation_id="conv_1",
        )
        with collector.span("chat.turn", {"note": " ".join(CANARIES.values())}):
            collector.set({"contact": CANARIES["email"]})
        record = collector.finish()
        raw = json.dumps(record)
        for value in CANARIES.values():
            self.assertNotIn(value, raw)
        self.assertIn("[redacted:iban:5432]", raw)


class AuditCliTests(unittest.TestCase):
    def _run(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", stdout), mock.patch("sys.stderr", stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_scanner_returns_counts_never_the_match(self):
        report = scan_lines([json.dumps({"message": CANARIES["email"]})])
        self.assertEqual(report["total"], 1)
        self.assertEqual(report["residual"], {"email": 1})
        self.assertNotIn(CANARIES["email"], json.dumps(report))
        self.assertEqual(scan_records([{"clean": "nothing here"}])["total"], 0)

    def test_logs_scan_reports_zero_for_redacted_canaries(self):
        stream = io.StringIO()
        logger = logging.getLogger("lares.test.pii.cli")
        logger.handlers[:] = []
        logger.propagate = False
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        for value in CANARIES.values():
            log_event(logger, "value %s", contact=value)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.log")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(stream.getvalue())
            code, out, err = self._run(
                ["audit", "pii", "--surface", "logs", "--input", path, "--json"]
            )
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report["surface"], "logs")
        self.assertEqual(report["total"], 0)
        self.assertEqual(report["residual"], {})
        self.assertGreater(report["records"], 0)

    def test_scan_records_applies_since_to_iso_and_created_at(self):
        rows = [
            {"ts": "2026-12-01T00:00:00Z", "message": CANARIES["email"]},
            {"ts": "2026-12-02T00:00:00Z", "message": "clean"},
            {"created_at": "2026-12-03T00:00:00+00:00", "message": CANARIES["email"]},
            {"created_at": "2026-12-01T12:00:00", "message": CANARIES["email"]},
        ]
        report = scan_records(rows, since=parse_window("2026-12-02"))
        self.assertEqual(report["records"], 2)
        self.assertEqual(report["total"], 1)
        self.assertEqual(report["residual"], {"email": 1})

    def test_scan_records_skips_undated_plain_lines_with_since(self):
        report = scan_lines(
            [
                "2026-12-01 00:00:00 INFO raw " + CANARIES["email"],
                json.dumps({"message": CANARIES["email"]}),
            ],
            since=parse_window("2026-12-02"),
        )
        self.assertEqual(report, {"records": 0, "total": 0, "residual": {}})

    def test_scan_records_rejects_a_malformed_timestamp_with_since(self):
        with self.assertRaises(BadRequest):
            scan_records(
                [{"ts": "not-a-time", "message": CANARIES["email"]}],
                since=parse_window("2026-12-02"),
            )

    def test_logs_scan_applies_since_to_iso_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "iso.log")
            rows = [
                {"ts": "2026-12-01T00:00:00Z", "message": CANARIES["email"]},
                {"ts": "2026-12-02T00:00:00Z", "message": "clean"},
                {"created_at": "2026-12-03T00:00:00Z", "message": CANARIES["email"]},
            ]
            with open(path, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            code, out, err = self._run(
                [
                    "audit", "pii", "--surface", "logs", "--input", path,
                    "--since", "2026-12-02", "--json",
                ]
            )
        self.assertEqual(code, 1, err)
        report = json.loads(out)
        self.assertEqual(report["records"], 2)
        self.assertEqual(report["total"], 1)
        self.assertEqual(report["residual"], {"email": 1})

    def test_logs_scan_rejects_trace_only_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logs.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"message": "clean"}) + "\n")
            code, out, err = self._run(
                [
                    "audit", "pii", "--surface", "logs", "--input", path,
                    "--limit", "1",
                ]
            )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("--limit is only valid with --surface traces", err)

    def test_traces_scan_rejects_logs_only_input(self):
        code, out, err = self._run(
            ["audit", "pii", "--surface", "traces", "--input", "x.jsonl"]
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("--input is only valid with --surface logs", err)

    def test_logs_scan_is_nonzero_when_a_raw_value_remains(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.log")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"message": "raw " + CANARIES["email"]}) + "\n"
                )
            code, out, err = self._run(
                ["audit", "pii", "--surface", "logs", "--input", path]
            )
        self.assertEqual(code, 1, err)
        self.assertIn("1 residual", out)
        self.assertIn("email 1", out)

    def test_corpus_scan_prints_recall_and_fpr(self):
        code, out, err = self._run(
            [
                "audit",
                "pii",
                "--corpus",
                "--positive",
                POSITIVE,
                "--benign",
                BENIGN,
                "--json",
            ]
        )
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertTrue(report["recall_ok"])
        self.assertTrue(report["fpr_ok"])
        self.assertEqual(report["false_positives"], 0)
        self.assertEqual(
            set(report["recall"]),
            {"email", "phone", "card", "gov_id", "iban"},
        )

        code, out, _ = self._run(
            ["audit", "pii", "--corpus", "--positive", POSITIVE, "--benign", BENIGN]
        )
        self.assertEqual(code, 0)
        self.assertIn("recall email", out)
        self.assertIn("fpr", out)

    def test_traces_scan_reads_stored_turn_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repository = SqliteRepository(path)
            collector = TraceCollector(
                repository,
                turn_id="conv_1:0",
                trace_id="b" * 32,
                tenant_id="default",
                user_id="u1",
                conversation_id="conv_1",
            )
            with collector.span("chat.turn", {"note": CANARIES["email"]}):
                pass
            collector.finish()
            repository.close()

            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            with mock.patch.dict(os.environ, env):
                code, out, err = self._run(
                    ["audit", "pii", "--surface", "traces", "--json"]
                )
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report["surface"], "traces")
        self.assertEqual(report["total"], 0)
        self.assertEqual(report["residual"], {})

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repository = SqliteRepository(path)
            collector = TraceCollector(
                repository,
                turn_id="conv_1:0",
                trace_id="c" * 32,
                tenant_id="default",
                user_id="u1",
                conversation_id="conv_1",
            )
            with collector.span("chat.turn", {"note": "clean"}):
                pass
            collector.finish()
            repository.close()
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            with mock.patch.dict(os.environ, env):
                code, out, err = self._run(
                    ["audit", "pii", "--surface", "traces", "--limit", "0",
                     "--json"]
                )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["records"], 0)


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


class GroupedIbanTailTests(unittest.TestCase):
    """N1 (#48): a word printed after a full final group is not the value."""

    def test_a_short_word_after_a_full_group_is_not_swallowed(self):
        # The grouped pattern allows a 1-3 character tail so that an IBAN whose
        # length is not a multiple of four (NL, 18 characters) is still caught.
        # A full final group plus a following word matched that tail instead,
        # the mod-97 check then failed on the longer span, and the scanner
        # never retried the shorter one: the IBAN was not detected at all.
        text = "x BE68 5390 0754 7034 EUR"
        found = detect(text)
        self.assertEqual([item["pii_class"] for item in found], ["iban"])
        start, end = found[0]["span"]
        self.assertEqual(text[start:end], "BE68 5390 0754 7034")

    def test_the_swallowed_word_survives_a_log_redaction(self):
        redacted, classes = redact("pay BE68 5390 0754 7034 EUR now", "logs")
        self.assertEqual(classes, ["iban"])
        self.assertIn("EUR now", redacted)
        self.assertNotIn("BE68", redacted)

    def test_a_second_grouped_iban_inside_the_greedy_match_is_scanned(self):
        # Two adjacent values: the greedy match runs across both, the first
        # validates, and the scan used to resume at the end of that match, so
        # the second IBAN was never tried and was exported raw (#48, CR at
        # 9701b989). Resuming at the end of the accepted value fixes it.
        text = "BE68 5390 0754 7034 NL91 ABNA 0417 1643 00"
        found = detect(text)
        self.assertEqual([item["pii_class"] for item in found], ["iban", "iban"])
        self.assertEqual(
            [text[start:end] for start, end in (item["span"] for item in found)],
            ["BE68 5390 0754 7034", "NL91 ABNA 0417 1643 00"],
        )
        redacted, classes = redact(text, "logs")
        self.assertEqual(classes, ["iban"])
        self.assertEqual(redacted, "[redacted:iban] [redacted:iban]")

    def test_a_short_final_group_is_still_part_of_the_value(self):
        # NL 18 characters print as four full groups and a two-character tail;
        # shrinking a failed candidate must not drop a real tail.
        text = "iban NL91 ABNA 0417 1643 00"
        found = detect(text)
        self.assertEqual([item["pii_class"] for item in found], ["iban"])
        start, end = found[0]["span"]
        self.assertEqual(text[start:end], "NL91 ABNA 0417 1643 00")


class PersonaVersionIdIbanTests(unittest.TestCase):
    """#846: a pv_ persona version id is not an IBAN, even when mod-97 passes."""

    def test_a_persona_version_id_suffix_passing_mod97_is_not_an_iban(self):
        # The suffix is 16 hex that passes mod-97; the "fd" prefix is not an
        # IBAN country, so detect/redact must leave the opaque id untouched.
        value = "pv_fd23832ac8994b83"
        self.assertEqual(detect(value), [])
        self.assertEqual(redact(value, "traces"), (value, []))
        self.assertEqual(redact(value, "logs"), (value, []))

    def test_a_be_shaped_persona_version_id_is_not_an_iban(self):
        # BE is a real IBAN country and 16 is its standard length, so the
        # suffix itself satisfies both the country and length checks. The
        # internal pv_ shape is what keeps it an id rather than an IBAN.
        self.assertTrue(_valid_iban("BE00000000000002"))
        value = "pv_be00000000000002"
        self.assertEqual(detect(value), [])
        self.assertEqual(redact(value, "traces"), (value, []))
        # The same suffix without the pv_ prefix is still a real IBAN.
        self.assertEqual(classes_of("BE00000000000002"), ["iban"])

    def test_an_iban_needs_a_known_country_and_its_standard_length(self):
        self.assertFalse(_valid_iban("fd23832ac8994b83"))
        # Mod-97 passes, but DE IBANs are 22 characters, not 16.
        self.assertFalse(_valid_iban("DE00000000000066"))
        for value in (
            "GB82WEST12345698765432",
            "DE89370400440532013000",
            "FR1420041010050500013M02606",
            "NL91ABNA0417164300",
        ):
            with self.subTest(value=value):
                self.assertTrue(_valid_iban(value))

    def test_real_ibans_remain_redacted_after_the_tightening(self):
        for value in (
            CANARIES["iban"],
            "DE89370400440532013000",
            "FR1420041010050500013M02606",
            "NL91 ABNA 0417 1643 00",
        ):
            with self.subTest(value=value):
                redacted, classes = redact(value, "logs")
                self.assertEqual(classes, ["iban"])
                self.assertEqual(redacted, "[redacted:iban]")
