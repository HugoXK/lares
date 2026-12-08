"""P45: deterministic PII detection and per-surface redaction (#48)."""

import io
import json
import logging
import os
import tempfile
import unittest
from unittest import mock

from lares.cli import main
from lares.observability import JsonFormatter, log_event
from lares.pii import (
    _valid_cn_id,
    detect,
    evaluate_corpora,
    redact,
    scan_lines,
    scan_records,
)
from lares.repository import InMemoryRepository, SqliteRepository
from lares.tracing import TraceCollector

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


class TraceRedactionTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
