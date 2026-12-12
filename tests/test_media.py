"""P43 (#46): the media scanner port, quarantine policy and state machine."""

import math
import unittest

from lares.media import (
    APPROVED,
    QUARANTINED,
    REJECTED,
    UNKNOWN,
    DenyUnknownScanner,
    MediaPolicy,
    MediaRefused,
    MediaScanner,
    can_serve,
    content_digest,
    normalize_scan,
    retention_deadline,
    scan_asset,
    state_after_review,
    state_after_scan,
)


class ScannerPortTests(unittest.TestCase):
    def test_the_default_scanner_never_approves(self):
        scanner = DenyUnknownScanner()
        self.assertIsInstance(scanner, MediaScanner)
        outcome = scan_asset(scanner, b"image", "image/png")
        self.assertEqual((outcome.decision, state_after_scan(outcome)), (UNKNOWN, QUARANTINED))
        self.assertFalse(can_serve(state_after_scan(outcome)))

    def test_no_scanner_or_an_empty_asset_quarantines(self):
        empty = scan_asset(None, b"", "image/png")
        self.assertEqual((empty.decision, "no bytes" in empty.reason), (UNKNOWN, True))
        missing = scan_asset(None, b"image", "image/png")
        self.assertEqual((missing.decision, "no scanner" in missing.reason), (UNKNOWN, True))

    def test_a_scanner_exception_quarantines_and_hides_its_message(self):
        class Broken:
            def scan(self, asset_bytes, mime):
                raise RuntimeError("secret provider payload")

        outcome = scan_asset(Broken(), b"image", "image/png")
        self.assertEqual((outcome.decision, outcome.reason), (UNKNOWN, "scanner failed with RuntimeError"))
        self.assertNotIn("secret", outcome.reason)
        self.assertEqual(state_after_scan(outcome), QUARANTINED)

    def test_unknown_decisions_and_malformed_payloads_are_unknown(self):
        for raw in (None, "approved", [], {"decision": "allow"}, {"decision": ""}):
            self.assertEqual(normalize_scan(raw).decision, UNKNOWN, raw)
        self.assertEqual(normalize_scan({"decision": " APPROVED "}).decision, APPROVED)
        self.assertEqual(normalize_scan({"decision": "Rejected"}).decision, REJECTED)

    def test_labels_and_scores_are_normalized_not_trusted(self):
        outcome = normalize_scan(
            {
                "decision": APPROVED,
                "labels": ["safe", "", 7, "x" * 200],
                "scores": {
                    "nsfw": 0.01,
                    "flag": True,
                    "nan": math.nan,
                    "inf": math.inf,
                    "text": "0.5",
                },
            }
        )
        self.assertEqual(outcome.labels[:2], ("safe", "7"))
        self.assertEqual(len(outcome.labels[2]), 128)
        self.assertEqual(outcome.scores, {"nsfw": 0.01})
        self.assertEqual(normalize_scan({"labels": "safe"}).labels, ())

    def test_reason_prefers_the_provider_text_and_is_bounded(self):
        outcome = normalize_scan({"decision": UNKNOWN, "decision_reason": "r" * 900})
        self.assertEqual(len(outcome.reason), 500)
        fallback = normalize_scan({"decision": UNKNOWN}, reason="fallback")
        self.assertEqual(fallback.reason, "fallback")
        self.assertEqual(outcome.to_dict()["decision"], UNKNOWN)


class PolicyTests(unittest.TestCase):
    def test_the_default_policy_accepts_images_and_audio(self):
        policy = MediaPolicy()
        self.assertEqual(policy.check_upload("IMAGE/PNG", 10), "image/png")
        self.assertEqual(policy.check_upload("audio/mpeg", 10), "audio/mpeg")
        self.assertEqual(policy.retention_days, 30)

    def test_env_overrides_are_typed_and_invalid_values_are_refused(self):
        policy = MediaPolicy.from_env(
            {
                "LARES_MEDIA_MIME_TYPES": "image/png, image/jpeg",
                "LARES_MEDIA_MAX_BYTES": "2048",
                "LARES_MEDIA_RETENTION_DAYS": "7",
            }
        )
        self.assertEqual(
            (policy.allowed_mimes, policy.max_bytes, policy.retention_days),
            (("image/png", "image/jpeg"), 2048, 7),
        )
        for env in ({"LARES_MEDIA_MAX_BYTES": "many"},):
            with self.assertRaises(MediaRefused) as caught:
                MediaPolicy.from_env(env)
            self.assertEqual(caught.exception.code, "invalid_policy")
        for kwargs in ({"allowed_mimes": ()}, {"max_bytes": 0}, {"retention_days": 0}):
            with self.assertRaises(MediaRefused) as caught:
                MediaPolicy(**kwargs)
            self.assertEqual(caught.exception.code, "invalid_policy")

    def test_an_upload_is_refused_before_bytes_are_stored(self):
        policy = MediaPolicy(allowed_mimes=("image/png",), max_bytes=10)
        cases = (
            ("", 1, "unsupported_mime"),
            ("text/html", 1, "unsupported_mime"),
            ("image/png", 0, "empty_asset"),
            ("image/png", 11, "too_large"),
        )
        for mime, size, code in cases:
            with self.assertRaises(MediaRefused) as caught:
                policy.check_upload(mime, size)
            self.assertEqual(caught.exception.code, code)


class StateTests(unittest.TestCase):
    def test_only_approval_serves(self):
        states = (APPROVED, QUARANTINED, REJECTED, UNKNOWN)
        self.assertEqual([can_serve(state) for state in states], [True, False, False, False])

    def test_a_reviewer_can_approve_or_reject_a_held_asset(self):
        self.assertEqual(state_after_review(QUARANTINED, "approved"), APPROVED)
        self.assertEqual(state_after_review(QUARANTINED, "REJECTED"), REJECTED)
        self.assertEqual(state_after_review(REJECTED, APPROVED), APPROVED)
        for current, decision, code in (
            (APPROVED, REJECTED, "invalid_state"),
            (QUARANTINED, "maybe", "invalid_review"),
        ):
            with self.assertRaises(MediaRefused) as caught:
                state_after_review(current, decision)
            self.assertEqual(caught.exception.code, code)
        with self.assertRaises(MediaRefused) as caught:
            state_after_review(QUARANTINED, APPROVED, queue="appeals")
        self.assertEqual(caught.exception.code, "unknown_queue")

    def test_digest_and_retention_are_deterministic(self):
        self.assertEqual(content_digest(b"abc"), content_digest(b"abc"))
        self.assertNotEqual(content_digest(b"abc"), content_digest(b"abd"))
        self.assertEqual(
            retention_deadline(100.0, MediaPolicy(retention_days=2)), 100.0 + 172800
        )


if __name__ == "__main__":
    unittest.main()
