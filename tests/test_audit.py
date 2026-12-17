"""P44 (#47): the pure audit hash chain and its verification reasons."""

import hashlib
import json
import unittest

from lares.audit import (
    GENESIS,
    MAX_AUDIT_PAYLOAD_BYTES,
    entry_hash,
    is_ledger_token,
    ledger_token,
    ledger_token_or_none,
    make_entry,
    payload_json,
    payload_problem,
    verify_chain,
)


def build(tenant="t1", count=3, start=1, prev=GENESIS, event_type="test.event"):
    rows = []
    for offset in range(count):
        row = make_entry(
            seq=start + offset,
            tenant_id=tenant,
            event_type=event_type,
            actor="system",
            payload={"n": offset},
            prev_hash=prev,
            created_at=100.0 + start + offset,
        )
        rows.append(row)
        prev = row["hash"]
    return rows


def append(rows, tenant="t1", seq=None, payload=None):
    tail = rows[-1]["hash"] if rows else GENESIS
    row = make_entry(
        seq=seq if seq is not None else rows[-1]["seq"] + 1,
        tenant_id=tenant,
        event_type="test.event",
        actor="system",
        payload=payload or {"n": "extra"},
        prev_hash=tail,
        created_at=200.0,
    )
    return row


class HashingTests(unittest.TestCase):
    def test_payload_json_is_canonical(self):
        self.assertEqual(payload_json({"b": 1, "a": "家灵"}), '{"a":"家灵","b":1}')
        self.assertEqual(payload_json({"a": 1, "b": 2}), payload_json({"b": 2, "a": 1}))

    def test_the_hash_binds_the_documented_fields(self):
        row = make_entry(
            seq=1,
            tenant_id="t1",
            event_type="auth.failure",
            actor="api",
            payload={"reason": "expired"},
            prev_hash=GENESIS,
            created_at=10.0,
        )
        import hashlib

        document = {
            "seq": 1,
            "tenant_id": "t1",
            "event_type": "auth.failure",
            "actor": "api",
            "payload_json": '{"reason":"expired"}',
            "created_at": 10.0,
        }
        expected = hashlib.sha256(
            (GENESIS + json.dumps(document, sort_keys=True, separators=(",", ":"))).encode()
        ).hexdigest()
        self.assertEqual(row["hash"], expected)
        self.assertEqual(row["hash"], entry_hash(GENESIS, row))

    def test_two_entries_with_the_same_content_but_different_seq_differ(self):
        first = make_entry(
            seq=1, tenant_id="t1", event_type="e", actor="a",
            payload={}, prev_hash=GENESIS, created_at=1.0,
        )
        second = make_entry(
            seq=2, tenant_id="t1", event_type="e", actor="a",
            payload={}, prev_hash=GENESIS, created_at=1.0,
        )
        self.assertNotEqual(first["hash"], second["hash"])


class VerifyTests(unittest.TestCase):
    def test_a_clean_chain_verifies(self):
        report = verify_chain(build())
        self.assertTrue(report["ok"])
        self.assertEqual(report["count"], 3)
        self.assertEqual((report["first_seq"], report["last_seq"]), (1, 3))
        self.assertIsNone(report["first_divergence"])
        self.assertEqual(report["tenants"], ["t1"])

    def test_an_empty_range_verifies(self):
        report = verify_chain([])
        self.assertTrue(report["ok"])
        self.assertEqual(report["count"], 0)
        self.assertIsNone(report["last_hash"])

    def test_a_deleted_row_is_a_gap_at_the_next_seq(self):
        rows = build(count=4)
        del rows[1]
        report = verify_chain(rows)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")
        self.assertEqual(report["first_divergence"]["seq"], 3)

    def test_a_non_integer_seq_is_a_gap_not_an_exception(self):
        for value in ("two", "", [], {}, True):
            with self.subTest(seq=value):
                rows = build(count=3)
                rows[1]["seq"] = value
                report = verify_chain(rows)
                self.assertFalse(report["ok"])
                self.assertEqual(report["first_divergence"]["reason"], "gap")
                self.assertIsNone(report["first_divergence"]["seq"])
                self.assertEqual(report["count"], 3)

    def test_a_float_seq_is_a_gap_not_a_truncated_int(self):
        rows = build(count=3)
        rows[1]["seq"] = 2.7
        report = verify_chain(rows)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")
        self.assertIsNone(report["first_divergence"]["seq"])
        self.assertEqual(report["count"], 3)

    def test_an_infinite_seq_is_a_gap_not_an_overflow(self):
        # ``json.loads("1e400")`` is ``inf``; ``int(inf)`` raises.
        rows = build(count=3)
        rows[1]["seq"] = json.loads("1e400")
        report = verify_chain(rows)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")
        self.assertIsNone(report["first_divergence"]["seq"])
        self.assertEqual(report["count"], 3)

    def test_an_edited_payload_is_a_hash_mismatch_at_that_seq(self):
        rows = build(count=3)
        rows[1]["payload_json"] = '{"n":"forged"}'
        report = verify_chain(rows)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "hash_mismatch")
        self.assertEqual(report["first_divergence"]["seq"], 2)

    def test_an_edited_hash_is_a_hash_mismatch(self):
        rows = build(count=2)
        rows[0]["hash"] = "f" * 64
        report = verify_chain(rows)
        self.assertEqual(report["first_divergence"]["reason"], "hash_mismatch")
        self.assertEqual(report["first_divergence"]["seq"], 1)

    def test_a_forged_predecessor_is_an_orphan(self):
        rows = build(count=3)
        rows[1]["prev_hash"] = "f" * 64
        report = verify_chain(rows)
        self.assertEqual(report["first_divergence"]["reason"], "orphan")
        self.assertEqual(report["first_divergence"]["seq"], 2)

    def test_a_tenant_chain_must_start_at_genesis(self):
        rows = build()
        rows[0]["prev_hash"] = "a" * 64
        report = verify_chain(rows)
        self.assertEqual(report["first_divergence"]["reason"], "orphan")

    def test_interleaved_tenants_have_independent_chains(self):
        first = build(tenant="t1", count=2)
        second = build(tenant="t2", count=2, start=3)
        report = verify_chain(first + second)
        self.assertTrue(report["ok"], report)

    def test_a_second_tenant_cannot_continue_the_first_tenants_chain(self):
        rows = build(tenant="t1", count=2)
        other = append(rows, tenant="t2", seq=3)
        report = verify_chain(rows + [other])
        self.assertEqual(report["first_divergence"]["reason"], "orphan")
        self.assertEqual(report["first_divergence"]["tenant_id"], "t2")

    def test_a_duplicate_seq_is_a_gap(self):
        rows = build(count=2)
        report = verify_chain(rows + [append(rows, seq=2)])
        self.assertEqual(report["first_divergence"]["reason"], "gap")

    def test_a_row_without_a_seq_is_a_gap_not_a_crash(self):
        rows = build(count=3)
        del rows[1]["seq"]
        report = verify_chain(rows)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")
        self.assertIsNone(report["first_divergence"]["seq"])
        self.assertEqual(report["count"], 3)

    def test_a_row_with_a_null_seq_is_a_gap_not_a_crash(self):
        rows = build(count=3)
        rows[1]["seq"] = None
        report = verify_chain(rows)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")
        self.assertIsNone(report["first_divergence"]["seq"])
        self.assertEqual(report["count"], 3)

    def test_a_truncated_head_can_be_anchored_by_its_own_prev(self):
        rows = build(count=4)[2:]
        self.assertFalse(verify_chain(rows)["ok"])
        report = verify_chain(rows, allow_truncated_head=True)
        self.assertTrue(report["ok"], report)
        rows[1]["payload_json"] = '{"n":"forged"}'
        report = verify_chain(rows, allow_truncated_head=True)
        self.assertEqual(report["first_divergence"]["reason"], "hash_mismatch")

    def test_an_explicit_anchor_binds_the_range(self):
        rows = build(count=4)
        anchors = {"t1": rows[1]["hash"]}
        self.assertTrue(verify_chain(rows[2:], anchors=anchors)["ok"])
        wrong = {"t1": "f" * 64}
        self.assertEqual(
            verify_chain(rows[2:], anchors=wrong)["first_divergence"]["reason"],
            "orphan",
        )


class TenantExportTests(unittest.TestCase):
    """A tenant-scoped export has holes by construction (#47 review F2)."""

    def _interleaved(self):
        first = make_entry(
            seq=1,
            tenant_id="t1",
            event_type="test.event",
            actor="system",
            payload={"n": 1},
            prev_hash=GENESIS,
            created_at=1.0,
        )
        other = make_entry(
            seq=2,
            tenant_id="t2",
            event_type="test.event",
            actor="system",
            payload={"n": 2},
            prev_hash=GENESIS,
            created_at=2.0,
        )
        second = make_entry(
            seq=3,
            tenant_id="t1",
            event_type="test.event",
            actor="system",
            payload={"n": 3},
            prev_hash=first["hash"],
            created_at=3.0,
        )
        return first, other, second

    def test_a_global_range_still_reports_a_hole(self):
        first, _other, second = self._interleaved()
        report = verify_chain([first, second])
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")

    def test_a_tenant_export_verifies_once_gaps_are_allowed(self):
        first, _other, second = self._interleaved()
        report = verify_chain([first, second], allow_gaps=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["count"], 2)

    def test_a_backwards_or_repeated_seq_is_still_a_gap(self):
        first, _other, _second = self._interleaved()
        report = verify_chain([first, first], allow_gaps=True)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "gap")

    def test_a_forged_link_is_still_an_orphan_with_gaps_allowed(self):
        first, _other, second = self._interleaved()
        second["prev_hash"] = "f" * 64
        report = verify_chain([first, second], allow_gaps=True)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "orphan")

    def test_an_edited_payload_is_still_a_hash_mismatch_with_gaps_allowed(self):
        first, _other, second = self._interleaved()
        second["payload_json"] = '{"n":"forged"}'
        report = verify_chain([first, second], allow_gaps=True)
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "hash_mismatch")


class PayloadContractTests(unittest.TestCase):
    """The row is immortal, so what may enter it is checked here (#47 F3)."""

    def test_a_plain_identifier_payload_is_accepted(self):
        self.assertIsNone(
            payload_problem({"memory_id": "mem_1", "digest": "a" * 64, "count": 2})
        )

    def test_non_finite_numbers_and_arbitrary_objects_are_refused(self):
        for payload in ({"x": float("nan")}, {"x": float("inf")}, {"x": object()}):
            problem = payload_problem(payload)
            self.assertIsNotNone(problem, repr(payload))
            self.assertIn("finite numbers", problem)

    def test_a_free_text_value_is_refused(self):
        problem = payload_problem({"note": "the user told me something private" * 20})
        self.assertIsNotNone(problem)
        self.assertIn("ids and hashes", problem)

    def test_the_review_counterexample_is_refused_by_shape_not_size(self):
        # #47 F3: 88 bytes, under every cap, and still a sentence carrying a
        # card number into a table no erase can reach.
        payload = {
            "note": "He said his card 4111 1111 1111 1111 and we talked about "
            "the divorce at 14:05"
        }
        problem = payload_problem(payload)
        self.assertIsNotNone(problem)
        self.assertIn("prose", problem)
        self.assertIn("ids and hashes", problem)

    def test_identifier_timestamps_uuids_and_digests_pass_the_shape(self):
        self.assertIsNone(
            payload_problem(
                {
                    "memory_id": "mem_1",
                    "conversation": "conv_ab12:3",
                    "at": "2026-12-14T06:08:58Z",
                    "uuid": "3f2b8c1e-9d4a-4c7b-8e21-5a6f7c9d0e1f",
                    "digest": "b" * 64,
                    "count": 2,
                    "ok": True,
                }
            )
        )

    def test_prose_between_identifiers_is_still_refused(self):
        self.assertIsNotNone(payload_problem({"a": "mem_1", "b": "two words"}))

    def test_an_oversized_payload_is_refused(self):
        payload = {"id%d" % number: number for number in range(MAX_AUDIT_PAYLOAD_BYTES)}
        problem = payload_problem(payload)
        self.assertIsNotNone(problem)
        self.assertIn("cap is", problem)

    def test_a_non_string_key_is_refused(self):
        self.assertIn("keys must be strings", payload_problem({1: "a"}))

    def test_an_email_or_url_is_refused_as_a_payload_string(self):
        for value in ("alice@example.com", "https://example.com/a?b=c", "a=b"):
            with self.subTest(value=value):
                self.assertFalse(is_ledger_token(value))
                problem = payload_problem({"value": value})
                self.assertIsNotNone(problem)
                self.assertIn("prose", problem)

    def test_ledger_token_keeps_identifiers_and_existing_digests(self):
        digest = "sha256:" + "a" * 64
        for value in (
            "user_1",
            "conv_ab12:3",
            "2026-12-14T06:08:58Z",
            "harassment",
            "system:canon",
            digest,
        ):
            with self.subTest(value=value):
                self.assertTrue(is_ledger_token(value))
                self.assertEqual(ledger_token(value), value)

    def test_ledger_token_hashes_prose_email_and_url(self):
        for value in (
            "Alice Smith, alice@example.com",
            "alice@example.com",
            "https://example.com/u/1",
            "the user said hello",
        ):
            with self.subTest(value=value):
                expected = "sha256:" + hashlib.sha256(
                    value.encode("utf-8")
                ).hexdigest()
                self.assertFalse(is_ledger_token(value))
                self.assertEqual(ledger_token(value), expected)

    def test_ledger_token_or_none_only_keeps_missing_fields_null(self):
        self.assertIsNone(ledger_token_or_none(None))
        self.assertEqual(ledger_token_or_none("msg_1"), "msg_1")
        self.assertTrue(ledger_token_or_none("two words").startswith("sha256:"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
