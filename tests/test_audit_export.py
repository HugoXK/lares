"""#47: the JSONL export, its manifest, and independent re-verification."""

import json
import os
import tempfile
import unittest
from unittest import mock

from lares import audit
from lares.audit import GENESIS, make_entry, verify_chain


def build(count=3, start=1, tenant="t1"):
    rows = []
    prev = GENESIS
    for offset in range(count):
        row = make_entry(
            seq=start + offset,
            tenant_id=tenant,
            event_type="auth.failure",
            actor="api",
            payload={"n": offset},
            prev_hash=prev,
            created_at=100.0 + offset,
        )
        rows.append(row)
        prev = row["hash"]
    return rows


class ManifestTests(unittest.TestCase):
    def test_an_empty_export_anchors_at_genesis_and_counts_zero(self):
        header = audit.manifest([], generated_at=1.0)
        self.assertEqual(
            header,
            {
                "first_seq": None,
                "last_seq": None,
                "last_hash": GENESIS,
                "count": 0,
                "generated_at": 1.0,
            },
        )

    def test_the_header_is_ordered_by_seq_whatever_the_input_order(self):
        rows = build(3)
        header = audit.manifest(list(reversed(rows)), generated_at=9.0)
        self.assertEqual((header["first_seq"], header["last_seq"]), (1, 3))
        self.assertEqual(header["last_hash"], rows[-1]["hash"])
        self.assertEqual(header["count"], 3)

    def test_jsonl_round_trips_one_row_per_line(self):
        rows = build(3)
        text = audit.bundle_json(rows)
        self.assertEqual(text.count("\n"), 3)
        self.assertEqual(audit.load_bundle(text), rows)

    def test_loading_refuses_non_json_objects_and_incomplete_rows(self):
        for text in (
            "not json\n",
            "[]\n",
            json.dumps({"seq": 1}) + "\n",
        ):
            with self.assertRaises(ValueError, msg=text):
                audit.load_bundle(text)


class VerifyExportTests(unittest.TestCase):
    def test_a_complete_bundle_verifies(self):
        rows = build(3)
        self.assertTrue(audit.verify_export(rows, audit.manifest(rows))["ok"])

    def test_an_empty_bundle_verifies_against_the_empty_manifest(self):
        header = audit.manifest([], generated_at=1.0)
        report = audit.verify_export([], header)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["count"], 0)
        self.assertTrue(report["manifest_ok"])
        self.assertEqual(report["problems"], [])

    def test_an_empty_bundle_rejects_non_empty_anchors_tail_or_rows(self):
        header = audit.manifest([], generated_at=1.0)
        for changed in (
            {"first_seq": 1},
            {"last_seq": 3},
            {"last_hash": "f" * 64},
        ):
            report = audit.verify_export([], dict(header, **changed))
            self.assertFalse(report["ok"], changed)
        self.assertFalse(audit.verify_export(build(1), header)["ok"])

    def test_a_mid_chain_bundle_uses_the_manifest_anchor(self):
        rows = build(4)[2:]
        self.assertFalse(verify_chain(rows)["ok"])
        report = audit.verify_export(rows, audit.manifest(rows))
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["first_seq"], 3)

    def test_a_truncated_bundle_fails_on_the_count_and_tail(self):
        rows = build(3)
        header = audit.manifest(rows)
        report = audit.verify_export(rows[:2], header)
        self.assertFalse(report["ok"])
        self.assertTrue(any("count" in item for item in report["problems"]))
        self.assertTrue(any("last_hash" in item for item in report["problems"]))

    def test_an_edited_row_fails_even_when_the_manifest_is_consistent(self):
        rows = build(3)
        rows[1]["payload_json"] = '{"n":"forged"}'
        report = audit.verify_export(rows, audit.manifest(rows))
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_divergence"]["reason"], "hash_mismatch")

    def test_a_bundle_with_the_wrong_first_seq_fails(self):
        rows = build(3)
        header = dict(audit.manifest(rows), first_seq=2)
        self.assertFalse(audit.verify_export(rows, header)["ok"])


class WriteBundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.out = os.path.join(self.dir, "bundle.jsonl")

    def test_writes_private_files_that_reverify_from_disk(self):
        rows = build(3)
        header, manifest_path = audit.write_bundle(rows, self.out)
        self.assertEqual(manifest_path, self.out + ".manifest.json")
        for path in (self.out, manifest_path):
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        with open(self.out, encoding="utf-8") as handle:
            reloaded = audit.load_bundle(handle.read())
        with open(manifest_path, encoding="utf-8") as handle:
            stored = json.load(handle)
        self.assertEqual(stored, header)
        self.assertTrue(audit.verify_export(reloaded, stored)["ok"])

    def test_an_empty_export_writes_an_empty_bundle_and_manifest(self):
        header, manifest_path = audit.write_bundle([], self.out)
        self.assertEqual(
            (header["first_seq"], header["last_seq"], header["last_hash"],
             header["count"]),
            (None, None, GENESIS, 0),
        )
        for path in (self.out, manifest_path):
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        with open(self.out, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "")
        with open(manifest_path, encoding="utf-8") as handle:
            stored = json.load(handle)
        self.assertEqual(stored, header)
        with open(self.out, encoding="utf-8") as handle:
            reloaded = audit.load_bundle(handle.read())
        self.assertTrue(audit.verify_export(reloaded, stored)["ok"])

    def test_a_bundle_that_does_not_verify_is_removed(self):
        broken = {
            "first_seq": 1,
            "last_seq": 3,
            "last_hash": "f" * 64,
            "count": 3,
            "generated_at": 1.0,
        }
        with mock.patch.object(audit, "manifest", return_value=broken):
            with self.assertRaises(audit.BundleVerificationError):
                audit.write_bundle(build(3), self.out)
        self.assertFalse(os.path.exists(self.out))
        self.assertFalse(os.path.exists(self.out + ".manifest.json"))

    def test_the_body_is_ordered_like_the_manifest(self):
        # #47 review: the body was written in caller order while the manifest
        # was sorted by `seq`, so `head -1`/`tail -1` of a valid export could be
        # the opposite of `first_seq`/`last_hash`.
        rows = build(3)
        header, _ = audit.write_bundle(list(reversed(rows)), self.out)
        with open(self.out, encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual([line["seq"] for line in lines], [1, 2, 3])
        self.assertEqual(lines[0]["seq"], header["first_seq"])
        self.assertEqual(lines[-1]["hash"], header["last_hash"])

    def test_a_failed_export_leaves_the_previous_bundle_intact(self):
        # #47 review: `os.replace` ran before verification and the error path
        # unlinked every path it had written, so a failing run destroyed the
        # bundle already at `out` and left nothing behind.
        rows = build(3)
        audit.write_bundle(rows, self.out)
        with open(self.out, encoding="utf-8") as handle:
            before = handle.read()
        broken = {
            "first_seq": 1,
            "last_seq": 3,
            "last_hash": "f" * 64,
            "count": 3,
            "generated_at": 1.0,
        }
        with mock.patch.object(audit, "manifest", return_value=broken):
            with self.assertRaises(audit.BundleVerificationError):
                audit.write_bundle(rows, self.out)
        with open(self.out, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), before)
        self.assertTrue(os.path.exists(self.out + ".manifest.json"))
        self.assertEqual(
            [name for name in os.listdir(self.dir) if name.startswith(".audit-")],
            [],
        )

    def test_a_missing_directory_is_an_error_and_writes_nothing(self):
        out = os.path.join(self.dir, "missing", "bundle.jsonl")
        with self.assertRaises(FileNotFoundError):
            audit.write_bundle(build(1), out)
        self.assertFalse(os.path.exists(out + ".manifest.json"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
