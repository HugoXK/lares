"""#46: ``lares audit media --asset`` reconstructs one decision chain."""

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import cli
from lares.repository import InMemoryRepository, SqliteRepository


def asset(asset_id="asset_1"):
    return {
        "id": asset_id,
        "tenant_id": "default",
        "user_id": "u-1",
        "sha256": "a" * 64,
        "mime": "image/png",
        "size": 3,
        "state": "approved",
        "scan_labels": [],
        "decision": "approved",
        "decision_reason": "ok",
        "content": b"abc",
        "created_at": 10.0,
        "decided_at": 30.0,
        "retention_until": 40.0,
    }


class MediaAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")

    def _seed(self, event_time=None):
        repo = SqliteRepository(self.path)
        repo.save_media_asset(asset())
        for created_at, event_type, payload in (
            (10.0, "media.uploaded", {"asset_id": "asset_1", "decision_id": "job_1"}),
            (20.0, "media.scanned", {"asset_id": "asset_1", "state": "quarantined"}),
            (
                30.0,
                "media.reviewed",
                {
                    "asset_id": "asset_1",
                    "state": "approved",
                    "decision": "approved",
                    "decision_id": "dec_1",
                    "reviewer": "mod-1",
                    "note": "ok",
                },
            ),
        ):
            repo.append_event(
                {
                    "type": event_type,
                    "payload": payload,
                    "created_at": event_time if event_time is not None else created_at,
                }
            )
        return repo

    def _run(self, **overrides):
        args = argparse.Namespace(
            asset="asset_1", tenant="default", json=False, limit=1000
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        repo = self._seed()
        output = io.StringIO()
        with mock.patch("lares.factory.build_repository", return_value=repo):
            with contextlib.redirect_stdout(output):
                code = cli._audit_media(args)
        return code, output.getvalue()

    def test_the_chain_runs_upload_scan_then_review(self):
        code, text = self._run()
        self.assertEqual(code, 0)
        types = [
            line.split("  ")[1]
            for line in text.splitlines()
            if "media." in line
        ]
        self.assertEqual(types, ["media.uploaded", "media.scanned", "media.reviewed"])
        self.assertIn("decision_id=dec_1", text)
        self.assertIn("reviewer=mod-1", text)
        self.assertIn("note=ok", text)

    def test_events_sharing_a_timestamp_keep_the_order_they_were_appended_in(self):
        # ``list_events`` is newest-first, and one clock tick can stamp all
        # three events with the same time; the trail must still read upload ->
        # scan -> review instead of trusting a timestamp sort.
        args = argparse.Namespace(
            asset="asset_1", tenant="default", json=False, limit=1000
        )
        repo = self._seed(event_time=30.0)
        output = io.StringIO()
        with mock.patch("lares.factory.build_repository", return_value=repo):
            with contextlib.redirect_stdout(output):
                code = cli._audit_media(args)
        self.assertEqual(code, 0)
        types = [
            line.split("  ")[1]
            for line in output.getvalue().splitlines()
            if "media." in line
        ]
        self.assertEqual(types, ["media.uploaded", "media.scanned", "media.reviewed"])

    def test_the_asset_resolves_by_id_when_the_tenant_is_not_named(self):
        code, text = self._run(tenant=None)
        self.assertEqual(code, 0)
        self.assertIn("asset_1", text)

    def test_json_omits_the_bytes_and_not_found_exits_one(self):
        code, text = self._run(json=True)
        self.assertEqual(code, 0)
        report = json.loads(text)
        self.assertEqual(
            [event["type"] for event in report["events"]],
            ["media.uploaded", "media.scanned", "media.reviewed"],
        )
        self.assertNotIn("content", report["asset"])
        code, text = self._run(asset="asset_missing", json=True)
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(text)["found"])

    def test_unrelated_events_do_not_push_the_chain_out_of_the_page(self):
        # 5001 turns after the upload used to fill the global page and leave
        # the asset showing "events 0" while it stayed in the store. The
        # in-memory adapter keeps this page-boundary test fast; the page is
        # read the same way on either store.
        repo = InMemoryRepository()
        repo.save_media_asset(asset())
        repo.append_event(
            {
                "type": "media.uploaded",
                "payload": {"asset_id": "asset_1", "decision_id": "job_1"},
                "created_at": 10.0,
            }
        )
        for index in range(5001):
            repo.append_event(
                {
                    "type": "turn.completed",
                    "payload": {"session_id": f"s-{index}"},
                    "created_at": 20.0 + index,
                }
            )
        output = io.StringIO()
        args = argparse.Namespace(
            asset="asset_1", tenant="default", json=False, limit=1000
        )
        with mock.patch("lares.factory.build_repository", return_value=repo):
            with contextlib.redirect_stdout(output):
                code = cli._audit_media(args)
        self.assertEqual(code, 0)
        self.assertIn("media.uploaded", output.getvalue())
        self.assertIn("events      1", output.getvalue())

    def test_a_full_page_is_reported_as_truncated(self):
        repo = self._seed()
        output = io.StringIO()
        args = argparse.Namespace(
            asset="asset_1", tenant="default", json=False, limit=1
        )
        with mock.patch("lares.factory.build_repository", return_value=repo):
            with contextlib.redirect_stdout(output):
                code = cli._audit_media(args)
        self.assertEqual(code, 0)
        self.assertIn("truncated   yes", output.getvalue())

    def test_json_carries_the_truncation_flag(self):
        args = argparse.Namespace(
            asset="asset_1", tenant="default", json=True, limit=1000
        )
        repo = self._seed()
        output = io.StringIO()
        with mock.patch("lares.factory.build_repository", return_value=repo):
            with contextlib.redirect_stdout(output):
                code = cli._audit_media(args)
        self.assertEqual(code, 0)
        report = json.loads(output.getvalue())
        self.assertIs(report["truncated"], False)
        self.assertEqual(len(report["events"]), 3)


if __name__ == "__main__":
    unittest.main()
