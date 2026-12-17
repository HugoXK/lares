"""#49: crypto-shredding removes the key and records the fact once."""

import base64
import json
import os
import tempfile
import unittest
from unittest import mock

from lares.keyring import KEY_BYTES, Keyring, KeyringError
from lares.tenant_keys import SHRED_EVENT, ShredError, shred_tenant


def write_key(directory, tenant, *, key_id="kid-1", mode=0o600):
    key = os.urandom(KEY_BYTES)
    path = os.path.join(directory, tenant + ".key")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "key_id": key_id,
                "key": base64.b64encode(key).decode("ascii"),
                "created_at": 1.0,
            },
            handle,
        )
    os.chmod(path, mode)
    return path, key


class RecordingRepository:
    def __init__(self, *, fail=False):
        self.events = []
        self.fail = fail

    def append_event(self, event):
        if self.fail:
            raise RuntimeError("ledger unavailable")
        stored = dict(event)
        stored["id"] = "evt_1"
        self.events.append(stored)
        return stored


class ShredTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        os.chmod(self.dir, 0o700)
        self.keyring = Keyring(self.dir)

    def test_shred_deletes_the_key_and_records_one_event(self):
        path, key = write_key(self.dir, "t1")
        repo = RecordingRepository()
        event = shred_tenant(repo, self.keyring, "t1", now=123.0)
        self.assertFalse(os.path.exists(path))
        self.assertEqual(event["id"], "evt_1")
        self.assertEqual(event["type"], SHRED_EVENT)
        self.assertEqual(event["created_at"], 123.0)
        self.assertEqual(
            event["payload"], {"tenant_id": "t1", "key_id": "kid-1"}
        )
        self.assertEqual(len(repo.events), 1)
        self.assertNotIn(base64.b64encode(key).decode("ascii"), json.dumps(repo.events))
        with self.assertRaises(KeyringError):
            self.keyring.load("t1")
        self.assertEqual(self.keyring.list_staged(), [])

    def test_a_failed_event_restores_the_key_and_adds_nothing(self):
        path, key = write_key(self.dir, "t1")
        repo = RecordingRepository(fail=True)
        with self.assertRaises(RuntimeError):
            shred_tenant(repo, self.keyring, "t1")
        self.assertEqual(repo.events, [])
        self.assertTrue(os.path.exists(path))
        self.assertEqual(self.keyring.load("t1").key, key)
        self.assertEqual(self.keyring.list_staged(), [])

    def test_a_missing_key_is_refused_before_any_event(self):
        repo = RecordingRepository()
        with self.assertRaises(KeyringError):
            shred_tenant(repo, self.keyring, "absent")
        self.assertEqual(repo.events, [])

    def test_a_leftover_staged_shred_is_not_overwritten(self):
        path, key = write_key(self.dir, "t1")
        staged = path + ".shredding"
        with open(staged, "w", encoding="utf-8") as handle:
            handle.write("earlier shred")
        with self.assertRaises(KeyringError):
            shred_tenant(RecordingRepository(), self.keyring, "t1")
        self.assertEqual(self.keyring.load("t1").key, key)
        self.assertEqual(self.keyring.list_staged(), ["t1"])

    def test_a_failure_after_the_event_keeps_the_key_unloadable(self):
        path, _ = write_key(self.dir, "t1")
        repo = RecordingRepository()
        with mock.patch("lares.keyring.os.unlink", side_effect=OSError("busy")):
            with self.assertRaises(ShredError):
                shred_tenant(repo, self.keyring, "t1")
        self.assertEqual(len(repo.events), 1)
        self.assertFalse(os.path.exists(path))
        self.assertTrue(os.path.exists(path + ".shredding"))
        with self.assertRaises(KeyringError):
            self.keyring.load("t1")

    def test_a_reappeared_live_key_survives_the_restore(self):
        path, _ = write_key(self.dir, "t1", key_id="kid-old")
        handle = self.keyring.stage_shred("t1")
        write_key(self.dir, "t1", key_id="kid-new")
        with self.assertRaises(KeyringError) as caught:
            self.keyring.restore_shred(handle)
        self.assertIn("reappeared", str(caught.exception))
        self.assertEqual(self.keyring.load("t1").key_id, "kid-new")
        self.assertTrue(os.path.exists(handle.staged_path))
        with open(handle.staged_path, "r", encoding="utf-8") as staged:
            self.assertEqual(json.load(staged)["key_id"], "kid-old")

    def test_the_plain_keyring_shred_returns_the_key_id(self):
        path, _ = write_key(self.dir, "t1", key_id="kid-9")
        self.assertEqual(self.keyring.shred("t1"), "kid-9")
        self.assertFalse(os.path.exists(path))
        with self.assertRaises(KeyringError):
            self.keyring.load("t1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
