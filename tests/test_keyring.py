"""#49: per-tenant key custody and its permission contract."""

import base64
import json
import os
import tempfile
import unittest
from unittest import mock

from lares.keyring import KEY_BYTES, Keyring, KeyringError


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


class KeyringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        os.chmod(self.dir, 0o700)

    def test_a_private_key_file_loads_its_id_and_bytes(self):
        path, key = write_key(self.dir, "t1")
        material = Keyring(self.dir).load("t1")
        self.assertEqual(material.tenant_id, "t1")
        self.assertEqual(material.key_id, "kid-1")
        self.assertEqual(material.key, key)
        self.assertEqual(material.path, path)
        self.assertNotIn(key, repr(Keyring(self.dir)).encode())

    def test_key_material_repr_redacts_the_key_bytes(self):
        _, key = write_key(self.dir, "t1")
        material = Keyring(self.dir).load("t1")
        text = repr(material)
        self.assertIn("tenant_id='t1'", text)
        self.assertIn("key_id='kid-1'", text)
        self.assertIn("<redacted 32 bytes>", text)
        self.assertNotIn(repr(key), text)
        self.assertNotIn(key, text.encode("utf-8"))
        self.assertNotIn(base64.b64encode(key).decode("ascii"), text)
        self.assertNotIn("key=", text)

    def test_a_group_or_world_readable_key_is_refused(self):
        write_key(self.dir, "t1", mode=0o644)
        with self.assertRaises(KeyringError):
            Keyring(self.dir).load("t1")

    def test_a_key_owned_by_another_uid_is_refused(self):
        write_key(self.dir, "t1")
        with mock.patch("lares.keyring.os.geteuid", return_value=os.geteuid() + 1):
            with self.assertRaises(KeyringError):
                Keyring(self.dir).load("t1")

    def test_a_symlink_is_refused(self):
        target, _ = write_key(self.dir, "real")
        link = os.path.join(self.dir, "t1.key")
        os.symlink(target, link)
        with self.assertRaises(KeyringError):
            Keyring(self.dir).load("t1")

    def test_missing_bad_json_and_bad_key_material_are_named(self):
        keyring = Keyring(self.dir)
        with self.assertRaises(KeyringError):
            keyring.load("missing")
        path = os.path.join(self.dir, "bad.key")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("not json")
        os.chmod(path, 0o600)
        with self.assertRaises(KeyringError):
            keyring.load("bad")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"key_id": "", "key": "AAAA"}, handle)
        with self.assertRaises(KeyringError):
            keyring.load("bad")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"key_id": "k", "key": "not base64!"}, handle)
        with self.assertRaises(KeyringError):
            keyring.load("bad")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"key_id": "k", "key": base64.b64encode(b"short").decode()}, handle)
        with self.assertRaises(KeyringError):
            keyring.load("bad")

    def test_an_unset_or_missing_directory_is_refused(self):
        with self.assertRaises(KeyringError):
            Keyring().load("t1")
        with self.assertRaises(KeyringError):
            Keyring(os.path.join(self.dir, "absent")).load("t1")

    def test_listing_returns_only_tenant_shaped_names(self):
        write_key(self.dir, "t2")
        write_key(self.dir, "t1")
        with open(os.path.join(self.dir, "notes.txt"), "w", encoding="utf-8") as handle:
            handle.write("ignore")
        with open(os.path.join(self.dir, "bad name.key"), "w", encoding="utf-8") as handle:
            handle.write("ignore")
        self.assertEqual(Keyring(self.dir).list_tenants(), ["t1", "t2"])


class RotationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        os.chmod(self.dir, 0o700)

    def test_rotation_makes_a_new_key_current_and_keeps_the_predecessor(self):
        path, old_key = write_key(self.dir, "t1", key_id="kid-1")
        rotation = Keyring(self.dir).rotate("t1", key_id="kid-2", now=5.0)
        self.assertEqual(rotation.old_key_id, "kid-1")
        self.assertEqual(rotation.material.key_id, "kid-2")
        keyring = Keyring(self.dir)
        self.assertEqual(keyring.load("t1").key_id, "kid-2")
        self.assertNotEqual(keyring.load("t1").key, old_key)
        self.assertEqual(keyring.load_key("t1", "kid-1").key, old_key)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual(os.listdir(self.dir), ["t1.key"])

    def test_a_second_rotation_keeps_both_predecessors_readable(self):
        _, first = write_key(self.dir, "t1", key_id="kid-1")
        keyring = Keyring(self.dir)
        keyring.rotate("t1", key_id="kid-2", now=2.0)
        second = keyring.load("t1").key
        keyring.rotate("t1", key_id="kid-3", now=3.0)
        self.assertEqual(keyring.load("t1").key_id, "kid-3")
        self.assertEqual(keyring.load_key("t1", "kid-1").key, first)
        self.assertEqual(keyring.load_key("t1", "kid-2").key, second)

    def test_an_unknown_key_id_is_refused(self):
        write_key(self.dir, "t1", key_id="kid-1")
        with self.assertRaises(KeyringError) as caught:
            Keyring(self.dir).load_key("t1", "kid-9")
        self.assertIn("not available", str(caught.exception))

    def test_rotation_rejects_reusing_the_current_id(self):
        write_key(self.dir, "t1", key_id="kid-1")
        with self.assertRaises(KeyringError):
            Keyring(self.dir).rotate("t1", key_id="kid-1")

    def test_a_malformed_retired_entry_fails_closed(self):
        path, _ = write_key(self.dir, "t1", key_id="kid-1")
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
        document["retired"] = [{"key_id": "old", "key": "not base64!"}]
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(document, handle)
        os.chmod(path, 0o600)
        with self.assertRaises(KeyringError):
            Keyring(self.dir).load_key("t1", "old")

    def test_rotation_rejects_reusing_a_retired_id(self):
        write_key(self.dir, "t1", key_id="kid-1")
        keyring = Keyring(self.dir)
        keyring.rotate("t1", key_id="kid-2", now=2.0)
        with self.assertRaises(KeyringError) as caught:
            keyring.rotate("t1", key_id="kid-1", now=3.0)
        self.assertIn("retired", str(caught.exception))

    def test_a_stale_temp_file_does_not_wedge_rotation(self):
        path, _ = write_key(self.dir, "t1", key_id="kid-1")
        leftover = path + ".tmp"
        with open(leftover, "w", encoding="utf-8") as handle:
            handle.write("stale")
        os.chmod(leftover, 0o600)
        keyring = Keyring(self.dir)
        keyring.rotate("t1", key_id="kid-2", now=2.0)
        self.assertEqual(keyring.load("t1").key_id, "kid-2")

    def test_shred_refuses_a_leftover_rewrite_temp_file(self):
        path, _ = write_key(self.dir, "t1", key_id="kid-1")
        keyring = Keyring(self.dir)
        keyring.rotate("t1", key_id="kid-2", now=2.0)
        leftover = path + ".tmp.1234.abcd"
        with open(leftover, "w", encoding="utf-8") as handle:
            handle.write("key material")
        os.chmod(leftover, 0o600)
        with self.assertRaises(KeyringError) as caught:
            keyring.stage_shred("t1")
        self.assertIn("leftover rewrite temp", str(caught.exception))
        self.assertTrue(os.path.lexists(path))

    def test_rotation_leaves_no_temporary_file(self):
        write_key(self.dir, "t1", key_id="kid-1")
        Keyring(self.dir).rotate("t1", key_id="kid-2")
        self.assertFalse(
            any(".tmp" in name for name in os.listdir(self.dir))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
