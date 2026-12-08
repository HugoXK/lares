"""#49: the cipher seam and the loud dev adapter."""

import json
import logging
import unittest

from lares.crypto import (
    DEV_MAGIC,
    CryptoError,
    DevCipher,
    InsecureCipherError,
    build_cipher,
)
from lares.observability import Metrics


class DevCipherTests(unittest.TestCase):
    def test_construction_refuses_without_the_explicit_switch(self):
        with self.assertRaises(InsecureCipherError):
            DevCipher(env={})
        with self.assertRaises(InsecureCipherError):
            DevCipher(env={"LARES_INSECURE_KEYS": "true"})
        with self.assertRaises(InsecureCipherError):
            build_cipher(env={})

    def test_seal_and_open_round_trip_inside_one_tenant(self):
        cipher = DevCipher(env={"LARES_INSECURE_KEYS": "1"})
        blob = cipher.seal("t1", b"hello")
        self.assertTrue(blob.startswith(DEV_MAGIC))
        self.assertIn(b"t1", blob)
        self.assertIn(b"hello", blob)
        self.assertEqual(cipher.open("t1", blob), b"hello")

    def test_a_blob_does_not_open_for_another_tenant(self):
        cipher = DevCipher(env={"LARES_INSECURE_KEYS": "1"})
        blob = cipher.seal("t1", b"hello")
        with self.assertRaises(CryptoError):
            cipher.open("t2", blob)

    def test_truncation_and_foreign_blobs_fail_closed(self):
        cipher = DevCipher(env={"LARES_INSECURE_KEYS": "1"})
        blob = cipher.seal("t1", b"hello")
        for broken in (b"", b"nope", blob[:5], blob[: len(DEV_MAGIC) + 1]):
            with self.assertRaises(CryptoError, msg=repr(broken)):
                cipher.open("t1", broken)

    def test_every_use_is_logged_and_counted_without_the_plaintext(self):
        logger = logging.getLogger("test.crypto")
        records = []

        class Handler(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = Handler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        self.addCleanup(logger.removeHandler, handler)
        metrics = Metrics()
        cipher = DevCipher(
            env={"LARES_INSECURE_KEYS": "1"}, logger=logger, metrics=metrics
        )
        blob = cipher.seal("t1", b"secret-text")
        cipher.open("t1", blob)
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record.getMessage(), "security.insecure_cipher")
            self.assertNotIn("secret-text", json.dumps(record.fields))
        exposed = metrics.render()
        self.assertIn('lares_insecure_cipher_total{operation="seal"} 1', exposed)
        self.assertIn('lares_insecure_cipher_total{operation="open"} 1', exposed)

    def test_a_tenant_id_cannot_escape_the_key_directory(self):
        cipher = DevCipher(env={"LARES_INSECURE_KEYS": "1"})
        for tenant in ("../t1", "a/b", "", ".hidden", "x" * 65):
            with self.assertRaises(CryptoError):
                cipher.seal(tenant, b"x")


class CipherContractTests(unittest.TestCase):
    def test_dev_cipher_is_a_cipher(self):
        from lares.crypto import Cipher

        self.assertIsInstance(build_cipher(env={"LARES_INSECURE_KEYS": "1"}), Cipher)


if __name__ == "__main__":
    unittest.main(verbosity=2)
