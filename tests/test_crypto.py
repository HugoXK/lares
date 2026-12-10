"""#49: the cipher seam and the loud dev adapter."""

import base64
import json
import logging
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from lares.crypto import (
    AEAD_MAGIC,
    DEV_MAGIC,
    NONCE_BYTES,
    CryptoError,
    DevCipher,
    InsecureCipherError,
    build_cipher,
)
from lares.observability import Metrics

try:  # the 'crypto' extra; the adapter's own tests skip without it
    import cryptography  # noqa: F401
except ImportError:  # pragma: no cover - environment
    cryptography = None

HAVE_CRYPTO = cryptography is not None


def write_key(directory, tenant_id, key_id="k1", key=None):
    """One 0600 key file in the shape :class:`Keyring` accepts."""

    material = key if key is not None else os.urandom(32)
    path = os.path.join(directory, tenant_id + ".key")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "key_id": key_id,
                "key": base64.b64encode(material).decode("ascii"),
                "created_at": 0.0,
            },
            handle,
        )
    os.chmod(path, stat.S_IMODE(0o600))
    return path


class AesGcmCipherTests(unittest.TestCase):
    """P46b-1: the AEAD adapter, and the seam that selects it."""

    def setUp(self):
        self.directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.directory, True))
        write_key(self.directory, "acme")
        self.env = {"LARES_CIPHER": "aead", "LARES_KEY_DIR": self.directory}
        self.cipher = build_cipher(dict(self.env))

    def test_build_selects_the_aead_adapter_from_the_switch(self):
        self.assertEqual(type(self.cipher).__name__, "AesGcmCipher")
        self.assertIsInstance(self.cipher, __import__("lares.crypto", fromlist=["Cipher"]).Cipher)

    def test_the_blob_is_self_describing_and_does_not_carry_the_plaintext(self):
        blob = self.cipher.seal("acme", b"intimate text")
        self.assertTrue(blob.startswith(AEAD_MAGIC))
        self.assertNotIn(b"intimate text", blob)
        self.assertEqual(self.cipher.open("acme", blob), b"intimate text")
        # key_id is readable from the frame, which is what makes rotation auditable
        self.assertIn(b"k1", blob[: len(AEAD_MAGIC) + 2 + 2])

    def test_a_shredded_key_fails_closed(self):
        write_key(self.directory, "gone")
        cipher = build_cipher(dict(self.env))
        os.unlink(os.path.join(self.directory, "gone.key"))
        with self.assertRaises(CryptoError):
            cipher.seal("gone", b"x")
        with self.assertRaises(CryptoError):
            cipher.open("gone", AEAD_MAGIC + bytes([1, 2]) + b"k1" + bytes(40))

    def test_tamper_matrix_fails_closed(self):
        blob = bytearray(self.cipher.seal("acme", b"payload"))
        flipped = bytearray(blob)
        flipped[-1] ^= 0x01
        truncated = bytes(blob[:-1])
        wrong_tenant = None
        write_key(self.directory, "other")
        wrong_tenant = self.cipher.seal("acme", b"payload")
        cases = {
            "flipped ciphertext byte": (bytes(flipped), "acme"),
            "truncated blob": (truncated, "acme"),
            "moved to another tenant": (wrong_tenant, "other"),
        }
        for label, (sealed, tenant) in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(CryptoError):
                    self.cipher.open(tenant, sealed)

    def test_a_blob_sealed_under_another_key_id_is_refused(self):
        sealed = self.cipher.seal("acme", b"payload")
        write_key(self.directory, "acme", key_id="k2")
        rotated = build_cipher(dict(self.env))
        with self.assertRaises(CryptoError) as caught:
            rotated.open("acme", sealed)
        self.assertIn("key id", str(caught.exception))

    def test_a_short_tenant_key_is_refused(self):
        write_key(self.directory, "tiny", key=os.urandom(16))
        cipher = build_cipher(dict(self.env))
        with self.assertRaises(CryptoError) as caught:
            cipher.seal("tiny", b"x")
        self.assertIn("32 bytes", str(caught.exception))

    def test_nonces_are_never_reused(self):
        seen = set()
        for _ in range(200):
            blob = self.cipher.seal("acme", b"same plaintext")
            start = len(AEAD_MAGIC) + 2 + 2  # magic, version+len, key id 'k1'
            seen.add(blob[start : start + NONCE_BYTES])
        self.assertEqual(len(seen), 200)

    def test_the_default_path_never_imports_the_crypto_extra(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = (
            "import sys; from lares.crypto import build_cipher; "
            "build_cipher({'LARES_INSECURE_KEYS': '1'}); "
            "print('|'.join(m for m in sys.modules if m == 'cryptography' or "
            "m.startswith('cryptography.')))"
        )
        done = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": root},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "")

    def test_an_unknown_cipher_is_an_error_not_a_fallback(self):
        with self.assertRaises(CryptoError):
            build_cipher({"LARES_CIPHER": "rot13"})

    def test_readiness_grades_the_wired_adapter(self):
        from lares.app import App

        with patch.dict(os.environ, self.env, clear=False):
            row = App._readiness_cipher()
        self.assertEqual(row["adapter"], "AesGcmCipher")
        self.assertTrue(row["encrypts"])
        self.assertEqual(row["status"], "ok", row)


@unittest.skipUnless(HAVE_CRYPTO, "install the 'crypto' extra to run the AEAD contract")
class AeadCipherContractTests(unittest.TestCase):
    """One contract run against both adapters; the dev arm keeps the seam honest."""

    def _ciphers(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(directory, True))
        write_key(directory, "acme")
        env = {"LARES_CIPHER": "aead", "LARES_KEY_DIR": directory}
        return {
            "dev": build_cipher({"LARES_INSECURE_KEYS": "1"}),
            "aead": build_cipher(dict(env)),
        }

    def test_both_adapters_round_trip_and_refuse_a_foreign_tenant(self):
        for name, cipher in self._ciphers().items():
            with self.subTest(adapter=name):
                blob = cipher.seal("acme", b"payload")
                self.assertEqual(cipher.open("acme", blob), b"payload")
                with self.assertRaises(CryptoError):
                    cipher.open("other", blob)

    def test_both_adapters_refuse_a_garbage_blob(self):
        for name, cipher in self._ciphers().items():
            with self.subTest(adapter=name):
                with self.assertRaises(CryptoError):
                    cipher.open("acme", b"not a blob at all")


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
