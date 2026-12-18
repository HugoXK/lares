"""#622 (P46b-1): AES-256-GCM, tenant/key-bound AAD, fail-closed frames."""

import base64
import importlib.util
import json
import os
import tempfile
import unittest

from lares.crypto import (
    AEAD_MAGIC,
    NONCE_BYTES,
    AesGcmCipher,
    Cipher,
    CryptoError,
    build_cipher,
)
from lares.keyring import KEY_BYTES, Keyring

HAVE_CRYPTO = importlib.util.find_spec("cryptography") is not None


def write_key(directory, tenant, *, key_id="kid-1", key=None):
    key = os.urandom(KEY_BYTES) if key is None else key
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
    os.chmod(path, 0o600)
    return key


@unittest.skipUnless(HAVE_CRYPTO, "the optional 'crypto' extra is not installed")
class AesGcmCipherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        os.chmod(self.dir, 0o700)
        self.keyring = Keyring(self.dir)
        self.key = write_key(self.dir, "t1")
        self.other_key = write_key(self.dir, "t2")
        self.cipher = AesGcmCipher(self.keyring)

    def test_round_trip_is_self_describing_and_hides_the_plaintext(self):
        blob = self.cipher.seal("t1", b"jasmine tea")
        self.assertTrue(blob.startswith(AEAD_MAGIC))
        self.assertIn(b"kid-1", blob)
        self.assertNotIn(b"jasmine tea", blob)
        self.assertNotIn(self.key, blob)
        self.assertEqual(self.cipher.open("t1", blob), b"jasmine tea")
        self.assertIsInstance(self.cipher, Cipher)

    def test_a_blob_copied_to_another_tenant_fails_closed(self):
        blob = self.cipher.seal("t1", b"hello")
        with self.assertRaises(CryptoError):
            self.cipher.open("t2", blob)

    def test_the_tenant_half_of_the_aad_is_what_stops_a_copy(self):
        # #622 review F1: the different-key test above proves key binding only,
        # because t2 holds different bytes. Two tenants with identical key
        # bytes and the same key id must still refuse each other's blobs; if
        # tenant_id were dropped from the AAD this test would return b"secret"
        # instead of raising.
        write_key(self.dir, "t3", key_id="kid-1", key=self.key)
        blob = self.cipher.seal("t1", b"secret")
        with self.assertRaises(CryptoError) as caught:
            self.cipher.open("t3", blob)
        self.assertIn("authentication", str(caught.exception))

    def test_every_nonce_is_fresh(self):
        # #622 review finding 2: a repeated nonce under one key breaks GCM.
        seen = set()
        for _ in range(500):
            blob = self.cipher.seal("t1", b"same")
            id_length = blob[len(AEAD_MAGIC) + 1]
            start = len(AEAD_MAGIC) + 2 + id_length
            seen.add(blob[start : start + NONCE_BYTES])
        self.assertEqual(len(seen), 500)

    def test_a_tampered_blob_is_logged_and_counted(self):
        # #622 review finding 1: an authentication failure used to be silent
        # even though the adapter accepts a logger and a metrics sink.
        events = []

        class Recorder:
            def warning(self, message, *args, **kwargs):
                events.append((message, kwargs.get("extra")))

            def info(self, *args, **kwargs):  # pragma: no cover - not used
                pass

        class Metrics:
            def __init__(self):
                self.calls = []

            def inc(self, name, labels=None):
                self.calls.append((name, labels))

        metrics = Metrics()
        cipher = AesGcmCipher(self.keyring, logger=Recorder(), metrics=metrics)
        tampered = bytearray(cipher.seal("t1", b"hello"))
        tampered[-1] ^= 0x01
        with self.assertRaises(CryptoError):
            cipher.open("t1", bytes(tampered))
        self.assertEqual(events[0][0], "security.cipher_auth_failed")
        self.assertEqual(events[0][1]["fields"]["tenant_id"], "t1")
        self.assertEqual(
            metrics.calls,
            [("lares_cipher_auth_failed_total", {"operation": "open"})],
        )

    def test_tamper_truncation_and_foreign_frames_fail_closed(self):
        blob = self.cipher.seal("t1", b"hello")
        broken = (b"", b"nope", blob[: len(AEAD_MAGIC) + 1], blob[:-1])
        for value in broken:
            with self.assertRaises(CryptoError, msg=repr(value)):
                self.cipher.open("t1", value)
        flipped = bytearray(blob)
        flipped[-1] ^= 0x01
        with self.assertRaises(CryptoError):
            self.cipher.open("t1", bytes(flipped))

    def test_every_flipped_key_id_byte_fails_closed_as_crypto_error(self):
        # #622 review: decoding the key id used to raise UnicodeDecodeError, so
        # a caller that fails closed on CryptoError was handed an uncaught
        # exception. Every byte of the key id is flipped, not only the tag.
        blob = self.cipher.seal("t1", b"hello")
        head = len(AEAD_MAGIC)
        start = head + 2
        id_length = blob[head + 1]
        self.assertGreater(id_length, 0)
        for offset in range(id_length):
            broken = bytearray(blob)
            broken[start + offset] = 0xFF
            with self.assertRaises(CryptoError, msg=str(offset)):
                self.cipher.open("t1", bytes(broken))

    def test_the_same_key_id_with_new_key_bytes_is_rejected(self):
        blob = self.cipher.seal("t1", b"hello")
        write_key(self.dir, "t1", key_id="kid-1", key=os.urandom(KEY_BYTES))
        with self.assertRaises(CryptoError):
            self.cipher.open("t1", blob)

    def test_a_key_id_the_keyring_does_not_hold_is_refused(self):
        blob = self.cipher.seal("t1", b"hello")
        write_key(self.dir, "t1", key_id="kid-2", key=self.key)
        with self.assertRaises(CryptoError) as caught:
            self.cipher.open("t1", blob)
        self.assertIn("not available", str(caught.exception))

    def test_a_blob_sealed_before_rotation_still_opens_after_it(self):
        blob = self.cipher.seal("t1", b"jasmine tea")
        self.keyring.rotate("t1", key_id="kid-2", now=2.0)
        self.assertEqual(self.cipher.open("t1", blob), b"jasmine tea")
        self.assertIn(b"kid-2", self.cipher.seal("t1", b"jasmine tea"))

    def test_a_shredded_key_cannot_open_its_blob(self):
        blob = self.cipher.seal("t1", b"hello")
        self.keyring.shred("t1")
        with self.assertRaises(CryptoError):
            self.cipher.open("t1", blob)

    def test_selection_is_explicit_and_never_falls_back_silently(self):
        self.assertIsInstance(
            build_cipher(env={"LARES_CIPHER": "aead"}, keyring=self.keyring),
            AesGcmCipher,
        )
        with self.assertRaises(CryptoError):
            build_cipher(env={"LARES_CIPHER": "aead"})
        with self.assertRaises(CryptoError):
            build_cipher(env={"LARES_CIPHER": "rot13"})
        from lares.crypto import DevCipher

        self.assertIsInstance(
            build_cipher(env={"LARES_INSECURE_KEYS": "1"}), DevCipher
        )

    def test_selecting_aead_without_a_key_directory_is_a_startup_error(self):
        # #622 review F2: the key directory used to be validated lazily on the
        # first seal(); selecting the adapter must fail at construction.
        with self.assertRaises(CryptoError) as caught:
            build_cipher(env={"LARES_CIPHER": "aead"}, keyring=Keyring(env={}))
        self.assertIn("LARES_KEY_DIR", str(caught.exception))
        missing = os.path.join(self.dir, "does-not-exist")
        with self.assertRaises(CryptoError) as caught:
            build_cipher(
                env={"LARES_CIPHER": "aead"}, keyring=Keyring(missing)
            )
        self.assertIn("LARES_KEY_DIR", str(caught.exception))


class CryptoExtraPresenceTests(unittest.TestCase):
    """#622 review finding 5: a missing extra must not silently erase coverage."""

    def test_a_missing_crypto_extra_fails_when_the_suite_requires_it(self):
        if os.environ.get("LARES_REQUIRE_CRYPTO") != "1":
            self.skipTest("set LARES_REQUIRE_CRYPTO=1 where the extra must exist")
        self.assertTrue(
            HAVE_CRYPTO,
            "LARES_REQUIRE_CRYPTO=1 but the 'cryptography' extra is absent",
        )


if __name__ == "__main__":
    unittest.main()
