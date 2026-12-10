"""Sealing message text at the storage boundary (P46b-2a).

The tests use a reversible fake cipher so they exercise framing, tenant and
field binding, and the repository wrapper without the optional crypto extra.
The AES-GCM adapter's own authentication is covered by ``test_crypto``.
"""

import base64
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

from lares.atrest import PREFIX, AtRest, SealedMessages, build_at_rest
from lares.config import Config
from lares.crypto import AEAD_MAGIC, AesGcmCipher, CryptoError
from lares.keyring import KEY_BYTES, Keyring
from lares.observability import Metrics
from lares.repository import InMemoryRepository

HAVE_CRYPTO = importlib.util.find_spec("cryptography") is not None


class FakeCipher:
    """A reversible cipher that binds the tenant and authenticates, like the real one."""

    frame_magic = b"F|"

    def seal(self, tenant_id, plaintext):
        body = bytes(plaintext)
        tag = hashlib.sha256(body).hexdigest().encode("ascii")
        return b"F|" + tenant_id.encode("utf-8") + b"|" + tag + b"|" + body

    def open(self, tenant_id, blob):
        prefix = b"F|" + tenant_id.encode("utf-8") + b"|"
        if not bytes(blob).startswith(prefix):
            raise CryptoError("blob belongs to another tenant")
        rest = bytes(blob)[len(prefix) :]
        tag, _, body = rest.partition(b"|")
        if hashlib.sha256(body).hexdigest().encode("ascii") != tag:
            raise CryptoError("blob was edited")
        return body


class AtRestTests(unittest.TestCase):
    def test_disabled_is_a_passthrough(self):
        seam = AtRest(None)
        self.assertFalse(seam.enabled)
        self.assertEqual(seam.seal("acme", "message", "hello"), "hello")
        self.assertEqual(seam.open("acme", "message", "hello"), "hello")

    def test_a_sealed_value_opens_back_and_is_not_the_plaintext(self):
        seam = AtRest(FakeCipher())
        sealed = seam.seal("acme", "message", "hello there")
        self.assertTrue(sealed.startswith(PREFIX))
        self.assertNotIn("hello there", sealed)
        self.assertEqual(seam.open("acme", "message", sealed), "hello there")

    def test_another_tenant_cannot_open_the_value(self):
        seam = AtRest(FakeCipher())
        sealed = seam.seal("acme", "message", "hello")
        with self.assertRaises(CryptoError):
            seam.open("globex", "message", sealed)

    def test_a_value_sealed_for_another_field_is_refused(self):
        seam = AtRest(FakeCipher())
        sealed = seam.seal("acme", "message", "hello")
        with self.assertRaises(CryptoError):
            seam.open("acme", "memory", sealed)

    def test_a_plaintext_row_from_before_the_switch_still_opens(self):
        metrics = Metrics()
        seam = AtRest(FakeCipher(), metrics=metrics)
        self.assertEqual(seam.open("acme", "message", "legacy text"), "legacy text")
        self.assertIn('state="legacy"', metrics.render())

    def test_a_plaintext_row_that_begins_with_the_marker_is_not_a_frame(self):
        # #646 review: "LAR1:" is plain ASCII and a message body is arbitrary
        # UTF-8, so a pre-switch row can begin with the marker. Only a value
        # that carries the adapter's frame header is a sealed frame.
        metrics = Metrics()
        seam = AtRest(FakeCipher(), metrics=metrics)
        self.assertEqual(
            seam.open("acme", "message", "LAR1:an old note"), "LAR1:an old note"
        )
        self.assertIn('state="legacy"', metrics.render())

    def test_tampering_fails_closed_instead_of_returning_the_blob(self):
        seam = AtRest(FakeCipher())
        sealed = seam.seal("acme", "message", "hello")
        damaged = sealed[:-2] + ("AA" if not sealed.endswith("AA") else "BB")
        with self.assertRaises(CryptoError):
            seam.open("acme", "message", damaged)

    def test_writes_and_sealed_opens_are_counted(self):
        metrics = Metrics()
        seam = AtRest(FakeCipher(), metrics=metrics)
        seam.open("acme", "message", seam.seal("acme", "message", "hello"))
        rendered = metrics.render()
        self.assertIn('lares_at_rest_writes_total{kind="message"} 1', rendered)
        self.assertIn(
            'lares_at_rest_opens_total{kind="message",state="sealed"} 1', rendered
        )


class SealedMessagesTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)
        self.repo.save_conversation(
            {
                "id": "conv_1",
                "character_id": "lar_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "acme",
            }
        )
        self.messages = SealedMessages(self.repo, AtRest(FakeCipher()))

    def row(self, text, role="user"):
        return {
            "id": "msg_" + role,
            "conversation_id": "conv_1",
            "role": role,
            "text": text,
            "turn": 1,
            "engine": None,
            "created_at": 2.0,
            "meta": {},
        }

    def test_an_appended_message_is_sealed_at_rest_and_opens_on_read(self):
        self.messages.append_message(self.row("I had a strange dream"))
        raw = self.repo.list_messages("conv_1")[0]["text"]
        self.assertTrue(raw.startswith(PREFIX))
        self.assertNotIn("strange dream", raw)
        self.assertEqual(
            self.messages.list_messages("conv_1")[0]["text"], "I had a strange dream"
        )

    def test_replace_messages_seals_every_row_it_writes(self):
        self.messages.append_message(self.row("first"))
        self.messages.replace_messages(
            "conv_1", [self.row("first"), self.row("second", role="assistant")]
        )
        raw = self.repo.list_messages("conv_1")
        self.assertTrue(all(row["text"].startswith(PREFIX) for row in raw))
        self.assertEqual(
            [row["text"] for row in self.messages.list_messages("conv_1")],
            ["first", "second"],
        )

    def test_an_erased_conversation_refuses_the_write_through_the_wrapper(self):
        self.repo.hard_delete_user_data("u1")
        self.assertFalse(
            self.messages.append_message_if_conversation_exists(self.row("after erase"))
        )
        self.assertEqual(self.repo.list_messages("conv_1"), [])


    def test_a_pre_switch_row_whose_text_starts_with_the_marker_reads_unchanged(self):
        # #646 review: the blocking case. A row written before the switch that
        # happens to start with PREFIX must read back as the user's text, not
        # raise "cannot open a sealed message" and take the whole conversation
        # (and the DSAR export) down with it.
        self.repo.append_message(
            {
                "id": "msg_old",
                "conversation_id": "conv_1",
                "role": "user",
                "text": "LAR1:an old note",
                "turn": 1,
                "engine": None,
                "created_at": 1.5,
                "meta": {},
            }
        )
        self.assertEqual(
            [row["text"] for row in self.messages.list_messages("conv_1")],
            ["LAR1:an old note"],
        )
        self.assertEqual(
            [row["text"] for row in self.repo.list_messages("conv_1")],
            ["LAR1:an old note"],
        )



@unittest.skipUnless(HAVE_CRYPTO, "the optional 'crypto' extra is not installed")
class RealAdapterAtRestTests(unittest.TestCase):
    """The same boundary over the real AES-GCM adapter, not the fake."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.key_dir = tmp.name
        os.chmod(self.key_dir, 0o700)
        self._write_key("acme")
        self.cipher = AesGcmCipher(Keyring(self.key_dir))
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)
        self.repo.save_conversation(
            {
                "id": "conv_1",
                "character_id": "lar_1",
                "user_id": "u1",
                "branch_id": "main",
                "parent_id": None,
                "turn": 1,
                "created_at": 1.0,
                "tenant_id": "acme",
            }
        )
        self.messages = SealedMessages(self.repo, AtRest(self.cipher))

    def _write_key(self, tenant):
        path = os.path.join(self.key_dir, tenant + ".key")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "key_id": "kid-1",
                    "key": base64.b64encode(os.urandom(KEY_BYTES)).decode("ascii"),
                    "created_at": 1.0,
                },
                handle,
            )
        os.chmod(path, 0o600)

    def _row(self, text):
        return {
            "id": "msg_1",
            "conversation_id": "conv_1",
            "role": "user",
            "text": text,
            "turn": 1,
            "engine": None,
            "created_at": 2.0,
            "meta": {},
        }

    def test_a_pre_switch_row_that_starts_with_the_marker_reads_through_the_real_frame(
        self,
    ):
        self.repo.append_message(self._row("LAR1:an old note"))
        self.assertEqual(
            [row["text"] for row in self.messages.list_messages("conv_1")],
            ["LAR1:an old note"],
        )

    def test_a_tampered_real_frame_still_fails_closed(self):
        self.messages.append_message(self._row("I had a strange dream"))
        stored = self.repo.list_messages("conv_1")[0]["text"]
        self.assertTrue(stored.startswith(PREFIX))
        self.assertTrue(
            base64.urlsafe_b64decode(stored[len(PREFIX) :]).startswith(AEAD_MAGIC)
        )
        payload = stored[len(PREFIX) :]
        flipped = payload[:-2] + ("AA" if not payload.endswith("AA") else "BB")
        self.repo.replace_messages(
            "conv_1", [dict(self._row("x"), text=PREFIX + flipped)]
        )
        with self.assertRaises(CryptoError):
            self.messages.list_messages("conv_1")


class WiringTests(unittest.TestCase):
    def test_seal_refuses_the_framing_adapter(self):
        with mock.patch.dict(os.environ, {"LARES_INSECURE_KEYS": "1"}, clear=False):
            for name in ("LARES_CIPHER",):
                os.environ.pop(name, None)
            with self.assertRaises(CryptoError) as caught:
                build_at_rest(Config(at_rest_mode="seal"))
        self.assertIn("requires LARES_CIPHER=aead", str(caught.exception))

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(CryptoError):
            build_at_rest(Config(at_rest_mode="maybe"))

    def test_config_rejects_an_unknown_mode_at_startup(self):
        with mock.patch.dict(os.environ, {"LARES_AT_REST": "maybe"}, clear=False):
            with self.assertRaises(ValueError):
                Config.from_env()

    def test_off_builds_a_disabled_seam(self):
        self.assertFalse(build_at_rest(Config()).enabled)


if __name__ == "__main__":
    unittest.main()
