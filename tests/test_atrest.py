"""Sealing message text at the storage boundary (P46b-2a).

The tests use a reversible fake cipher so they exercise framing, tenant and
field binding, and the repository wrapper without the optional crypto extra.
The AES-GCM adapter's own authentication is covered by ``test_crypto``.
"""

import hashlib
import os
import unittest
from unittest import mock

from lares.atrest import PREFIX, AtRest, SealedMessages, build_at_rest
from lares.config import Config
from lares.crypto import CryptoError
from lares.observability import Metrics
from lares.repository import InMemoryRepository


class FakeCipher:
    """A reversible cipher that binds the tenant and authenticates, like the real one."""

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
