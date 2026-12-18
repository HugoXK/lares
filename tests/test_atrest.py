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

from lares.app import App
from lares.atrest import (
    PREFIX,
    AtRest,
    SealedMemories,
    SealedMessages,
    SealedTraces,
    build_at_rest,
)
from lares.config import Config
from lares.crypto import AEAD_MAGIC, AesGcmCipher, CryptoError
from lares.errors import BadRequest
from lares.keyring import KEY_BYTES, Keyring
from lares.observability import Metrics
from lares.repository import InMemoryRepository, SqliteRepository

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


class SealedMemoryTests(unittest.TestCase):
    def setUp(self):
        from lares.memory import Memory

        self.Memory = Memory
        self.repo = InMemoryRepository()
        self.addCleanup(self.repo.close)
        self.repo.save_character(
            {
                "id": "char_1",
                "name": "Aurelia",
                "card": {},
                "created_at": 1.0,
                "tenant_id": "acme",
            }
        )
        self.memories = SealedMemories(self.repo, AtRest(FakeCipher()))

    def memory(self, text, memory_id="mem_1"):
        return self.Memory(
            id=memory_id, kind="fact", text=text, meta={"character_id": "char_1"}
        )

    def test_a_saved_memory_is_sealed_at_rest_and_opens_on_read(self):
        self.memories.save_memory(self.memory("the user keeps a garden"))
        raw = self.repo.get_memory("mem_1", tenant_id=None)
        self.assertTrue(raw.text.startswith(PREFIX))
        self.assertNotIn("garden", raw.text)
        opened = self.memories.get_memory("mem_1", tenant_id="acme")
        self.assertEqual(opened.text, "the user keeps a garden")
        self.assertEqual(opened.meta["character_id"], "char_1")

    def test_a_list_opens_every_row_and_caches_the_tenant_lookup(self):
        self.memories.save_memory(self.memory("first", "mem_1"))
        self.memories.save_memory(self.memory("second", "mem_2"))
        with mock.patch.object(
            self.repo, "get_character", wraps=self.repo.get_character
        ) as lookup:
            rows = self.memories.list_memories("char_1")
        self.assertEqual([row.text for row in rows], ["first", "second"])
        self.assertEqual(lookup.call_count, 1)

    def test_a_batch_read_opens_every_row(self):
        self.memories.save_memory(self.memory("first", "mem_1"))
        self.memories.save_memory(self.memory("second", "mem_2"))
        rows = self.memories.get_memories(
            ["mem_1", "mem_2"], tenant_id="acme"
        )
        self.assertEqual(
            {memory_id: row.text for memory_id, row in rows.items()},
            {"mem_1": "first", "mem_2": "second"},
        )
        # The batch is a read path of its own: the bare adapter still holds frames.
        raw = self.repo.get_memories(["mem_1"], tenant_id="acme")
        self.assertTrue(raw["mem_1"].text.startswith(PREFIX))

    def test_save_memory_if_present_seals_before_the_existence_check(self):
        self.memories.save_memory(self.memory("before"))
        self.assertTrue(self.memories.save_memory_if_present(self.memory("kept")))
        raw = self.repo.get_memory("mem_1", tenant_id=None)
        self.assertTrue(raw.text.startswith(PREFIX))
        self.assertFalse(
            self.memories.save_memory_if_present(self.memory("gone", "mem_x"))
        )

    def test_a_memory_without_a_character_is_sealed_under_the_default_tenant(self):
        bare = self.Memory(id="mem_2", kind="fact", text="orphan")
        self.memories.save_memory(bare)
        raw = self.repo.get_memory("mem_2", tenant_id=None)
        self.assertTrue(raw.text.startswith(PREFIX))
        # The same resolver reads it back: the fallback is symmetric.
        rows = {row.id: row for row in self.memories.list_memories()}
        self.assertEqual(rows["mem_2"].text, "orphan")



class SealedTraceTests(unittest.TestCase):
    """The trace preview is sealed under the row's own tenant."""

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
        self.traces = SealedTraces(self.repo, AtRest(FakeCipher()))

    def trace(self, preview="user: the secret plan", **overrides):
        value = {
            "turn_id": "turn_1",
            "tenant_id": "acme",
            "user_id": "u1",
            "conversation_id": "conv_1",
            "turn": 1,
            "trace_id": "a" * 32,
            "spans": [{"name": "chat.turn", "span_id": "s1", "attributes": {}}],
            "prompt_hash": "digest",
            "prompt_preview": preview,
            "status": "ok",
            "created_at": 1.0,
            "updated_at": 1.0,
        }
        value.update(overrides)
        return value

    def test_a_saved_preview_is_sealed_and_opens_on_read(self):
        self.traces.save_turn_trace(self.trace())
        raw = self.repo.get_turn_trace("turn_1", tenant_id="acme")
        self.assertTrue(raw["prompt_preview"].startswith(PREFIX))
        self.assertNotIn("secret plan", raw["prompt_preview"])
        opened = self.traces.get_turn_trace("turn_1", tenant_id="acme")
        self.assertEqual(opened["prompt_preview"], "user: the secret plan")
        self.assertEqual(opened["spans"][0]["name"], "chat.turn")

    def test_a_batch_read_opens_every_preview(self):
        self.traces.save_turn_trace(self.trace("first"))
        self.traces.save_turn_trace(self.trace("second", turn_id="turn_2"))
        rows = self.traces.get_turn_traces(
            ["turn_1", "turn_2"], tenant_id="acme"
        )
        self.assertEqual(
            {turn_id: row["prompt_preview"] for turn_id, row in rows.items()},
            {"turn_1": "first", "turn_2": "second"},
        )
        raw = self.repo.get_turn_traces(["turn_1"], tenant_id="acme")
        self.assertTrue(raw["turn_1"]["prompt_preview"].startswith(PREFIX))

    def test_a_list_opens_every_preview(self):
        self.traces.save_turn_trace(self.trace("first"))
        self.traces.save_turn_trace(self.trace("second", turn_id="turn_2"))
        previews = {
            row["turn_id"]: row["prompt_preview"]
            for row in self.traces.list_turn_traces(tenant_id="acme")
        }
        self.assertEqual(previews, {"turn_1": "first", "turn_2": "second"})

    def test_a_plaintext_row_from_before_the_switch_still_opens(self):
        self.repo.save_turn_trace(self.trace("legacy preview"))
        opened = self.traces.get_turn_trace("turn_1", tenant_id="acme")
        self.assertEqual(opened["prompt_preview"], "legacy preview")

    def test_merge_keeps_an_existing_preview_without_double_sealing(self):
        self.traces.save_turn_trace(self.trace("first"))
        merged = self.traces.merge_turn_trace(
            self.trace(
                None,
                spans=[
                    {"name": "chat.turn", "span_id": "s1", "attributes": {}},
                    {"name": "extract", "span_id": "s2", "attributes": {}},
                ],
            )
        )
        self.assertEqual(merged["prompt_preview"], "first")
        self.assertEqual([span["name"] for span in merged["spans"]], ["chat.turn", "extract"])
        raw = self.repo.get_turn_trace("turn_1", tenant_id="acme")
        self.assertTrue(raw["prompt_preview"].startswith(PREFIX))
        self.assertEqual(
            self.traces.get_turn_trace("turn_1")["prompt_preview"], "first"
        )

    def test_merge_prefers_an_incoming_preview(self):
        self.traces.save_turn_trace(self.trace("first"))
        merged = self.traces.merge_turn_trace(self.trace("second"))
        self.assertEqual(merged["prompt_preview"], "second")
        self.assertEqual(
            self.traces.get_turn_trace("turn_1")["prompt_preview"], "second"
        )

    def test_merge_refuses_after_an_erase_and_writes_nothing(self):
        self.repo.hard_delete_user_data("u1")
        merged = self.traces.merge_turn_trace_if_conversation_exists(self.trace())
        self.assertIsNone(merged)
        self.assertIsNone(self.repo.get_turn_trace("turn_1"))

    def test_merge_if_conversation_exists_opens_the_result(self):
        merged = self.traces.merge_turn_trace_if_conversation_exists(
            self.trace("kept")
        )
        self.assertIsNotNone(merged)
        self.assertEqual(merged["prompt_preview"], "kept")
        raw = self.repo.get_turn_trace("turn_1")
        self.assertTrue(raw["prompt_preview"].startswith(PREFIX))

    def test_a_tampered_preview_fails_closed(self):
        self.traces.save_turn_trace(self.trace())
        raw = self.repo.get_turn_trace("turn_1")
        raw["prompt_preview"] = raw["prompt_preview"][:-2] + "ZZ"
        self.repo.save_turn_trace(raw)
        with self.assertRaises(CryptoError):
            self.traces.get_turn_trace("turn_1")

    def test_the_durable_adapter_round_trips_the_same_way(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        repo.save_conversation(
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
        traces = SealedTraces(repo, AtRest(FakeCipher()))
        traces.save_turn_trace(self.trace("durable"))
        self.assertTrue(
            repo.get_turn_trace("turn_1")["prompt_preview"].startswith(PREFIX)
        )
        self.assertEqual(
            traces.get_turn_trace("turn_1")["prompt_preview"], "durable"
        )


class SealedTraceSpansTests(unittest.TestCase):
    """Span attributes are sealed inside the adapter, so merge stays atomic."""

    def setUp(self):
        self.seam = AtRest(FakeCipher())
        self.repo = SqliteRepository(":memory:", at_rest=self.seam)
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

    def trace(self, spans=None, **overrides):
        value = {
            "turn_id": "turn_1",
            "tenant_id": "acme",
            "user_id": "u1",
            "conversation_id": "conv_1",
            "turn": 1,
            "trace_id": "b" * 32,
            "spans": spans
            if spans is not None
            else [
                {
                    "name": "retrieve",
                    "span_id": "s1",
                    "attributes": {"query.preview": "the secret plan"},
                }
            ],
            "prompt_hash": "digest",
            "prompt_preview": None,
            "status": "ok",
            "created_at": 1.0,
            "updated_at": 1.0,
        }
        value.update(overrides)
        return value

    def raw_spans(self):
        return self.repo._fetchone(
            "SELECT spans_json FROM turn_traces WHERE turn_id = ?", ("turn_1",)
        )["spans_json"]

    def test_spans_are_sealed_in_the_column_and_open_on_read(self):
        self.repo.save_turn_trace(self.trace())
        stored = self.raw_spans()
        self.assertTrue(stored.startswith(PREFIX))
        self.assertNotIn("secret plan", stored)
        opened = self.repo.get_turn_trace("turn_1", tenant_id="acme")
        self.assertEqual(
            opened["spans"][0]["attributes"]["query.preview"], "the secret plan"
        )

    def test_a_legacy_plaintext_row_still_opens(self):
        self.repo.save_turn_trace(self.trace())
        legacy = json.dumps(self.trace()["spans"])
        self.repo._execute(
            "UPDATE turn_traces SET spans_json = ? WHERE turn_id = ?",
            (legacy, "turn_1"),
        )
        opened = self.repo.get_turn_trace("turn_1")
        self.assertEqual(opened["spans"][0]["name"], "retrieve")

    def test_merge_combines_spans_while_sealed(self):
        self.repo.save_turn_trace(self.trace())
        merged = self.repo.merge_turn_trace(
            self.trace(
                spans=[{"name": "extract", "span_id": "s2", "attributes": {}}]
            )
        )
        self.assertEqual(
            [span["name"] for span in merged["spans"]], ["retrieve", "extract"]
        )
        self.assertTrue(self.raw_spans().startswith(PREFIX))
        self.assertEqual(
            [span["name"] for span in self.repo.get_turn_trace("turn_1")["spans"]],
            ["retrieve", "extract"],
        )

    def test_merge_if_conversation_exists_refuses_after_erase(self):
        self.repo.hard_delete_user_data("u1")
        self.assertIsNone(
            self.repo.merge_turn_trace_if_conversation_exists(self.trace())
        )
        self.assertIsNone(self.repo.get_turn_trace("turn_1"))

    def test_a_conversationless_merge_is_sealed_too(self):
        self.repo.save_turn_trace(
            self.trace(conversation_id=None, spans=[], trace_id="c" * 32)
        )
        merged = self.repo.merge_turn_trace_if_conversation_exists(
            self.trace(conversation_id=None)
        )
        self.assertEqual(
            [span["name"] for span in merged["spans"]], ["retrieve"]
        )
        stored = self.raw_spans()
        self.assertTrue(stored.startswith(PREFIX))
        self.assertNotIn("secret plan", stored)
        self.assertEqual(
            self.repo.get_turn_trace("turn_1")["spans"][0]["attributes"][
                "query.preview"
            ],
            "the secret plan",
        )

    def test_a_tampered_span_blob_fails_closed(self):
        self.repo.save_turn_trace(self.trace())
        stored = self.raw_spans()
        self.repo._execute(
            "UPDATE turn_traces SET spans_json = ? WHERE turn_id = ?",
            (stored[:-2] + "ZZ", "turn_1"),
        )
        with self.assertRaises(CryptoError):
            self.repo.get_turn_trace("turn_1")

    def test_a_row_moved_to_another_tenant_cannot_be_opened(self):
        self.repo.save_turn_trace(self.trace())
        self.repo._execute(
            "UPDATE turn_traces SET tenant_id = ? WHERE turn_id = ?",
            ("globex", "turn_1"),
        )
        with self.assertRaises(CryptoError):
            self.repo.get_turn_trace("turn_1")

    def test_the_composed_wrappers_seal_preview_and_spans_together(self):
        wrapped = SealedTraces(self.repo, self.seam)
        wrapped.save_turn_trace(self.trace(prompt_preview="a quoted preview"))
        stored = self.repo._fetchone(
            "SELECT spans_json, prompt_preview FROM turn_traces "
            "WHERE turn_id = ?",
            ("turn_1",),
        )
        self.assertTrue(stored["spans_json"].startswith(PREFIX))
        self.assertTrue(stored["prompt_preview"].startswith(PREFIX))
        opened = wrapped.get_turn_trace("turn_1")
        self.assertEqual(opened["prompt_preview"], "a quoted preview")
        self.assertEqual(opened["spans"][0]["name"], "retrieve")

    def test_the_kind_constants_stay_in_sync(self):
        from lares import atrest, repository

        self.assertEqual(atrest.TRACE_SPANS_KIND, repository._TRACE_SPANS_KIND)

    def test_reading_a_sealed_row_without_the_seam_is_a_clear_error(self):
        self.repo.save_turn_trace(self.trace())
        self.repo._at_rest = None
        with self.assertRaises(BadRequest) as caught:
            self.repo.get_turn_trace("turn_1")
        self.assertIn("sealed", str(caught.exception))


class CompositionTests(unittest.TestCase):
    """The real stack: messages and memories wrapped over a durable adapter."""

    def test_a_turn_round_trips_through_both_wrappers(self):
        repo = SqliteRepository(":memory:")
        self.addCleanup(repo.close)
        seam = AtRest(FakeCipher())
        wrapped = SealedMemories(SealedMessages(repo, seam), seam)
        app = App(repository=wrapped)
        character = app.create_character({"name": "Aurelia"})
        conversation = app.create_conversation({"character_id": character["id"]})
        app.post_message(conversation["id"], {"text": "I had a strange dream"})
        raw = repo.list_messages(conversation["id"])
        self.assertTrue(raw[0]["text"].startswith(PREFIX))
        self.assertNotIn("strange dream", raw[0]["text"])
        self.assertEqual(
            app.list_messages(conversation["id"])[0]["text"],
            "I had a strange dream",
        )

if __name__ == "__main__":
    unittest.main()
