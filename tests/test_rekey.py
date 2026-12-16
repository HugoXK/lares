"""Tests for re-sealing a tenant under the current key (P46b-3b)."""

import base64
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from lares.atrest import PREFIX, AtRest, SealedMemories, SealedMessages, SealedTraces
from lares.atrest_report import frame_key_id
from lares.cli import main
from lares.config import Config
from lares.crypto import CryptoError
from lares.factory import build_repository
from lares.memory import Memory
from lares.rekey import rekey
from lares.repository import SqliteRepository

HAVE_CRYPTO = importlib.util.find_spec("cryptography") is not None


class Material:
    def __init__(self, tenant_id, key_id, key):
        self.tenant_id, self.key_id, self.key = tenant_id, key_id, key


class FakeKeyring:
    """A current/retired split without ``cryptography``."""

    def __init__(self):
        self.keys, self.current, self.counter = {}, {}, 0

    def create(self, tenant_id):
        self.counter += 1
        key_id = "kid-%d" % self.counter
        self.keys.setdefault(tenant_id, {})[key_id] = os.urandom(32)
        self.current[tenant_id] = key_id
        return self.load(tenant_id)

    def load(self, tenant_id):
        key_id = self.current[tenant_id]
        return Material(tenant_id, key_id, self.keys[tenant_id][key_id])

    def load_key(self, tenant_id, key_id):
        return Material(tenant_id, key_id, self.keys[tenant_id][key_id])

    def rotate(self, tenant_id, key_id=None):
        self.counter += 1
        new_id = key_id or ("kid-%d" % self.counter)
        self.keys[tenant_id][new_id] = os.urandom(32)
        self.current[tenant_id] = new_id
        return self.load(tenant_id)


class FakeCipher:
    """Key-id-bound like the AEAD adapter; every generation stays readable."""

    def __init__(self, keyring):
        self.keyring = keyring

    def seal(self, tenant_id, plaintext):
        material = self.keyring.load(tenant_id)
        key_id = material.key_id.encode("ascii")
        body = bytes(plaintext)
        tag = hashlib.sha256(material.key + key_id + body).hexdigest().encode("ascii")
        return key_id + b"|" + tag + b"|" + body

    def open(self, tenant_id, blob):
        key_id, _, rest = bytes(blob).partition(b"|")
        tag, _, body = rest.partition(b"|")
        try:
            material = self.keyring.load_key(tenant_id, key_id.decode("ascii"))
        except KeyError:
            raise CryptoError("key id is not available")
        good = hashlib.sha256(material.key + key_id + body).hexdigest()
        if good.encode("ascii") != tag:
            raise CryptoError("blob was edited")
        return body


def sealed_key_id(value):
    blob = base64.urlsafe_b64decode(value[len(PREFIX) :].encode("ascii"))
    return blob.split(b"|", 1)[0].decode("ascii")


def conversation(conversation_id, tenant, user_id="u1"):
    return {
        "id": conversation_id,
        "character_id": "char_1",
        "user_id": user_id,
        "branch_id": "main",
        "parent_id": None,
        "turn": 1,
        "created_at": 1.0,
        "tenant_id": tenant,
    }


def message(message_id, conversation_id, text):
    return {
        "id": message_id,
        "conversation_id": conversation_id,
        "role": "user",
        "text": text,
        "turn": 1,
        "engine": None,
        "created_at": 2.0,
        "meta": {},
    }


class RekeyTests(unittest.TestCase):
    def setUp(self):
        self.path = tempfile.mktemp(suffix=".db")
        self.addCleanup(lambda: os.path.exists(self.path) and os.unlink(self.path))
        self.keyring = FakeKeyring()
        self.old = self.keyring.create("acme")
        self.keyring.create("globex")
        self.seam = AtRest(FakeCipher(self.keyring))
        self.writer = SqliteRepository(self.path, at_rest=self.seam)
        self.addCleanup(self.writer.close)
        self.sealed = self.wrap(self.writer)

    def wrap(self, repository):
        seam = AtRest(FakeCipher(self.keyring))
        return SealedTraces(
            SealedMemories(SealedMessages(repository, seam), seam), seam
        )

    def seed(self, tenant="acme", conversation_id="conv_1"):
        self.writer.save_character(
            {
                "id": "char_1",
                "name": "Aurelia",
                "card": {},
                "created_at": 1.0,
                "tenant_id": tenant,
            }
        )
        self.writer.save_conversation(conversation(conversation_id, tenant))
        self.sealed.append_message(message("msg_1", conversation_id, "jasmine tea"))
        self.sealed.save_memory(
            Memory(
                id="mem_1",
                kind="fact",
                text="likes jasmine tea",
                meta={"character_id": "char_1"},
            )
        )
        self.sealed.save_turn_trace(
            {
                "turn_id": "turn_1",
                "tenant_id": tenant,
                "user_id": "u1",
                "conversation_id": conversation_id,
                "turn": 1,
                "trace_id": "a" * 32,
                "spans": [{"name": "chat", "span_id": "s1", "attributes": {}}],
                "prompt_preview": "jasmine tea",
                "status": "ok",
                "created_at": 1.0,
                "updated_at": 1.0,
            }
        )

    def raw_values(self):
        message = self.raw._fetchone(
            "SELECT text FROM messages WHERE id = ?", ("msg_1",)
        )
        memory = self.raw._fetchone(
            "SELECT text FROM memories WHERE id = ?", ("mem_1",)
        )
        trace = self.raw._fetchone(
            "SELECT spans_json, prompt_preview FROM turn_traces WHERE turn_id = ?",
            ("turn_1",),
        )
        return (
            message["text"],
            memory["text"],
            trace["spans_json"],
            trace["prompt_preview"],
        )

    def run_rekey(self, tenant="acme", **kwargs):
        self.raw = SqliteRepository(self.path)
        self.addCleanup(self.raw.close)
        inner = SqliteRepository(self.path, at_rest=AtRest(FakeCipher(self.keyring)))
        self.addCleanup(inner.close)
        return rekey(self.raw, self.wrap(inner), tenant, **kwargs)

    def test_every_payload_moves_to_the_current_key_and_opens_again(self):
        self.seed()
        self.keyring.rotate("acme", key_id="kid-new")
        report = self.run_rekey()
        self.assertEqual(
            {key: report[key] for key in ("messages", "memories", "traces")},
            {"messages": 1, "memories": 1, "traces": 1},
        )
        for value in self.raw_values():
            self.assertEqual(sealed_key_id(value), "kid-new")
        self.assertEqual(self.sealed.list_messages("conv_1")[0]["text"], "jasmine tea")
        self.assertEqual(
            self.sealed.get_memory("mem_1", tenant_id="acme").text, "likes jasmine tea"
        )
        trace = self.sealed.get_turn_trace("turn_1", tenant_id="acme")
        self.assertEqual(trace["prompt_preview"], "jasmine tea")
        self.assertEqual(trace["spans"][0]["name"], "chat")

    def test_a_dry_run_counts_without_converting_anything(self):
        self.seed()
        self.keyring.rotate("acme", key_id="kid-new")
        report = self.run_rekey(dry_run=True)
        self.assertEqual(report["messages"], 1)
        self.assertEqual(report["memories"], 1)
        self.assertEqual(report["traces"], 1)
        for value in self.raw_values():
            self.assertEqual(sealed_key_id(value), self.old.key_id)

    def test_a_second_run_is_idempotent(self):
        self.seed()
        self.keyring.rotate("acme", key_id="kid-new")
        self.run_rekey()
        before = self.raw_values()
        report = self.run_rekey()
        self.assertEqual(report["messages"], 1)
        self.assertEqual(report["memories"], 1)
        self.assertEqual(report["traces"], 1)
        self.assertEqual(before, self.raw_values())

    def test_another_tenant_is_left_on_its_own_key(self):
        self.seed()
        globex_key = self.keyring.load("globex").key_id
        self.writer.save_conversation(conversation("conv_2", "globex", "u2"))
        self.sealed.append_message(message("msg_2", "conv_2", "globex tea"))
        self.keyring.rotate("acme", key_id="kid-new")
        self.run_rekey()
        other = self.raw._fetchone("SELECT text FROM messages WHERE id = ?", ("msg_2",))
        self.assertEqual(sealed_key_id(other["text"]), globex_key)

    def test_an_erased_conversation_is_not_resurrected(self):
        self.seed()
        self.keyring.rotate("acme", key_id="kid-new")
        self.writer.hard_delete_user_data("u1")
        report = self.run_rekey()
        self.assertEqual(report["messages"], 0)
        self.assertEqual(report["traces"], 0)
        self.assertEqual(self.raw.list_messages("conv_1"), [])


@unittest.skipUnless(HAVE_CRYPTO, "the optional 'crypto' extra is not installed")
class CryptoCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        os.chmod(self.root, 0o700)
        self.key_dir = os.path.join(self.root, "keys")
        os.mkdir(self.key_dir, 0o700)
        self.db_path = os.path.join(self.root, "lares.db")
        self.env = {
            "LARES_AT_REST": "seal",
            "LARES_CIPHER": "aead",
            "LARES_INSECURE_KEYS": "",
            "LARES_KEY_DIR": self.key_dir,
            "LARES_DATABASE_URL": "sqlite:///" + self.db_path,
        }
        self.write_key("t1", key_id="kid-1")

    def write_key(self, tenant, *, key_id):
        path = os.path.join(self.key_dir, tenant + ".key")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "key_id": key_id,
                    "key": base64.b64encode(os.urandom(32)).decode("ascii"),
                    "created_at": 1.0,
                },
                handle,
            )
        os.chmod(path, 0o600)

    def read_key(self, tenant="t1"):
        with open(
            os.path.join(self.key_dir, tenant + ".key"), encoding="utf-8"
        ) as handle:
            return json.load(handle)

    def seed(self):
        sealed = build_repository(Config.from_env())
        try:
            sealed.save_character(
                {
                    "id": "char_1",
                    "name": "Aurelia",
                    "card": {},
                    "created_at": 1.0,
                    "tenant_id": "t1",
                }
            )
            sealed.save_conversation(conversation("conv_1", "t1"))
            sealed.append_message(message("msg_1", "conv_1", "jasmine tea"))
        finally:
            sealed.close()

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def raw_message_text(self):
        repository = SqliteRepository(self.db_path)
        try:
            return repository._fetchone(
                "SELECT text FROM messages WHERE id = ?", ("msg_1",)
            )["text"]
        finally:
            repository.close()

    def test_rotate_rejects_nonpositive_batch_before_rotating(self):
        with mock.patch.dict(os.environ, self.env, clear=False):
            self.seed()
            before = self.read_key()
            rc, _out, err = self.run_cli(
                ["crypto", "rotate", "--tenant", "t1", "--batch", "0"]
            )
            self.assertEqual(rc, 2)
            self.assertEqual(self.read_key(), before)
            self.assertIn("batch must be positive", err)

    def test_rotate_without_a_cipher_does_not_rotate(self):
        env = dict(self.env, LARES_CIPHER="")
        with mock.patch.dict(os.environ, env, clear=False):
            before = self.read_key()
            rc, _out, err = self.run_cli(["crypto", "rotate", "--tenant", "t1"])
            self.assertEqual(rc, 1)
            self.assertEqual(self.read_key(), before)
            self.assertIn("LARES_INSECURE_KEYS", err)

    def test_no_rekey_fails_the_current_key_gate_until_rekey_runs(self):
        with mock.patch.dict(os.environ, self.env, clear=False):
            self.seed()
            rc, out, _err = self.run_cli(
                ["crypto", "rotate", "--tenant", "t1", "--no-rekey", "--json"]
            )
            self.assertEqual(rc, 0)
            rotated = json.loads(out)
            self.assertEqual(rotated["old_key_id"], "kid-1")
            key = self.read_key()
            self.assertEqual(key["key_id"], rotated["key_id"])
            self.assertEqual(key["retired"][0]["key_id"], "kid-1")

            rc, out, _err = self.run_cli(
                ["crypto", "check", "--tenant", "t1", "--require-sealed"]
            )
            self.assertEqual(rc, 0)
            rc, out, _err = self.run_cli(
                [
                    "crypto",
                    "check",
                    "--tenant",
                    "t1",
                    "--require-current-key",
                    "--json",
                ]
            )
            self.assertEqual(rc, 1)
            report = json.loads(out)
            self.assertTrue(
                any("retired key" in problem for problem in report["problems"])
            )
            self.assertEqual(
                frame_key_id(self.raw_message_text()), "kid-1"
            )

            rc, _out, _err = self.run_cli(["crypto", "rekey", "--tenant", "t1"])
            self.assertEqual(rc, 0)
            rc, _out, _err = self.run_cli(
                ["crypto", "check", "--tenant", "t1", "--require-current-key"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                frame_key_id(self.raw_message_text()), rotated["key_id"]
            )

    def test_rotate_rekeys_and_reports_json(self):
        with mock.patch.dict(os.environ, self.env, clear=False):
            self.seed()
            rc, out, _err = self.run_cli(
                ["crypto", "rotate", "--tenant", "t1", "--json"]
            )
            self.assertEqual(rc, 0)
            report = json.loads(out)
            self.assertEqual(report["old_key_id"], "kid-1")
            self.assertEqual(report["rekey"]["messages"], 1)
            self.assertEqual(self.read_key()["key_id"], report["key_id"])
            self.assertEqual(frame_key_id(self.raw_message_text()), report["key_id"])

    def test_rekey_dry_run_counts_without_a_cipher(self):
        repository = SqliteRepository(self.db_path)
        try:
            repository.save_conversation(conversation("conv_1", "t1"))
            repository._execute(
                "INSERT INTO messages "
                "(id, conversation_id, role, text, turn, engine, created_at, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("msg_1", "conv_1", "user", "plain", 1, None, 1.0, "{}"),
            )
        finally:
            repository.close()
        env = dict(self.env, LARES_CIPHER="")
        with mock.patch.dict(os.environ, env, clear=False):
            rc, out, _err = self.run_cli(
                ["crypto", "rekey", "--tenant", "t1", "--dry-run", "--json"]
            )
            self.assertEqual(rc, 0)
            report = json.loads(out)
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["messages"], 1)
            rc, _out, _err = self.run_cli(
                ["crypto", "rekey", "--tenant", "t1", "--batch", "0"]
            )
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
