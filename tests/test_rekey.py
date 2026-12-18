"""Tests for re-sealing a tenant under the current key (P46b-3b)."""

import base64
import hashlib
import io
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from lares.atrest import PREFIX, AtRest, SealedMemories, SealedMessages, SealedTraces
from lares.crypto import CryptoError
from lares.memory import Memory
from lares.rekey import rekey
from lares.repository import SqliteRepository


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


def aead_key_id(value):
    raw = base64.urlsafe_b64decode(value[len(PREFIX) :].encode("ascii"))
    length = raw[8]
    return raw[9 : 9 + length].decode("ascii")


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
        self.directory = tempfile.mkdtemp(prefix="lares-rekey-")
        self.addCleanup(shutil.rmtree, self.directory, True)
        self.path = os.path.join(self.directory, "rekey.db")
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

    def test_batch_paging_reaches_every_row(self):
        self.seed()
        for index in (2, 3):
            conversation_id = "conv_%d" % index
            self.writer.save_conversation(conversation(conversation_id, "acme"))
            self.sealed.append_message(
                message(
                    "msg_%d" % index, conversation_id, "tea %d" % index
                )
            )
            self.sealed.save_memory(
                Memory(
                    id="mem_%d" % index,
                    kind="fact",
                    text="tea %d" % index,
                    meta={"character_id": "char_1"},
                )
            )
            self.sealed.save_turn_trace(
                {
                    "turn_id": "turn_%d" % index,
                    "tenant_id": "acme",
                    "user_id": "u1",
                    "conversation_id": conversation_id,
                    "turn": 1,
                    "trace_id": chr(96 + index) * 32,
                    "spans": [
                        {
                            "name": "chat",
                            "span_id": "s%d" % index,
                            "attributes": {},
                        }
                    ],
                    "prompt_preview": "tea %d" % index,
                    "status": "ok",
                    "created_at": 1.0,
                    "updated_at": 1.0,
                }
            )
        self.keyring.rotate("acme", key_id="kid-new")
        report = self.run_rekey(batch=2)
        self.assertEqual(
            {key: report[key] for key in ("messages", "memories", "traces")},
            {"messages": 3, "memories": 3, "traces": 3},
        )
        self.assertEqual(
            {
                sealed_key_id(row["text"])
                for row in self.raw._fetchall("SELECT text FROM messages")
            },
            {"kid-new"},
        )
        self.assertEqual(
            {
                sealed_key_id(row["text"])
                for row in self.raw._fetchall("SELECT text FROM memories")
            },
            {"kid-new"},
        )
        for row in self.raw._fetchall(
            "SELECT spans_json, prompt_preview FROM turn_traces"
        ):
            self.assertEqual(sealed_key_id(row["spans_json"]), "kid-new")
            self.assertEqual(sealed_key_id(row["prompt_preview"]), "kid-new")
        before = sorted(
            (row["id"], row["text"])
            for row in self.raw._fetchall("SELECT id, text FROM messages")
        )
        again = self.run_rekey(batch=2)
        self.assertEqual(again["messages"], 3)
        self.assertEqual(
            before,
            sorted(
                (row["id"], row["text"])
                for row in self.raw._fetchall("SELECT id, text FROM messages")
            ),
        )

    def test_a_non_positive_batch_is_refused(self):
        for batch in (0, -1):
            with self.assertRaises(ValueError):
                self.run_rekey(batch=batch)

    def test_the_cli_rotates_rekeys_and_refuses_without_seal(self):
        from lares.cli import main
        from lares.config import Config
        from lares.factory import build_repository
        from lares.keyring import KEY_SUFFIX, Keyring

        directory = tempfile.mkdtemp(prefix="lares-rotate-cli-")
        self.addCleanup(shutil.rmtree, directory, True)
        keys = os.path.join(directory, "keys")
        os.makedirs(keys, mode=0o700)
        path = os.path.join(directory, "cli.db")
        key_path = os.path.join(keys, "acme" + KEY_SUFFIX)
        with open(key_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "key_id": "kid-1",
                    "key": base64.b64encode(os.urandom(32)).decode("ascii"),
                    "created_at": 1.0,
                },
                handle,
            )
        os.chmod(key_path, 0o600)
        env = {
            "LARES_DATABASE_URL": "sqlite:///" + path,
            "LARES_AT_REST": "seal",
            "LARES_CIPHER": "aead",
            "LARES_KEY_DIR": keys,
        }
        with mock.patch.dict(os.environ, env, clear=False):
            repository = build_repository(Config.from_env())
            repository.save_character(
                {"id": "char_1", "name": "Aurelia", "card": {}, "created_at": 1.0}
            )
            repository.save_conversation(conversation("conv_1", "acme"))
            repository.append_message(message("msg_1", "conv_1", "tea"))
            repository.close()

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(
                    main(
                        [
                            "crypto", "rotate", "--tenant", "acme",
                            "--no-rekey", "--key-id", "kid-2", "--json",
                        ]
                    ),
                    0,
                )
            rotated = json.loads(out.getvalue())
            self.assertEqual(rotated["key_id"], "kid-2")
            self.assertNotIn("rekey", rotated)
            raw = SqliteRepository(path)
            self.addCleanup(raw.close)
            row = raw._fetchone("SELECT text FROM messages WHERE id = ?", ("msg_1",))
            self.assertEqual(aead_key_id(row["text"]), "kid-1")
            repository = build_repository(Config.from_env())
            self.assertEqual(
                [item["text"] for item in repository.list_messages("conv_1")],
                ["tea"],
            )
            repository.close()

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(
                    main(
                        [
                            "crypto", "rekey", "--tenant", "acme", "--json",
                        ]
                    ),
                    0,
                )
            self.assertEqual(json.loads(out.getvalue())["messages"], 1)
            row = raw._fetchone("SELECT text FROM messages WHERE id = ?", ("msg_1",))
            self.assertEqual(aead_key_id(row["text"]), "kid-2")

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(
                    main(
                        [
                            "crypto", "rotate", "--tenant", "acme",
                            "--key-id", "kid-3", "--json",
                        ]
                    ),
                    0,
                )
            report = json.loads(out.getvalue())
            self.assertEqual(report["rekey"]["messages"], 1)
            row = raw._fetchone("SELECT text FROM messages WHERE id = ?", ("msg_1",))
            self.assertEqual(aead_key_id(row["text"]), "kid-3")

            err = io.StringIO()
            with mock.patch.dict(
                os.environ, {"LARES_AT_REST": "off"}, clear=False
            ), redirect_stderr(err):
                self.assertEqual(
                    main(
                        [
                            "crypto", "rotate", "--tenant", "acme",
                            "--key-id", "kid-4",
                        ]
                    ),
                    2,
                )
            self.assertIn("needs LARES_AT_REST=seal", err.getvalue())
            row = raw._fetchone("SELECT text FROM messages WHERE id = ?", ("msg_1",))
            self.assertEqual(aead_key_id(row["text"]), "kid-3")

            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(
                    main(
                        [
                            "crypto", "rotate", "--tenant", "acme",
                            "--batch", "0",
                        ]
                    ),
                    2,
                )
            self.assertIn("--batch must be positive", err.getvalue())
            self.assertEqual(Keyring(keys).load("acme").key_id, "kid-3")

            err = io.StringIO()
            with mock.patch.dict(
                os.environ, {"LARES_CIPHER": "dev"}, clear=False
            ), redirect_stderr(err):
                self.assertEqual(
                    main(
                        [
                            "crypto", "rotate", "--tenant", "acme",
                            "--key-id", "kid-4",
                        ]
                    ),
                    2,
                )
            self.assertIn("LARES_INSECURE_KEYS", err.getvalue())
            self.assertEqual(Keyring(keys).load("acme").key_id, "kid-3")

            err = io.StringIO()
            with mock.patch(
                "lares.rekey.rekey", side_effect=RuntimeError("disk full")
            ), redirect_stderr(err):
                self.assertEqual(
                    main(
                        [
                            "crypto", "rotate", "--tenant", "acme",
                            "--key-id", "kid-4",
                        ]
                    ),
                    1,
                )
            self.assertIn("rotated acme to key kid-4", err.getvalue())
            self.assertIn("lares crypto rekey --tenant acme", err.getvalue())
            self.assertEqual(Keyring(keys).load("acme").key_id, "kid-4")

    def test_the_rekey_cli_refuses_bad_arguments_and_closes_the_raw_handle(self):
        from lares import factory
        from lares.cli import main

        directory = tempfile.mkdtemp(prefix="lares-rekey-cli-")
        self.addCleanup(shutil.rmtree, directory, True)
        keys = os.path.join(directory, "keys")
        os.makedirs(keys, mode=0o700)
        path = os.path.join(directory, "cli.db")
        env = {
            "LARES_DATABASE_URL": "sqlite:///" + path,
            "LARES_AT_REST": "seal",
            "LARES_CIPHER": "aead",
            "LARES_KEY_DIR": keys,
        }
        with mock.patch.dict(os.environ, env, clear=False):
            for batch in ("0", "-1"):
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(
                        main(
                            [
                                "crypto", "rekey", "--tenant", "acme",
                                "--batch", batch,
                            ]
                        ),
                        2,
                    )
                self.assertIn("--batch must be positive", err.getvalue())

            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(
                    main(["crypto", "rekey", "--tenant", "../bad"]), 2
                )
            self.assertIn("tenant id must be", err.getvalue())

            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                main(["crypto", "rekey"])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--tenant", err.getvalue())

            original = factory.build_raw_repository
            opened = []

            def capture(config, **kwargs):
                repository = original(config, **kwargs)
                opened.append(repository)
                return repository

            err = io.StringIO()
            with mock.patch.dict(
                os.environ, {"LARES_CIPHER": "dev"}, clear=False
            ), mock.patch(
                "lares.factory.build_raw_repository", side_effect=capture
            ), redirect_stderr(err):
                self.assertEqual(
                    main(["crypto", "rekey", "--tenant", "acme"]), 2
                )
            self.assertIn("LARES_INSECURE_KEYS", err.getvalue())
            self.assertEqual(len(opened), 1)
            with self.assertRaises(sqlite3.ProgrammingError):
                opened[0]._connection.execute("SELECT 1")

    def test_an_erased_conversation_is_not_resurrected(self):
        self.seed()
        self.keyring.rotate("acme", key_id="kid-new")
        self.writer.hard_delete_user_data("u1")
        report = self.run_rekey()
        self.assertEqual(report["messages"], 0)
        self.assertEqual(report["traces"], 0)
        self.assertEqual(self.raw.list_messages("conv_1"), [])


if __name__ == "__main__":
    unittest.main()
