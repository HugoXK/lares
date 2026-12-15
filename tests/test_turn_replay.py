"""#56: read-only ``replay show`` over a stored turn record."""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from lares import cli
from lares.repository import SqliteRepository
from lares.service import App
from lares.turn_bundle import (
    MANIFEST_FILE,
    SIGNATURE_FILE,
    TURN_FILE,
    BundleError,
    load_key,
    verify_bundle,
    write_bundle,
)
from lares.turn_replay import (
    EXIT_DIFFERENT,
    EXIT_UNUSABLE,
    ReplayRunError,
    TurnRefError,
    diff_report,
    integrity,
    parse_turn_ref,
    prompt_messages,
    record_report,
    render_diff,
    render_record,
    run_turn_replay,
)
from lares.usage import publish_leaf_usage
from tests.test_app import make_app


def _record(**overrides):
    record = {
        "tenant_id": "default",
        "conversation_id": "conv_1",
        "turn": 2,
        "character_id": "lar_1",
        "prompt_text": '[{"role":"user","content":"hello"}]',
        "prompt_hash": "",
        "output_text": "hi",
        "output_hash": "",
        "retrieval": [{"memory_id": "mem_1"}],
        "params": {"model": "reference"},
        "usage": {"calls": 1},
        "redacted": True,
        "created_at": 1_700_000_000.0,
    }
    record.update(overrides)
    record["prompt_hash"] = record.get("prompt_hash") or hashlib.sha256(
        record["prompt_text"].encode("utf-8")
    ).hexdigest()
    record["output_hash"] = record.get("output_hash") or hashlib.sha256(
        record["output_text"].encode("utf-8")
    ).hexdigest()
    return record


class TurnRecordViewTests(unittest.TestCase):
    def test_integrity_accepts_the_stored_hashes(self):
        self.assertEqual(
            integrity(_record()),
            {"prompt": True, "output": True, "ok": True},
        )

    def test_integrity_flags_an_edited_prompt(self):
        record = _record()
        record["prompt_text"] = '[{"role":"user","content":"changed"}]'
        check = integrity(record)
        self.assertFalse(check["prompt"])
        self.assertTrue(check["output"])
        self.assertFalse(check["ok"])

    def test_prompt_messages_tolerates_a_non_message_prompt(self):
        self.assertEqual(prompt_messages(_record(prompt_text="not json")), [])
        self.assertEqual(prompt_messages(_record(prompt_text='{"a": 1}')), [])

    def test_render_shows_every_message_and_the_output(self):
        rendered = render_record(record_report(_record()))
        self.assertIn("turn        conv_1:2", rendered)
        self.assertIn("integrity   prompt ok  output ok", rendered)
        self.assertIn("[0] user", rendered)
        self.assertIn("hello", rendered)
        self.assertIn("output\n  hi", rendered)

    def test_json_report_carries_the_record_the_check_and_the_messages(self):
        report = record_report(_record())
        payload = json.loads(render_record(report, as_json=True))
        self.assertEqual(payload["record"]["conversation_id"], "conv_1")
        self.assertTrue(payload["integrity"]["ok"])
        self.assertEqual(payload["messages"][0]["content"], "hello")


class TurnDiffTests(unittest.TestCase):
    def test_parse_turn_ref_rejects_a_missing_or_non_positive_turn(self):
        self.assertEqual(parse_turn_ref("conv:3"), ("conv", 3))
        for value in ("conv", "conv:0", "conv:x", ":2"):
            with self.subTest(value=value), self.assertRaises(TurnRefError):
                parse_turn_ref(value)

    def test_a_changed_prompt_names_the_first_message(self):
        changed = _record(
            prompt_text='[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"}]'
        )
        report = diff_report(_record(), changed)
        self.assertEqual(report["changed"], ["prompt"])
        section = report["sections"][1]
        self.assertEqual(section["first_difference"], 1)
        self.assertIn("messages 1 -> 2", render_diff(report))

    def test_a_retrieval_reorder_is_reported_as_reordered(self):
        changed = _record(retrieval=[{"memory_id": "mem_2"}, {"memory_id": "mem_1"}])
        report = diff_report(_record(retrieval=[{"memory_id": "mem_1"}, {"memory_id": "mem_2"}]), changed)
        section = report["sections"][2]
        self.assertTrue(section["changed"])
        self.assertTrue(section["reordered"])

    def test_params_and_output_report_their_exact_delta(self):
        before = _record()
        after = _record(params={"model": "other"}, output_text="no")
        report = diff_report(before, after)
        self.assertEqual(report["changed"], ["params", "output"])
        self.assertIn("params      changed  keys model", render_diff(report))
        self.assertIn("first difference at offset 0", render_diff(report))


class ReplayRunTests(unittest.TestCase):
    def setUp(self):
        self.app, _character, self.conversation = make_app()
        self.app.post_message(self.conversation["id"], {"text": "I prefer tea."})
        self.app.post_message(self.conversation["id"], {"text": "What do I drink?"})
        self.repo = self.app.repo

    def _run(self, **kwargs):
        return run_turn_replay(
            self.repo, self.conversation["id"], 2, tenant_id="default", **kwargs
        )

    def test_stub_replay_reconstructs_the_prompt_and_output(self):
        report = self._run()
        self.assertTrue(report["prompt_matches"])
        self.assertTrue(report["output_matches"])
        self.assertEqual(report["missing_memories"], [])

    def test_two_stub_replays_produce_identical_output_and_usage(self):
        first = self._run()
        second = self._run()
        self.assertEqual(first["output"], second["output"])
        self.assertEqual(first["usage"], second["usage"])

    def test_the_record_s_own_budget_wins_over_the_caller_s(self):
        # #700 CR: the prompt is rebuilt from the knobs the record carries, so a
        # caller with today's configuration cannot turn a config change into
        # drift. ``budget_tokens=1`` would shred the stored prompt if it won.
        report = self._run(budget_tokens=1)
        self.assertTrue(report["prompt_matches"])

    def test_default_replay_writes_nothing(self):
        before = (
            len(self.repo.list_messages(self.conversation["id"])),
            len(self.repo.list_memories(tenant_id="default")),
            len(self.repo.list_events(limit=1000)),
            len(self.repo.list_jobs(limit=1000)),
        )
        self._run()
        after = (
            len(self.repo.list_messages(self.conversation["id"])),
            len(self.repo.list_memories(tenant_id="default")),
            len(self.repo.list_events(limit=1000)),
            len(self.repo.list_jobs(limit=1000)),
        )
        self.assertEqual(before, after)

    def test_commit_writes_one_event_with_the_turn_id(self):
        before = len(self.repo.list_events(limit=1000))
        report = self._run(commit=True)
        events = self.repo.list_events(limit=1000)
        self.assertEqual(len(events), before + 1)
        self.assertEqual(events[0]["type"], "replay.committed")
        self.assertEqual(
            events[0]["payload"]["turn_id"], self.repo.get_turn_record(
                self.conversation["id"], 2
            )["id"]
        )
        self.assertEqual(report["event_id"], events[0]["id"])

    def test_real_replay_requires_commit(self):
        with self.assertRaises(ReplayRunError):
            self._run(model="real", gateway=object())

    def test_real_commit_records_provider_usage(self):
        class Gateway:
            name = "fake"
            model = "fake-model"

            def reply(self, spec, memories, user_text, history=()):
                publish_leaf_usage(
                    self, "fake-model", {"prompt_tokens": 5, "completion_tokens": 2}
                )
                return "a different reply"

        report = self._run(model="real", commit=True, gateway=Gateway())
        self.assertEqual(report["output"], "a different reply")
        self.assertFalse(report["output_matches"])
        self.assertEqual(report["usage"]["prompt_tokens"], 5)
        self.assertEqual(report["usage"]["model"], "fake-model")
        self.assertTrue(report["event_id"])

    def test_a_missing_relic_is_named_and_fails_the_prompt_check(self):
        record = dict(self.repo.get_turn_record(self.conversation["id"], 2))
        record["retrieval"] = [{"memory_id": "mem_missing"}]
        self.repo.save_turn_record(record)
        report = self._run()
        self.assertEqual(report["missing_memories"], ["mem_missing"])
        self.assertFalse(report["prompt_matches"])


class TurnBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.key = b"bundle-key-0123456789"
        self.record = _record(
            tenant_id="tenant_secret",
            user_id="user_secret",
            prompt_text='[{"role":"system","content":"[canary]"},{"role":"user","content":"hello"}]',
        )

    def test_bundle_is_allowlisted_signed_and_verifies(self):
        report = write_bundle(self.record, self.tmp.name, key=self.key)
        payload = report["payload"]
        self.assertEqual(report["manifest"]["counts"]["messages"], 2)
        rendered = json.dumps(payload)
        self.assertNotIn("user_secret", rendered)
        self.assertNotIn("tenant_secret", rendered)
        self.assertEqual(payload["prompt"][0]["content"], "[canary]")
        with self.assertRaisesRegex(BundleError, "signature"):
            verify_bundle(self.tmp.name, key=b"different-key-1234")
        cut = write_bundle(
            dict(self.record, output_text="x" * 5000),
            self.tmp.name, key=self.key, force=True,
        )
        self.assertTrue(cut["manifest"]["truncated"]["output"])

    def test_a_non_ascii_signature_file_is_a_mismatch_not_a_crash(self):
        write_bundle(self.record, self.tmp.name, key=self.key)
        with open(os.path.join(self.tmp.name, SIGNATURE_FILE), "wb") as handle:
            handle.write("hmac-sha256:\u00e9-not-hex\n".encode("utf-8"))
        with self.assertRaisesRegex(BundleError, "signature"):
            verify_bundle(self.tmp.name, key=self.key)

    def test_a_mangled_hex_key_is_refused_instead_of_silently_reinterpreted(self):
        with mock.patch.dict(
            os.environ, {"LARES_BUNDLE_SIGNING_KEY": "deadbee"}, clear=False
        ):
            with self.assertRaisesRegex(BundleError, "hex"):
                load_key()

    def test_force_clears_the_target_instead_of_leaving_stale_files(self):
        stale = os.path.join(self.tmp.name, "stale.txt")
        with open(stale, "w", encoding="utf-8") as handle:
            handle.write("left over")
        write_bundle(self.record, self.tmp.name, key=self.key, force=True)
        self.assertFalse(os.path.exists(stale))
        self.assertEqual(
            sorted(os.listdir(self.tmp.name)),
            sorted([MANIFEST_FILE, SIGNATURE_FILE, TURN_FILE]),
        )

    def test_writing_does_not_follow_a_symlink_planted_in_the_target(self):
        outside = os.path.join(self.tmp.name, "..", "outside.txt")
        outside = os.path.abspath(outside)
        self.addCleanup(lambda: os.path.exists(outside) and os.unlink(outside))
        with open(outside, "w", encoding="utf-8") as handle:
            handle.write("do not touch")
        bundle = os.path.join(self.tmp.name, "bundle")
        os.mkdir(bundle)
        os.symlink(outside, os.path.join(bundle, MANIFEST_FILE))
        write_bundle(self.record, bundle, key=self.key, force=True)
        with open(outside, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "do not touch")


class ReplayShowCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lares.db")
        self.env = {
            "LARES_DATABASE_URL": "sqlite:///" + self.path,
            "LARES_BUNDLE_SIGNING_KEY": "00" * 16,
        }
        repository = SqliteRepository(self.path)
        app = App(repository=repository)
        character = app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        conversation = app.create_conversation({"character_id": character["id"]})
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        self.conversation_id = conversation["id"]
        repository.close()

    def _run(self, argv):
        buffer = io.StringIO()
        errors = io.StringIO()
        with patch.dict(os.environ, self.env, clear=False), contextlib.redirect_stdout(
            buffer
        ), contextlib.redirect_stderr(errors):
            code = cli.main(argv)
        self.errors = errors.getvalue()
        return code, buffer.getvalue()

    def _tamper(self, prompt_text):
        repository = SqliteRepository(self.path)
        try:
            repository._execute(
                "UPDATE turn_records SET prompt_text = ? "
                "WHERE conversation_id = ? AND turn = ?",
                (prompt_text, self.conversation_id, 1),
            )
        finally:
            repository.close()

    def test_show_renders_the_recorded_turn(self):
        code, output = self._run(
            ["replay", "show", self.conversation_id, "1"]
        )
        self.assertEqual(code, 0, self.errors)
        self.assertIn("turn        {}:1".format(self.conversation_id), output)
        self.assertIn("integrity   prompt ok  output ok", output)
        self.assertIn("[1] user", output)
        self.assertIn("I prefer tea.", output)
        self.assertIn("output", output)

    def test_show_json_is_machine_readable(self):
        code, output = self._run(
            ["replay", "show", self.conversation_id, "1", "--json"]
        )
        self.assertEqual(code, 0, self.errors)
        payload = json.loads(output)
        self.assertEqual(payload["record"]["conversation_id"], self.conversation_id)
        self.assertTrue(payload["integrity"]["ok"])
        self.assertEqual(payload["messages"][-1]["content"], "I prefer tea.")

    def test_show_missing_turn_exits_2(self):
        code, _output = self._run(
            ["replay", "show", self.conversation_id, "99"]
        )
        self.assertEqual(code, 2)
        self.assertIn("turn not found", self.errors)

    def test_show_detects_an_edited_record(self):
        self._tamper('[{"role":"user","content":"edited"}]')
        code, output = self._run(
            ["replay", "show", self.conversation_id, "1"]
        )
        self.assertEqual(code, EXIT_UNUSABLE)
        self.assertIn("prompt MISMATCH", output)
        self.assertIn("stored hashes do not match", self.errors)

    def test_show_does_not_serve_a_foreign_tenant(self):
        code, _output = self._run(
            ["replay", "show", self.conversation_id, "1", "--tenant", "other"]
        )
        self.assertEqual(code, 2)
        self.assertIn("turn not found", self.errors)

    def test_diff_reports_an_identical_turn(self):
        ref = "{}:1".format(self.conversation_id)
        code, output = self._run(["replay", "diff", ref, ref])
        self.assertEqual(code, 0, self.errors)
        self.assertIn("result      identical", output)

    def test_diff_reports_a_persona_only_change(self):
        repository = SqliteRepository(self.path)
        try:
            clone = dict(repository.get_turn_record(self.conversation_id, 1))
            clone["conversation_id"] = "conv_clone"
            clone["persona_version"] = "v2"
            repository.save_turn_record(clone)
        finally:
            repository.close()
        code, output = self._run(
            [
                "replay",
                "diff",
                "{}:1".format(self.conversation_id),
                "conv_clone:1",
            ]
        )
        self.assertEqual(code, EXIT_DIFFERENT, self.errors)
        self.assertIn("result      different (persona)", output)

    def test_diff_missing_and_malformed_refs_exit_2(self):
        code, _output = self._run(
            ["replay", "diff", "{}:99".format(self.conversation_id), "{}:1".format(self.conversation_id)]
        )
        self.assertEqual(code, 2)
        self.assertIn("turn not found", self.errors)
        code, _output = self._run(["replay", "diff", "missing", "also-missing"])
        self.assertEqual(code, 2)
        self.assertIn("CONVERSATION_ID:TURN", self.errors)

    def test_diff_refuses_a_tampered_record(self):
        self._tamper('[{"role":"user","content":"edited"}]')
        ref = "{}:1".format(self.conversation_id)
        code, output = self._run(["replay", "diff", ref, ref])
        self.assertEqual(code, EXIT_UNUSABLE)
        self.assertIn("identical", output)
        self.assertIn("stored hashes do not match", self.errors)

    def test_run_stub_replays_the_turn(self):
        code, output = self._run(["replay", "run", self.conversation_id, "1"])
        self.assertEqual(code, 0, self.errors)
        self.assertIn("prompt      match", output)
        self.assertIn("output      match", output)

    def test_run_json_carries_the_match_flags(self):
        code, output = self._run(
            ["replay", "run", self.conversation_id, "1", "--json"]
        )
        self.assertEqual(code, 0, self.errors)
        payload = json.loads(output)
        self.assertTrue(payload["prompt_matches"])
        self.assertTrue(payload["output_matches"])
        self.assertFalse(payload["committed"])

    def test_run_real_without_commit_exits_2(self):
        code, _output = self._run(
            ["replay", "run", self.conversation_id, "1", "--model", "real"]
        )
        self.assertEqual(code, 2)
        self.assertIn("requires --commit", self.errors)

    def test_run_commit_writes_the_event(self):
        code, output = self._run(
            ["replay", "run", self.conversation_id, "1", "--commit"]
        )
        self.assertEqual(code, 0, self.errors)
        self.assertIn("event       evt_", output)
        repository = SqliteRepository(self.path)
        try:
            events = repository.list_events(limit=10)
        finally:
            repository.close()
        self.assertEqual(events[0]["type"], "replay.committed")

    def test_bundle_writes_and_verify_reads_it(self):
        out = os.path.join(self.tmp.name, "bundle")
        code, output = self._run(
            ["replay", "bundle", self.conversation_id, "1", "--out", out]
        )
        self.assertEqual(code, 0, self.errors)
        self.assertIn("signature   ok", output)
        code, output = self._run(["replay", "verify", out, "--json"])
        self.assertEqual(code, 0, self.errors)
        self.assertTrue(json.loads(output)["manifest"]["redacted"])
        turn = Path(out) / TURN_FILE
        turn.write_text(turn.read_text().replace("tea", "coffee"))
        code, _output = self._run(["replay", "verify", out])
        self.assertEqual(code, 2)
        self.assertIn("signed hash", self.errors)

    def test_a_non_ascii_signature_is_a_clean_mismatch_at_the_cli(self):
        out = os.path.join(self.tmp.name, "bundle")
        code, _output = self._run(
            ["replay", "bundle", self.conversation_id, "1", "--out", out]
        )
        self.assertEqual(code, 0, self.errors)
        with open(os.path.join(out, SIGNATURE_FILE), "wb") as handle:
            handle.write("hmac-sha256:\u00e9\n".encode("utf-8"))
        code, _output = self._run(["replay", "verify", out])
        self.assertEqual(code, 2)
        self.assertIn("signature", self.errors)
        self.assertNotIn("Traceback", self.errors)

    def test_bundle_refuses_a_missing_turn_or_a_missing_key(self):
        out = os.path.join(self.tmp.name, "bundle")
        code, _output = self._run(
            ["replay", "bundle", self.conversation_id, "99", "--out", out]
        )
        self.assertEqual(code, 2)
        self.assertIn("turn not found", self.errors)
        key = self.env.pop("LARES_BUNDLE_SIGNING_KEY")
        try:
            code, _output = self._run(
                ["replay", "bundle", self.conversation_id, "1", "--out", out]
            )
        finally:
            self.env["LARES_BUNDLE_SIGNING_KEY"] = key
        self.assertEqual(code, 2)
        self.assertIn("no bundle key", self.errors)

    def test_bundle_refuses_a_tampered_record(self):
        self._tamper('[{"role":"user","content":"edited"}]')
        out = os.path.join(self.tmp.name, "bundle")
        code, _output = self._run(
            ["replay", "bundle", self.conversation_id, "1", "--out", out]
        )
        self.assertEqual(code, EXIT_UNUSABLE)
        self.assertIn("refusing to sign", self.errors)

    def test_replay_without_a_target_exits_2(self):
        code, _output = self._run(["replay"])
        self.assertEqual(code, 2)
        self.assertIn("--fixtures", self.errors)


if __name__ == "__main__":
    unittest.main()
