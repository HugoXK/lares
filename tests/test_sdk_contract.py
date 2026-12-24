"""The generated SDK drives the real service, not a mock of itself.

The bulk of the contract runs through ``App.dispatch`` in process: no
``lares serve`` subprocess, no new dependency. One test starts the real HTTP
server for ``/metrics`` and request-id propagation, and one end-to-end test
starts ``python -m lares serve`` to prove the default transport works.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdks" / "python"))

from lares_sdk import (  # noqa: E402
    LaresApiError,
    LaresClient,
    Response,
    iter_chat,
)

from lares.server import LaresServer  # noqa: E402
from lares.service import App  # noqa: E402

TOKEN = "sdk-contract-token"
SECRET = "sdk-contract-secret"


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "gen_sdk_contract", ROOT / "scripts" / "gen_sdk.py"
    )
    if spec is None or spec.loader is None:
        raise AssertionError("cannot load scripts/gen_sdk.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


class DispatchTransport:
    """Adapt ``App.dispatch`` to the SDK transport protocol."""

    def __init__(self, app: App) -> None:
        self.app = app
        self.calls: List[Any] = []

    def request(self, method, path, *, headers=None, body=None, timeout=None):
        self.calls.append((method, path))
        status, payload = self.app.dispatch(
            method, path, body, dict(headers or {})
        )
        return Response(
            status=status,
            headers={"Content-Type": "application/json"},
            body=json.dumps(payload).encode("utf-8"),
        )


def make_app():
    app = App(token=TOKEN, auth_secret=SECRET)
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "personality": "Warm.",
            "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
        }
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    for text in (
        "I prefer tea over coffee.",
        "I keep a notebook by the window.",
        "My sister is Ada.",
    ):
        app.post_message(conversation["id"], {"text": text})
    return app, character, conversation


class InProcessContractTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()
        # `post_characters_by_character_id_memories` cites a turn number, and a
        # turn number only means something once a turn exists.
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer jasmine tea."}
        )
        self.transport = DispatchTransport(self.app)
        self.client = LaresClient(
            base_url="http://in-process", transport=self.transport, token=TOKEN
        )
        self.memory_ids = [
            memory.id
            for memory in self.app.repo.list_memories(
                self.character["id"], "main"
            )
            if memory.status == "active"
        ]
        self.assertGreaterEqual(len(self.memory_ids), 3)
        self.turn_id = f"{self.conversation['id']}:2"
        # #33 P30a: a scene turn is a generated operation, so the contract
        # needs a scene with one cast member.
        self.app.repo.save_scene(
            {
                "id": "scene_sdk",
                "conversation_id": self.conversation["id"],
                "turn_policy": "round_robin",
                "created_at": 1.0,
            }
        )
        self.app.repo.join_scene("scene_sdk", self.character["id"], "lead", 2.0)
        control = self.app.repo.list_persona_versions(self.character["id"])[0]
        treatment = self.app.repo.save_persona_version(
            character_id=self.character["id"], spec={"voice": "warm"})
        self.experiment_body = {"name": "sdk", "arms": [
            {"name": "control", "persona_version_id": control["id"]},
            {"name": "treatment", "persona_version_id": treatment["id"]}]}

    def _calls(self) -> Dict[str, Any]:
        c = self.client
        character_id = self.character["id"]
        conversation_id = self.conversation["id"]
        memory_id = self.memory_ids[0]
        corrected_id = self.memory_ids[1]
        deleted_id = self.memory_ids[2]
        replay_job = self.app.repo.enqueue_job(
            {"type": "noop", "payload": {}, "tenant_id": "default"}
        )
        replay_job_id = str(replay_job["id"])
        persona_version_id = self.app.repo.list_persona_versions(
            character_id
        )[-1]["id"]
        approval = self.app.repo.save_memory_approval(
            {
                "tenant_id": "default",
                "character_id": character_id,
                "tool": "write",
                "payload": {
                    "character_id": character_id,
                    "conversation_id": conversation_id,
                    "source_turn": 1,
                    "kind": "fact",
                    "text": "tea",
                },
            }
        )
        world = self.app.repo.save_world(
            {"id": "wld_sdk", "tenant_id": "default", "name": "Ashfall"}
        )
        self.app.repo.save_world_fact(
            {
                "id": "wfact_sdk",
                "world_id": world["id"],
                "fact": "The river is frozen.",
                "visibility": "public",
                "valid_from": 0.0,
                "valid_to": None,
            },
            tenant_id="default",
        )
        # #886 P37b: the static token's principal is ``service`` in the
        # default tenant; the inbox calls below walk read -> snooze -> dismiss
        # on this one row so each transition is legal.
        self.app.repo.save_inbox_item(
            {
                "id": "inb_sdk",
                "decision_id": "dec_sdk",
                "tenant_id": "default",
                "user_id": "service",
                "character_id": character_id,
                "created_at": 1000.0,
            }
        )
        return {
            "get_health": lambda: c.get_health(),
            "get_ready": lambda: c.get_ready(),
            "get_openapi_json": lambda: c.get_openapi_json(),
            "post_auth_session": lambda: c.post_auth_session(
                body={"user_id": "keeper"}
            ),
            "get_auth_me": lambda: c.get_auth_me(),
            "get_admin_stats": lambda: c.get_admin_stats(),
            "get_characters": lambda: c.get_characters(),
            "post_characters": lambda: c.post_characters(body={"name": "Beatrice"}),
            "patch_characters_by_character_id": (
                lambda: c.patch_characters_by_character_id(
                    character_id=character_id, body={"description": "Keeper of the house."}
                )
            ),
            "get_characters_by_character_id": lambda: c.get_characters_by_character_id(
                character_id=character_id
            ),
            "post_characters_by_character_id_experiments": lambda: c.post_characters_by_character_id_experiments(character_id=character_id, body=self.experiment_body),
            "get_characters_by_character_id_experiments": lambda: c.get_characters_by_character_id_experiments(character_id=character_id),
            "get_characters_by_character_id_experiments_by_experiment_name_exposures": (
                lambda: c.get_characters_by_character_id_experiments_by_experiment_name_exposures(
                    character_id=character_id, experiment_name="sdk"
                )
            ),
            "get_characters_by_character_id_memories": (
                lambda: c.get_characters_by_character_id_memories(
                    character_id=character_id
                )
            ),
            "post_scenes_by_scene_id_turns": (
                lambda: c.post_scenes_by_scene_id_turns(
                    scene_id="scene_sdk", body={"text": "Good evening."}
                )
            ),
            "get_conversations": lambda: c.get_conversations(),
            "post_conversations": lambda: c.post_conversations(
                body={"character_id": character_id}
            ),
            "get_conversations_by_conversation_id": (
                lambda: c.get_conversations_by_conversation_id(
                    conversation_id=conversation_id
                )
            ),
            "get_conversations_by_conversation_id_messages": (
                lambda: c.get_conversations_by_conversation_id_messages(
                    conversation_id=conversation_id
                )
            ),
            "post_conversations_by_conversation_id_messages": (
                lambda: c.post_conversations_by_conversation_id_messages(
                    conversation_id=conversation_id,
                    body={"text": "What do I keep by the window?"},
                )
            ),
            "post_conversations_by_conversation_id_regenerate": (
                lambda: c.post_conversations_by_conversation_id_regenerate(
                    conversation_id=conversation_id
                )
            ),
            "post_characters_by_character_id_persona_upgrade": (
                lambda: c.post_characters_by_character_id_persona_upgrade(
                    character_id=character_id,
                    body={"persona_version_id": persona_version_id},
                )
            ),
            "post_conversations_by_conversation_id_persona": (
                lambda: c.post_conversations_by_conversation_id_persona(
                    conversation_id=conversation_id,
                    body={"persona_version_id": persona_version_id},
                )
            ),
            "post_conversations_by_conversation_id_branch": (
                lambda: c.post_conversations_by_conversation_id_branch(
                    conversation_id=conversation_id
                )
            ),
            "patch_memories_by_memory_id": lambda: c.patch_memories_by_memory_id(
                memory_id=corrected_id, body={"text": "I prefer green tea."}
            ),
            "delete_memories_by_memory_id": lambda: c.delete_memories_by_memory_id(
                memory_id=deleted_id
            ),
            "post_memories_by_memory_id_pin": (
                lambda: c.post_memories_by_memory_id_pin(memory_id=memory_id)
            ),
            "post_memories_by_memory_id_unpin": (
                lambda: c.post_memories_by_memory_id_unpin(memory_id=memory_id)
            ),
            "get_memories_by_memory_id_provenance": (
                lambda: c.get_memories_by_memory_id_provenance(memory_id=memory_id)
            ),
            "get_relationships_by_character_id": (
                lambda: c.get_relationships_by_character_id(
                    character_id=character_id, user_id="keeper"
                )
            ),
            "post_proactive_decide": lambda: c.post_proactive_decide(
                body={"candidates": [{"kind": "check_in"}]}
            ),
            "get_proactive": lambda: c.get_proactive(character_id=character_id),
            "get_events": lambda: c.get_events(),
            "get_inbox": lambda: c.get_inbox(),
            "post_inbox_by_id_read": lambda: c.post_inbox_by_id_read(
                id="inb_sdk"
            ),
            "post_inbox_by_id_snooze": lambda: c.post_inbox_by_id_snooze(
                id="inb_sdk", body={"until": time.time() + 3600}
            ),
            "post_inbox_by_id_dismiss": lambda: c.post_inbox_by_id_dismiss(
                id="inb_sdk"
            ),
            "get_worlds_by_world_id_facts": lambda: c.get_worlds_by_world_id_facts(
                world_id=world["id"]
            ),
            "post_billing_subscribe": lambda: c.post_billing_subscribe(
                body={"user_id": "keeper", "plan": "plus"}
            ),
            "post_billing_coins": lambda: c.post_billing_coins(
                body={"user_id": "keeper", "amount": 1.0}
            ),
            "get_billing_subscription_by_user_id": (
                lambda: c.get_billing_subscription_by_user_id(user_id="keeper")
            ),
            "post_moderation_report": lambda: c.post_moderation_report(
                body={"content_type": "message", "content_id": "msg_1"}
            ),
            "post_moderation_block": lambda: c.post_moderation_block(
                body={"user_id": "keeper", "target_id": "spammer"}
            ),
            "get_moderation_logs": lambda: c.get_moderation_logs(),
            "get_dsar_by_user_id_export": lambda: c.get_dsar_by_user_id_export(
                user_id="keeper"
            ),
            "post_dsar_by_user_id_erase": lambda: c.post_dsar_by_user_id_erase(
                user_id="erase-me"
            ),
            "get_turns_by_turn_id_trace": lambda: c.get_turns_by_turn_id_trace(
                turn_id=self.turn_id
            ),
            "get_turns_by_turn_id_retrieval": (
                lambda: c.get_turns_by_turn_id_retrieval(turn_id=self.turn_id)
            ),
            "post_maintenance_run": lambda: c.post_maintenance_run(),
            "post_maintenance_schedule": lambda: c.post_maintenance_schedule(
                body={"delay": 0}
            ),
            "post_conversations_by_conversation_id_rollback": (
                lambda: c.post_conversations_by_conversation_id_rollback(
                    conversation_id=conversation_id, body={"to_turn": 0}
                )
            ),
            "post_retrieve": lambda: c.post_retrieve(
                body={"character_id": character_id, "query": "tea"}
            ),
            "post_tools_memory_search": lambda: c.post_tools_memory_search(
                body={"character_id": character_id, "query": "tea"}
            ),
            "post_tools_memory_write": lambda: c.post_tools_memory_write(
                body={"character_id": character_id, "kind": "fact", "text": "tea"}
            ),
            "post_tools_approvals_by_id": lambda: c.post_tools_approvals_by_id(
                id=approval["id"], body={"status": "denied"}
            ),
            "post_tools_memory_correct": lambda: c.post_tools_memory_correct(
                body={"memory_id": memory_id, "text": "I prefer oolong tea."}
            ),
            "post_tools_memory_forget": lambda: c.post_tools_memory_forget(
                body={"memory_id": memory_id}
            ),
            "post_safety_screen": lambda: c.post_safety_screen(
                body={"text": "hello there"}
            ),
            "post_characters_by_character_id_memories": (
                lambda: c.post_characters_by_character_id_memories(
                    character_id=character_id,
                    body={
                        "kind": "preference",
                        "text": "I prefer jasmine tea.",
                        "source_turn_id": 1,
                        "source_id": "msg_1",
                    },
                )
            ),
            "post_chat_completions": lambda: c.post_chat_completions(
                body={
                    "model": "lares:" + character_id,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "metadata": {"conversation_id": conversation_id},
                }
            ),
            "post_memories_bulk_preview": self._bulk_preview_call,
            "patch_memories_bulk": self._bulk_patch_call,
            "delete_memories_bulk": self._bulk_delete_call,
            "post_memories_do_not_remember": self._pattern_add_call,
            "get_memories_do_not_remember": self._pattern_list_call,
            "delete_memories_do_not_remember_by_pattern_id": self._pattern_delete_call,
            "post_memories_forget_topic_preview": self._forget_preview_call,
            "post_memories_forget_topic": self._forget_apply_call,
            "post_memories_undo": self._undo_call,
            # #67: the admin console's six operations. The replay call is
            # a dry-run on a queued job, so the contract exercises the
            # route without mutating what the earlier calls built.
            "get_admin_tenants": lambda: c.get_admin_tenants(),
            "get_admin_tenants_by_tenant_id": (
                lambda: c.get_admin_tenants_by_tenant_id(tenant_id="default")
            ),
            "get_admin_jobs": lambda: c.get_admin_jobs(),
            "get_admin_jobs_by_job_id": (
                lambda: c.get_admin_jobs_by_job_id(job_id=replay_job_id)
            ),
            "get_admin_moderation": lambda: c.get_admin_moderation(),
            "post_admin_moderation_by_content_id_resolve": (
                lambda: c.post_admin_moderation_by_content_id_resolve(
                    content_id="msg_1", body={"action": "block"}
                )
            ),
            "get_admin_flags": lambda: c.get_admin_flags(),
            "post_admin_flags_by_name": (
                lambda: c.post_admin_flags_by_name(
                    name="webhooks.delivery", body={"enabled": True}
                )
            ),
            "post_media": self._media_upload_call(),
            "get_media_reviews": lambda: c.get_media_reviews(),
            "post_media_reviews_by_asset_id": (
                lambda: c.post_media_reviews_by_asset_id(
                    asset_id=self._media_id,
                    body={"decision": "approved", "note": "contract"},
                )
            ),
            "get_media_by_asset_id": (
                lambda: c.get_media_by_asset_id(asset_id=self._media_id)
            ),
            "get_admin_audit": lambda: c.get_admin_audit(since=0, until=2e9),
            "post_admin_jobs_by_job_id_replay": (
                lambda: c.post_admin_jobs_by_job_id_replay(
                    job_id=replay_job_id
                )
            ),
        }

    def _media_upload_call(self):
        def call():
            payload = self.client.post_media(
                body={
                    "content_base64": "cHJldGVuZC1qeXBlZw==",
                    "mime": "image/jpeg",
                }
            )
            self._media_id = payload["asset_id"]
            return payload

        return call

    def _fresh_memory(self, text: str) -> str:
        payload = self.client.post_characters_by_character_id_memories(
            character_id=self.character["id"],
            body={
                "kind": "fact",
                "text": text,
                "source_turn_id": 1,
                "source_id": "msg_1",
            },
        )
        return payload["memory"]["id"]

    def _bulk_preview_call(self):
        ids = [self._fresh_memory("I keep a spare key in the hall drawer.")]
        self._bulk_ids = ids

        def call():
            payload = self.client.post_memories_bulk_preview(
                body={"operation": "delete", "ids": ids}
            )
            self._bulk_token = payload["token"]
            return payload

        return call

    def _bulk_delete_call(self):
        def call():
            payload = self.client.delete_memories_bulk(
                body={"token": self._bulk_token}
            )
            self._bulk_undo_token = payload["undo_token"]
            return payload

        return call

    def _bulk_patch_call(self):
        ids = [self._fresh_memory("I keep a spare charger in the bag.")]

        def call():
            preview = self.client.post_memories_bulk_preview(
                body={"operation": "patch", "ids": ids, "patch": {"pinned": True}}
            )
            return self.client.patch_memories_bulk(
                body={"token": preview["token"]}
            )

        return call

    def _pattern_add_call(self):
        def call():
            payload = self.client.post_memories_do_not_remember(
                body={"pattern": "my address", "reason": "sensitive"}
            )
            self._pattern_id = payload["pattern"]["id"] if "pattern" in payload else payload["id"]
            return payload

        return call

    def _pattern_list_call(self):
        return lambda: self.client.get_memories_do_not_remember()

    def _pattern_delete_call(self):
        return lambda: self.client.delete_memories_do_not_remember_by_pattern_id(
            pattern_id=self._pattern_id
        )

    def _forget_preview_call(self):
        ids = [
            self._fresh_memory("My cat Miso sleeps on the windowsill."),
            self._fresh_memory("Miso the cat prefers the warm radiator."),
        ]
        self._forget_ids = ids

        def call():
            payload = self.client.post_memories_forget_topic_preview(
                body={"topic": "Miso the cat", "ids": ids}
            )
            self._forget_token = payload["confirmation_token"]
            return payload

        return call

    def _forget_apply_call(self):
        def call():
            return self.client.post_memories_forget_topic(
                body={
                    "topic": "Miso the cat",
                    "ids": self._forget_ids,
                    "confirmation_token": self._forget_token,
                }
            )

        return call

    def _undo_call(self):
        return lambda: self.client.post_memories_undo(
            body={"undo_token": self._bulk_undo_token}
        )

    def test_every_generated_method_is_exercised_against_dispatch(self):
        calls = self._calls()
        operations = load_generator().build_operations(
            json.loads((ROOT / "lares" / "openapi.json").read_text(encoding="utf-8"))
        )
        expected = {operation.name for operation in operations} - {"get_metrics"}
        self.assertEqual(set(calls), expected)
        for name, call in calls.items():
            with self.subTest(method=name):
                result = call()
                self.assertIsNotNone(result)

    def test_typed_4xx_comes_from_real_dispatch(self):
        with self.assertRaises(LaresApiError) as caught:
            self.client.get_characters_by_character_id(character_id="lar_missing")
        error = caught.exception
        self.assertEqual(error.status, 404)
        self.assertEqual(error.code, "not_found")
        self.assertEqual(error.message, "character not found")
        self.assertFalse(error.retryable)

    def test_typed_5xx_comes_from_real_dispatch(self):
        def explode():
            raise RuntimeError("database unavailable")

        self.app.repo.stats = explode
        transport = DispatchTransport(self.app)
        client = LaresClient(
            transport=transport, token=TOKEN, max_attempts=2, sleep=lambda _: None
        )
        with self.assertRaises(LaresApiError) as caught:
            client.get_admin_stats()
        error = caught.exception
        self.assertEqual(error.status, 500)
        self.assertEqual(error.code, "internal_error")
        self.assertTrue(error.retryable)
        self.assertEqual(len(transport.calls), 2)

    def test_paginated_listing_walks_the_real_cursor_format(self):
        for index in range(4):
            self.app.create_character({"name": f"Lar {index}"})
        items = list(self.client.paginate(self.client.get_characters, limit=2))
        self.assertEqual(len(items), 5)
        self.assertEqual(len({item["id"] for item in items}), 5)
        self.assertIsNotNone(items[0].get("id"))


class HttpTransportTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()
        self.server = LaresServer(self.app, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.client = LaresClient(
            base_url=f"http://{host}:{port}", token=TOKEN, max_attempts=1
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_metrics_is_served_by_the_http_server(self):
        self.client.get_health()
        metrics = self.client.get_metrics()
        self.assertIsInstance(metrics, str)
        self.assertIn("lares_requests_total", metrics)

    def test_sse_parser_matches_the_real_streaming_server(self):
        body = json.dumps({"text": "Tell me a story."}).encode("utf-8")
        request = urllib.request.Request(
            self.client.base_url
            + f"/v1/conversations/{self.conversation['id']}/messages?stream=1",
            data=body,
            headers={
                "Authorization": f"Bearer {TOKEN}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            events = list(iter_chat(response))
        self.assertEqual(events[0]["event"], "meta")
        chunks = [event for event in events if event["event"] == "chunk"]
        self.assertTrue(chunks)
        self.assertEqual(events[-1]["event"], "done")

    def test_request_id_and_authorization_redaction_over_http(self):
        with self.assertRaises(LaresApiError) as caught:
            self.client.get_characters_by_character_id(character_id="lar_missing")
        error = caught.exception
        self.assertTrue(error.request_id)
        self.assertNotIn(TOKEN, repr(error))
        self.assertIn("<redacted>", repr(error))


class ServeEndToEndTests(unittest.TestCase):
    """One real ``lares serve`` subprocess, one real SDK call."""

    def test_generated_client_calls_a_locally_started_server(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = {
            **os.environ,
            "LARES_DATABASE_URL": "memory",
            "PYTHONPATH": str(ROOT),
        }
        process = subprocess.Popen(
            [sys.executable, "-m", "lares", "serve", "--port", str(port)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 15.0
            while True:
                try:
                    with urllib.request.urlopen(base_url + "/health", timeout=1):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        self.fail("lares serve did not become ready")
                    time.sleep(0.1)
            client = LaresClient(base_url=base_url, max_attempts=1)
            health = client.get_health()
            self.assertEqual(health["status"], "ok")
            created = client.post_characters(body={"name": "End to end"})
            self.assertTrue(created["id"].startswith("lar_"))
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
