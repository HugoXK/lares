import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.auth import sign_session
from lares.mcp import (
    MCPConfigError,
    MCPStdioServer,
    audit_mcp,
    render_mcp_audit,
)
from lares.repository import SqliteRepository
from lares.service import App


def rpc(method, params=None, request_id=1):
    request = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        request["params"] = params
    return request


class StdioProcess:
    """A real stdin/stdout pair for one MCP server process."""

    def __init__(self, app, *, tenant_id="default", token=None):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()
        self.server = MCPStdioServer(
            app,
            tenant_id=tenant_id,
            token=token,
            input_stream=self.stdin,
            output_stream=self.stdout,
            error_stream=self.stderr,
        )

    def send(self, request):
        self.send_raw(json.dumps(request))

    def send_raw(self, line):
        self.stdin.write(line + "\n")

    def run(self):
        self.stdin.seek(0)
        code = self.server.serve()
        self.stdout.seek(0)
        responses = [
            json.loads(line)
            for line in self.stdout.read().splitlines()
            if line.strip()
        ]
        return code, responses


def make_app_with_memory(text="I prefer tea over coffee."):
    app = App()
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "personality": "Warm.",
            "system_prompt": "You are Aurelia. Stay in character.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the household ledger."],
        }
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    reply = app.post_message(conversation["id"], {"text": text})
    return app, character, conversation, reply


def result_payload(response):
    return response["result"]["structuredContent"]


class MCPEndToEndTests(unittest.TestCase):
    def test_initialize_list_search_write_round_trip(self):
        app, character, conversation, reply = make_app_with_memory()
        process = StdioProcess(app)
        process.send(rpc("initialize", {"protocolVersion": "2025-06-18"}, 1))
        process.send(rpc("tools/list", {}, 2))
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {
                        "character_id": character["id"],
                        "query": "tea",
                        "top_k": 3,
                        "budget_tokens": 200,
                        # The relic below is conversation-scoped: a search that
                        # does not name its conversation must not see it (#457).
                        "conversation_id": conversation["id"],
                    },
                },
                3,
            )
        )
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_write",
                    "arguments": {
                        "character_id": character["id"],
                        "kind": "fact",
                        "text": "Miso is my cat.",
                        "source_turn_id": f"{conversation['id']}:1",
                    },
                },
                4,
            )
        )
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {
                        "character_id": character["id"],
                        "query": "Miso",
                        # Written into this conversation on the step before.
                        "conversation_id": conversation["id"],
                    },
                },
                5,
            )
        )

        user_message = [
            message
            for message in app.list_messages(conversation["id"])
            if message["role"] == "user"
        ][0]
        code, responses = process.run()
        self.assertEqual(code, 0)
        self.assertEqual(len(responses), 5)
        self.assertEqual(process.stderr.getvalue(), "")

        initialized = responses[0]["result"]
        self.assertEqual(responses[0]["id"], 1)
        self.assertEqual(initialized["protocolVersion"], "2025-06-18")
        self.assertEqual(initialized["serverInfo"]["name"], "lares")
        self.assertIn("tools", initialized["capabilities"])
        self.assertIn("resources", initialized["capabilities"])

        tools = responses[1]["result"]["tools"]
        names = {tool["name"] for tool in tools}
        self.assertEqual(
            names,
            {"relic_search", "relic_write", "memory_forget", "persona_render"},
        )
        by_name = {tool["name"]: tool for tool in tools}
        self.assertIn("source_turn_id", by_name["relic_write"]["inputSchema"]["required"])
        self.assertIn("confirm", by_name["memory_forget"]["inputSchema"]["properties"])

        search = responses[2]["result"]
        self.assertFalse(search["isError"])
        search_data = search["structuredContent"]
        self.assertGreaterEqual(len(search_data["citations"]), 1)
        citation = search_data["citations"][0]
        self.assertEqual(citation["source_turn"], 1)
        self.assertEqual(citation["source_id"], user_message["id"])
        self.assertIn("score", citation)
        self.assertIn("matched_terms", citation)
        self.assertIn("reason", citation)
        self.assertIn(
            citation["memory_id"],
            {relic["id"] for relic in search_data["relics"]},
        )

        written = responses[3]["result"]
        self.assertFalse(written["isError"])
        write_data = written["structuredContent"]
        self.assertEqual(write_data["memory"]["kind"], "fact")
        self.assertEqual(write_data["memory"]["text"], "Miso is my cat.")
        self.assertEqual(write_data["citation"]["source_turn"], 1)
        self.assertEqual(write_data["citation"]["source_id"], user_message["id"])
        self.assertIsNotNone(app.repo.get_memory(write_data["memory"]["id"], tenant_id=None))

        second_search = responses[4]["result"]
        self.assertFalse(second_search["isError"])
        second_data = second_search["structuredContent"]
        self.assertIn(
            "Miso is my cat.",
            {relic["text"] for relic in second_data["relics"]},
        )
        written_citation = [
            citation
            for citation in second_data["citations"]
            if citation["memory_id"] == write_data["memory"]["id"]
        ][0]
        self.assertEqual(written_citation["text"], "Miso is my cat.")

    def test_persona_render_returns_a_real_card(self):
        app, character, _, _ = make_app_with_memory()
        process = StdioProcess(app)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "persona_render",
                    "arguments": {"character_id": character["id"]},
                },
                1,
            )
        )
        _, responses = process.run()
        self.assertFalse(responses[0]["result"]["isError"])
        data = result_payload(responses[0])
        self.assertEqual(data["name"], "Aurelia")
        self.assertEqual(data["persona"]["description"], "A quiet archivist.")
        self.assertIn("Aurelia", data["persona"]["rendered"])
        self.assertEqual(data["persona"]["canon"], ["Aurelia keeps the household ledger."])


class MCPForgetTests(unittest.TestCase):
    def test_forget_is_refused_without_confirm_and_audited_with_it(self):
        app, character, _, _ = make_app_with_memory()
        memory_id = app.list_memories(character["id"])[0]["id"]
        process = StdioProcess(app)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "memory_forget",
                    "arguments": {"memory_id": memory_id},
                },
                1,
            )
        )
        _, responses = process.run()

        refused = responses[0]["result"]
        self.assertTrue(refused["isError"])
        refusal = refused["structuredContent"]["error"]
        self.assertEqual(refusal["code"], "confirmation_required")
        self.assertEqual(app.repo.get_memory(memory_id, tenant_id=None).status, "active")

        process = StdioProcess(app)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "memory_forget",
                    "arguments": {"memory_id": memory_id, "confirm": True},
                },
                1,
            )
        )
        _, confirmed_responses = process.run()
        confirmed = confirmed_responses[0]["result"]
        self.assertFalse(confirmed["isError"])
        data = confirmed["structuredContent"]
        self.assertEqual(data["memory"]["status"], "tombstoned")
        self.assertTrue(data["decision_id"].startswith("dec_"))
        self.assertEqual(app.repo.get_memory(memory_id, tenant_id=None).status, "tombstoned")

        decisions = app.repo.list_events(event_type="decision.recorded", limit=50)
        decided = [
            event
            for event in decisions
            if event["payload"].get("action") == "memory_forget"
            and event["payload"].get("outcome") == "deleted"
        ]
        self.assertEqual(len(decided), 1)
        self.assertEqual(decided[0]["payload"]["decision_id"], data["decision_id"])
        self.assertEqual(decided[0]["payload"]["subject"], memory_id)

        calls = app.repo.list_events(event_type="mcp.tool.called", limit=50)
        self.assertEqual(len(calls), 2)
        confirmed_call = [
            call for call in calls if call["payload"].get("tool") == "memory_forget"
            and call["payload"].get("ok")
        ][0]
        self.assertEqual(confirmed_call["payload"]["decision_id"], data["decision_id"])
        self.assertEqual(confirmed_call["payload"]["tenant_id"], "default")

    def test_unknown_confirmation_type_is_an_invalid_param(self):
        app, character, _, _ = make_app_with_memory()
        memory_id = app.list_memories(character["id"])[0]["id"]
        process = StdioProcess(app)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "memory_forget",
                    "arguments": {"memory_id": memory_id, "confirm": "yes"},
                },
                1,
            )
        )
        _, responses = process.run()
        self.assertEqual(responses[0]["error"]["code"], -32602)
        self.assertEqual(app.repo.get_memory(memory_id, tenant_id=None).status, "active")


class MCPTenantTests(unittest.TestCase):
    def setUp(self):
        self.app = App(auth_secret="secret")
        self.token_a, _ = sign_session(
            "alice", "secret", tenant_id="tenant-a", roles=("member",)
        )
        self.token_b, _ = sign_session(
            "bob", "secret", tenant_id="tenant-b", roles=("member",)
        )
        headers_a = {"Authorization": f"Bearer {self.token_a}"}
        headers_b = {"Authorization": f"Bearer {self.token_b}"}
        status, self.character_a = self.app.dispatch(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "system_prompt": "You are Aurelia."},
            headers_a,
        )
        self.assertEqual(status, 201)
        status, self.character_b = self.app.dispatch(
            "POST",
            "/v1/characters",
            {"name": "Borealis", "system_prompt": "You are Borealis."},
            headers_b,
        )
        self.assertEqual(status, 201)
        status, conversation = self.app.dispatch(
            "POST",
            "/v1/conversations",
            {"character_id": self.character_a["id"]},
            headers_a,
        )
        self.assertEqual(status, 201)
        status, reply = self.app.dispatch(
            "POST",
            f"/v1/conversations/{conversation['id']}/messages",
            {"text": "I prefer tea over coffee."},
            headers_a,
        )
        self.assertEqual(status, 200)
        self.memory_id = reply["memory_written"][0]["id"]
        self.conversation_id = conversation["id"]

    def test_tenant_argument_is_rejected(self):
        process = StdioProcess(self.app, tenant_id="tenant-a", token=self.token_a)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {
                        "character_id": self.character_a["id"],
                        "query": "tea",
                        "tenant_id": "tenant-b",
                    },
                },
                1,
            )
        )
        _, responses = process.run()
        error = responses[0]["error"]
        self.assertEqual(error["code"], -32602)
        self.assertEqual(error["data"]["code"], "identity_argument_forbidden")

    def test_second_tenant_cannot_see_characters_or_memories(self):
        process = StdioProcess(self.app, tenant_id="tenant-b", token=self.token_b)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {
                        "character_id": self.character_a["id"],
                        "query": "tea",
                    },
                },
                1,
            )
        )
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "memory_forget",
                    "arguments": {"memory_id": self.memory_id, "confirm": True},
                },
                2,
            )
        )
        process.send(rpc("resources/list", {}, 3))
        process.send(
            rpc(
                "resources/read",
                {"uri": f"lares://character/{self.character_a['id']}/card"},
                4,
            )
        )
        _, responses = process.run()

        search = responses[0]["result"]
        self.assertTrue(search["isError"])
        self.assertEqual(search["structuredContent"]["error"]["code"], "not_found")
        forget = responses[1]["result"]
        self.assertTrue(forget["isError"])
        self.assertEqual(forget["structuredContent"]["error"]["code"], "not_found")
        self.assertEqual(self.app.repo.get_memory(self.memory_id, tenant_id=None).status, "active")

        listing = responses[2]["result"]["resources"]
        self.assertNotIn(
            f"lares://character/{self.character_a['id']}/card",
            {resource["uri"] for resource in listing},
        )
        self.assertIn(
            f"lares://character/{self.character_b['id']}/card",
            {resource["uri"] for resource in listing},
        )

        card = responses[3]["error"]
        self.assertEqual(card["code"], -32002)
        self.assertNotIn("tea", json.dumps(responses))

    def test_startup_binds_tenant_and_token(self):
        with self.assertRaises(MCPConfigError):
            MCPStdioServer(self.app, tenant_id="", token=self.token_a)
        with self.assertRaises(MCPConfigError):
            MCPStdioServer(self.app, tenant_id="tenant-a")
        with self.assertRaises(MCPConfigError):
            MCPStdioServer(self.app, tenant_id="tenant-b", token=self.token_a)
        with self.assertRaises(MCPConfigError):
            MCPStdioServer(self.app, tenant_id="tenant-a", token="not-a-token")
        server = MCPStdioServer(self.app, tenant_id="tenant-a", token=self.token_a)
        self.assertEqual(server.tenant_id, "tenant-a")

    def test_startup_refuses_without_tenant_binding(self):
        app = App()
        with patch.dict(os.environ, {"LARES_TENANT_ID": ""}):
            with self.assertRaises(MCPConfigError):
                MCPStdioServer(app)
        with self.assertRaises(MCPConfigError):
            MCPStdioServer(app, tenant_id="tenant-a")

    def test_static_token_can_only_bind_the_default_tenant(self):
        app = App(token="dev")
        with self.assertRaises(MCPConfigError):
            MCPStdioServer(app, tenant_id="tenant-a", token="dev")
        server = MCPStdioServer(app, tenant_id="default", token="dev")
        self.assertEqual(server.tenant_id, "default")


class MCPProtocolTests(unittest.TestCase):
    def test_malformed_frames_return_typed_errors_and_server_survives(self):
        app = App()
        process = StdioProcess(app)
        process.send_raw("this is not json")
        process.send(rpc("nope", {}, 2))
        process.send(
            rpc(
                "tools/call",
                {"name": "relic_search", "arguments": {}},
                3,
            )
        )
        process.send_raw("Content-Length: 42")
        process.send(rpc("initialize", {}, 5))
        _, responses = process.run()

        self.assertEqual(len(responses), 5)
        self.assertEqual(responses[0]["error"]["code"], -32700)
        self.assertIsNone(responses[0]["id"])
        self.assertEqual(responses[1]["error"]["code"], -32601)
        self.assertEqual(responses[1]["id"], 2)
        self.assertEqual(responses[2]["error"]["code"], -32602)
        self.assertEqual(responses[3]["error"]["code"], -32600)
        self.assertEqual(
            responses[3]["error"]["data"]["code"],
            "content_length_framing_unsupported",
        )
        self.assertEqual(responses[4]["id"], 5)
        self.assertIn("serverInfo", responses[4]["result"])

    def test_invalid_envelopes_are_rejected(self):
        app = App()
        process = StdioProcess(app)
        process.send_raw("[]")
        process.send({"id": 2, "method": "initialize"})
        process.send(rpc("tools/call", {"name": "relic_search", "arguments": []}, 3))
        process.send(rpc("tools/call", {"name": "missing_tool", "arguments": {}}, 4))
        process.send_raw(
            json.dumps(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            )
        )
        _, responses = process.run()

        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0]["error"]["code"], -32600)
        self.assertEqual(responses[1]["error"]["code"], -32600)
        self.assertEqual(responses[2]["error"]["code"], -32602)
        self.assertEqual(responses[3]["error"]["code"], -32602)
        self.assertEqual(responses[3]["error"]["data"]["code"], "unknown_tool")

    def test_oversized_line_is_rejected_without_echoing_it(self):
        app = App()
        process = StdioProcess(app)
        process.send_raw("x" * 1_100_000)
        process.send(rpc("initialize", {}, 2))
        _, responses = process.run()
        self.assertEqual(responses[0]["error"]["code"], -32600)
        self.assertEqual(responses[0]["error"]["data"]["code"], "line_too_large")
        self.assertNotIn("xxxx", json.dumps(responses[0]))
        self.assertEqual(responses[1]["id"], 2)


class MCPResourceTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation, _ = make_app_with_memory()
        self.memory = self.app.list_memories(self.character["id"])[0]

    def test_resources_are_listed_and_readable(self):
        process = StdioProcess(self.app)
        process.send(rpc("resources/list", {}, 1))
        process.send(
            rpc(
                "resources/read",
                {"uri": f"lares://character/{self.character['id']}/card"},
                2,
            )
        )
        process.send(
            rpc(
                "resources/read",
                {"uri": f"lares://character/{self.character['id']}/timeline"},
                3,
            )
        )
        _, responses = process.run()

        resources = responses[0]["result"]["resources"]
        uris = {resource["uri"] for resource in resources}
        self.assertIn(f"lares://character/{self.character['id']}/card", uris)
        self.assertIn(f"lares://character/{self.character['id']}/timeline", uris)
        for resource in resources:
            self.assertEqual(resource["mimeType"], "application/json")

        card = json.loads(responses[1]["result"]["contents"][0]["text"])
        self.assertEqual(card["name"], "Aurelia")
        self.assertIn("persona", card)
        self.assertIn("rendered", card["persona"])

        timeline = json.loads(responses[2]["result"]["contents"][0]["text"])
        self.assertEqual(timeline["character_id"], self.character["id"])
        self.assertIn(self.memory["id"], {item["id"] for item in timeline["items"]})

    def test_resources_are_read_only(self):
        process = StdioProcess(self.app)
        process.send(rpc("resources/write", {"uri": "lares://character/x/card"}, 1))
        process.send(rpc("resources/subscribe", {"uri": "lares://character/x/card"}, 2))
        process.send(
            rpc("resources/read", {"uri": "lares://character/missing/card"}, 3)
        )
        process.send(
            rpc("tools/call", {"name": "resource_write", "arguments": {}}, 4)
        )
        _, responses = process.run()

        self.assertEqual(responses[0]["error"]["code"], -32601)
        self.assertEqual(responses[1]["error"]["code"], -32601)
        self.assertEqual(responses[2]["error"]["code"], -32002)
        self.assertEqual(responses[3]["error"]["code"], -32602)
        self.assertEqual(len(self.app.list_memories(self.character["id"])), 1)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation, _ = make_app_with_memory()

    def test_retrieve_route_returns_scored_relics_and_citations(self):
        status, payload = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {
                "character_id": self.character["id"],
                "query": "tea",
                "top_k": 3,
                "budget_tokens": 200,
            },
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["character_id"], self.character["id"])
        self.assertEqual(payload["query"], "tea")
        self.assertEqual(payload["top_k"], 3)
        self.assertEqual(payload["budget_tokens"], 200)
        self.assertGreaterEqual(len(payload["citations"]), 1)
        self.assertEqual(len(payload["citations"]), len(payload["relics"]))
        citation = payload["citations"][0]
        self.assertIn("tea", citation["matched_terms"])
        self.assertGreater(citation["score"], 0)
        self.assertEqual(citation["source_turn"], 1)
        self.assertIn("components", citation)
        self.assertIn("reason", citation)
        self.assertEqual(
            citation["memory_id"], payload["relics"][0]["id"]
        )

    def test_retrieve_route_validates_and_scopes(self):
        status, _ = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {"character_id": self.character["id"], "query": ""},
        )
        self.assertEqual(status, 400)
        status, _ = self.app.dispatch(
            "POST",
            "/v1/retrieve",
            {"character_id": "missing", "query": "tea"},
        )
        self.assertEqual(status, 404)

    def test_write_route_requires_turn_provenance(self):
        status, payload = self.app.dispatch(
            "POST",
            f"/v1/characters/{self.character['id']}/memories",
            {"text": "Miso is my cat.", "kind": "fact"},
        )
        self.assertEqual(status, 400)
        self.assertIn("source_turn_id", json.dumps(payload))

        status, payload = self.app.dispatch(
            "POST",
            f"/v1/characters/{self.character['id']}/memories",
            {
                "text": "Miso is my cat.",
                "kind": "fact",
                "source_turn_id": "not-a-turn",
            },
        )
        self.assertEqual(status, 400)

    def test_write_route_accepts_a_turn_id_or_a_message_id(self):
        user_message = [
            message
            for message in self.app.list_messages(self.conversation["id"])
            if message["role"] == "user"
        ][0]
        status, first = self.app.dispatch(
            "POST",
            f"/v1/characters/{self.character['id']}/memories",
            {
                "text": "Miso is my cat.",
                "kind": "fact",
                "source_turn_id": f"{self.conversation['id']}:1",
            },
        )
        self.assertEqual(status, 201, first)
        self.assertEqual(first["citation"]["source_turn"], 1)
        self.assertEqual(first["citation"]["source_id"], user_message["id"])

        status, second = self.app.dispatch(
            "POST",
            f"/v1/characters/{self.character['id']}/memories",
            {
                "text": "My favorite mug is blue.",
                "kind": "preference",
                "source_turn_id": user_message["id"],
            },
        )
        self.assertEqual(status, 201, second)
        self.assertEqual(second["citation"]["source_turn"], 1)
        self.assertEqual(second["citation"]["source_id"], user_message["id"])

        texts = {memory["text"] for memory in self.app.list_memories(self.character["id"])}
        self.assertIn("Miso is my cat.", texts)
        self.assertIn("My favorite mug is blue.", texts)

    def test_write_route_rejects_bad_kind(self):
        status, payload = self.app.dispatch(
            "POST",
            f"/v1/characters/{self.character['id']}/memories",
            {
                "text": "Miso is my cat.",
                "kind": "rumour",
                "source_turn_id": f"{self.conversation['id']}:1",
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("kind", json.dumps(payload))

    def test_retrieve_route_is_tenant_scoped(self):
        app = App(auth_secret="secret")
        token_a, _ = sign_session("a", "secret", tenant_id="tenant-a")
        token_b, _ = sign_session("b", "secret", tenant_id="tenant-b")
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}
        status, character = app.dispatch(
            "POST",
            "/v1/characters",
            {"name": "Aurelia", "system_prompt": "You are Aurelia."},
            headers_a,
        )
        self.assertEqual(status, 201)
        status, _ = app.dispatch(
            "POST",
            "/v1/retrieve",
            {"character_id": character["id"], "query": "anything"},
            headers_b,
        )
        self.assertEqual(status, 404)

    def test_openapi_documents_the_new_routes(self):
        _, spec = self.app.dispatch("GET", "/openapi.json")
        self.assertIn("/v1/retrieve", spec["paths"])
        self.assertIn("post", spec["paths"]["/v1/retrieve"])
        memories = spec["paths"]["/v1/characters/{characterId}/memories"]
        self.assertIn("post", memories)
        self.assertIn(
            "source_turn_id",
            memories["post"]["requestBody"]["content"]["application/json"][
                "schema"
            ]["required"],
        )


class MCPAuditTests(unittest.TestCase):
    def test_audit_lists_tool_tenant_latency_and_result_count(self):
        app, character, _, _ = make_app_with_memory()
        empty = app.create_character(
            {"name": "Empty", "system_prompt": "You are Empty."}
        )
        process = StdioProcess(app)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {"character_id": character["id"], "query": "tea"},
                },
                1,
            )
        )
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {"character_id": empty["id"], "query": "zzz"},
                },
                2,
            )
        )
        process.run()

        report = audit_mcp(app.repo)
        self.assertEqual(report["count"], 2)
        for call in report["calls"]:
            self.assertEqual(call["tool"], "relic_search")
            self.assertEqual(call["tenant_id"], "default")
            self.assertEqual(call["user_id"], "local")
            self.assertIsInstance(call["latency_ms"], float)
            self.assertGreaterEqual(call["latency_ms"], 0.0)
            self.assertIsInstance(call["result_count"], int)
            self.assertTrue(call["ok"])
        self.assertEqual(report["by_tool"]["relic_search"]["calls"], 2)
        self.assertEqual(report["by_tool"]["relic_search"]["results"], 1)

        text = render_mcp_audit(report)
        self.assertIn("relic_search", text)
        self.assertIn("default", text)
        self.assertIn("latency_ms", text)
        self.assertIn("results", text)

        machine = json.loads(render_mcp_audit(report, as_json=True))
        self.assertEqual(machine["count"], 2)
        self.assertEqual(machine["calls"][0]["tool"], "relic_search")


class MCPCliTests(unittest.TestCase):
    def test_mcp_serve_refuses_without_a_tenant_binding(self):
        stderr = io.StringIO()
        env = {"LARES_DATABASE_URL": "memory", "LARES_TENANT_ID": ""}
        with patch.dict(os.environ, env, clear=False), contextlib.redirect_stderr(
            stderr
        ):
            code = cli.main(["mcp", "serve", "--stdio"])
        self.assertEqual(code, 2)
        self.assertIn("LARES_TENANT_ID", stderr.getvalue())

    def test_audit_mcp_prints_the_recorded_calls(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "lares.db")
        repository = SqliteRepository(path)
        app = App(repository=repository)
        character = app.create_character(
            {"name": "Aurelia", "system_prompt": "You are Aurelia."}
        )
        process = StdioProcess(app)
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {"character_id": character["id"], "query": "tea"},
                },
                1,
            )
        )
        process.run()
        repository.close()

        buffer = io.StringIO()
        env = {"LARES_DATABASE_URL": "sqlite:///" + path}
        with patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(
            buffer
        ):
            code = cli.main(["audit", "mcp"])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        self.assertIn("relic_search", output)
        self.assertIn("default", output)
        self.assertIn("latency_ms", output)


class _EraseBeforeRetrieve:
    """An app proxy that erases the MCP principal before the search runs.

    ``MCPStdioServer`` starts a conversation-less trace, runs the tool, and only
    then calls ``finish``. Erasing inside that window is exactly the #592
    repro; the proxy fires on the tool's own ``POST /v1/retrieve`` so the
    interleave is exact rather than timed.
    """

    def __init__(self, app, user_id):
        self._app = app
        self._user_id = user_id
        self.fired = False

    def __getattr__(self, name):
        return getattr(self._app, name)

    def dispatch(self, method, path, body=None, headers=None):
        if not self.fired and method == "POST" and path == "/v1/retrieve":
            self.fired = True
            status, payload = self._app.dispatch(
                "POST", "/v1/dsar/{}/erase".format(self._user_id), {}
            )
            if status != 200:
                raise AssertionError(("erase failed", status, payload))
        return self._app.dispatch(method, path, body=body, headers=headers)


class MCPTraceEraseTests(unittest.TestCase):
    """#592: an erase during ``tools/call`` leaves no exported trace."""

    SECRET = "The erased secret phrase."

    def _call(self, app, character, query):
        process = StdioProcess(app)
        process.send(rpc("initialize", {"protocolVersion": "2025-06-18"}, 1))
        process.send(
            rpc(
                "tools/call",
                {
                    "name": "relic_search",
                    "arguments": {
                        "character_id": character["id"],
                        "query": query,
                        "top_k": 3,
                    },
                },
                2,
            )
        )
        return process.run()

    def test_a_tool_call_erased_mid_flight_leaves_no_exported_trace(self):
        app, character, _, _ = make_app_with_memory()
        probe = _EraseBeforeRetrieve(app, "local")
        self._call(probe, character, self.SECRET)
        self.assertTrue(probe.fired)

        # The row would be written after the sweep; the sink refuses it
        # because the surviving marker proves the subject was gone first.
        self.assertEqual(app.repo.list_turn_traces(user_id="local"), [])
        status, export = app.dispatch("GET", "/v1/dsar/local/export", {})
        self.assertEqual(status, 200)
        self.assertEqual(export["traces"], [])
        self.assertNotIn(self.SECRET, json.dumps(export))

    def test_an_ordinary_tool_call_still_records_its_trace(self):
        app, character, _, _ = make_app_with_memory()
        self._call(app, character, "tea")
        traces = app.repo.list_turn_traces(user_id="local")
        self.assertEqual(len(traces), 1)
        self.assertIn(
            "tool.call", [span["name"] for span in traces[0]["spans"]]
        )


if __name__ == "__main__":
    unittest.main()
