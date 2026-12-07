"""P03 slice 3: MCP tool spans, argument redaction, and caller-visible ids."""

import io
import json
import unittest
from unittest import mock

from lares.config import Config
from lares.factory import build_app
from lares.mcp import MCPStdioServer
from lares.otlp import build_otlp_payload
from lares.repository import InMemoryRepository
from lares.service import App
from lares.trace_report import build_trace_audit
from lares.tracing import (
    MCP_ROOT_SPAN,
    TOOL_SPAN,
    span_names,
    tool_attributes,
)

TRACE = "0123456789abcdef0123456789abcdef"
SPAN = "0123456789abcdef"
SECRET_EMAIL = "jane@example.com"
SECRET_TOKEN = "abc.def.ghi"


def rpc(method, params=None, request_id=1):
    request = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        request["params"] = params
    return request


class ToolTracingTests(unittest.TestCase):
    def _app(self):
        app = App()
        self.addCleanup(app.repo.close)
        character = app.create_character(
            {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "greeting": "You're back.",
            }
        )
        conversation = app.create_conversation(
            {"character_id": character["id"], "user_id": "u1"}
        )
        app.post_message(
            conversation["id"], {"text": "I prefer tea over coffee."}
        )
        return app, character, conversation

    def _run(self, app, requests):
        stdin = io.StringIO()
        stdout = io.StringIO()
        stderr = io.StringIO()
        for request in requests:
            stdin.write(json.dumps(request) + "\n")
        stdin.seek(0)
        server = MCPStdioServer(
            app,
            tenant_id="default",
            input_stream=stdin,
            output_stream=stdout,
            error_stream=stderr,
        )
        server.serve()
        stdout.seek(0)
        return [
            json.loads(line)
            for line in stdout.read().splitlines()
            if line.strip()
        ]

    def _search(self, app, character, *, traceparent=None, query="tea"):
        params = {
            "name": "relic_search",
            "arguments": {"character_id": character["id"], "query": query},
        }
        if traceparent is not None:
            params["_meta"] = {"traceparent": traceparent}
        responses = self._run(
            app, [rpc("tools/call", params, request_id=1)]
        )
        return responses[0]["result"]

    def test_a_tool_call_records_a_redacted_tool_tree_and_exposes_ids(self):
        app, character, _ = self._app()
        result = self._search(
            app,
            character,
            traceparent="00-{}-{}-01".format(TRACE, SPAN),
            query="tea {} bearer {}".format(SECRET_EMAIL, SECRET_TOKEN),
        )
        self.assertFalse(result["isError"], result)
        meta = result["_meta"]
        self.assertEqual(meta["trace_id"], TRACE)
        self.assertRegex(meta["span_id"], r"^[0-9a-f]{16}$")
        self.assertNotEqual(meta["span_id"], SPAN)
        self.assertTrue(
            meta["traceparent"].startswith("00-{}-".format(TRACE)),
            meta["traceparent"],
        )

        trace = app.get_turn_trace(meta["turn_id"])
        names = span_names(trace)
        self.assertIn(MCP_ROOT_SPAN, names)
        self.assertIn(TOOL_SPAN, names)
        self.assertIn("memory.retrieve", names)

        by_name = {span["name"]: span for span in trace["spans"]}
        root = by_name[MCP_ROOT_SPAN]
        tool = by_name[TOOL_SPAN]
        retrieval = by_name["memory.retrieve"]
        # The caller's traceparent is continued, and the tree is linked
        # root -> tool -> retrieval rather than three unrelated spans.
        self.assertEqual(root["parent_span_id"], SPAN)
        self.assertEqual(tool["parent_span_id"], root["span_id"])
        self.assertEqual(retrieval["parent_span_id"], tool["span_id"])
        self.assertEqual(tool["attributes"]["tool.name"], "relic_search")
        self.assertRegex(
            tool["attributes"]["tool.argument_hash"], r"^[0-9a-f]{64}$"
        )
        self.assertIn("query", tool["attributes"]["tool.argument_keys"])
        self.assertEqual(meta["span_id"], tool["span_id"])

        rendered = json.dumps(trace)
        self.assertNotIn(SECRET_EMAIL, rendered)
        self.assertNotIn(SECRET_TOKEN, rendered)
        self.assertIn("[email]", rendered)

    def test_arguments_are_redacted_by_the_existing_redactor(self):
        attributes = tool_attributes(
            "relic_search",
            {
                "query": "mail {}".format(SECRET_EMAIL),
                "authorization": "Bearer " + SECRET_TOKEN,
                "top_k": 3,
            },
        )
        rendered = json.dumps(attributes)
        self.assertNotIn(SECRET_EMAIL, rendered)
        self.assertNotIn(SECRET_TOKEN, rendered)
        self.assertIn("[email]", rendered)

    def test_exporter_failure_leaves_the_tool_and_local_trace_intact(self):
        class BrokenExporter:
            def submit(self, record):
                raise RuntimeError("collector is down")

        app, character, _ = self._app()
        app.trace_exporter = BrokenExporter()
        result = self._search(app, character)
        self.assertFalse(result["isError"], result)
        trace = app.get_turn_trace(result["_meta"]["turn_id"])
        self.assertIn(TOOL_SPAN, span_names(trace))

    def test_a_broken_exporter_factory_fails_closed_to_local_tracing(self):
        config = Config(
            database_url="memory",
            otlp_endpoint="http://collector.invalid:4318",
        )
        with mock.patch(
            "lares.factory.OtlpExporter", side_effect=RuntimeError("no thread")
        ):
            app = build_app(config)
        self.addCleanup(app.repo.close)
        self.assertIsNone(app.trace_exporter)
        character = app.create_character({"name": "Aurelia"})
        conversation = app.create_conversation(
            {"character_id": character["id"]}
        )
        app.post_message(conversation["id"], {"text": "I prefer tea."})
        trace = app.get_turn_trace("{}:1".format(conversation["id"]))
        self.assertTrue(trace["spans"])

    def test_export_keeps_tool_preview_local_and_finds_the_request_root(self):
        record = {
            "turn_id": "mcp:abc",
            "tenant_id": "default",
            "trace_id": TRACE,
            "status": "error",
            "created_at": 10.0,
            "spans": [
                {
                    "name": "memory.retrieve",
                    "span_id": "1" * 16,
                    "parent_span_id": "2" * 16,
                    "trace_id": TRACE,
                    "started_at": 10.0,
                    "ended_at": 10.1,
                    "status": "ok",
                    "attributes": {},
                },
                {
                    "name": TOOL_SPAN,
                    "span_id": "2" * 16,
                    "parent_span_id": "3" * 16,
                    "trace_id": TRACE,
                    "started_at": 10.0,
                    "ended_at": 10.1,
                    "status": "ok",
                    "attributes": tool_attributes(
                        "relic_search",
                        {"query": "mail {}".format(SECRET_EMAIL)},
                    ),
                },
                {
                    "name": MCP_ROOT_SPAN,
                    "span_id": "3" * 16,
                    "parent_span_id": SPAN,
                    "trace_id": TRACE,
                    "started_at": 10.0,
                    "ended_at": 10.2,
                    "status": "ok",
                    "attributes": {},
                },
            ],
        }
        payload = build_otlp_payload(record)
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        by_name = {span["name"]: span for span in spans}
        root = by_name[MCP_ROOT_SPAN]
        self.assertEqual(root["parentSpanId"], SPAN)
        self.assertEqual(root["status"]["code"], 2)
        self.assertEqual(by_name[TOOL_SPAN]["status"]["code"], 0)
        tool_keys = {item["key"] for item in by_name[TOOL_SPAN]["attributes"]}
        self.assertIn("tool.argument_hash", tool_keys)
        self.assertNotIn("tool.argument_preview", tool_keys)
        self.assertNotIn(SECRET_EMAIL, json.dumps(payload))

    def test_audit_counts_tool_traces_separately_from_chat_coverage(self):
        repository = InMemoryRepository()
        now = 10.0
        repository.save_turn_trace(
            {
                "turn_id": "mcp:abc",
                "tenant_id": "default",
                "conversation_id": None,
                "turn": 0,
                "trace_id": TRACE,
                "spans": [
                    {"name": MCP_ROOT_SPAN, "span_id": "a" * 16},
                    {"name": TOOL_SPAN, "span_id": "b" * 16},
                ],
                "status": "ok",
                "created_at": now,
                "updated_at": now,
            }
        )
        audit = build_trace_audit(repository, now=now)
        self.assertEqual(audit["tool_calls"], 1)
        self.assertEqual(audit["coverage"], 1.0)
        self.assertEqual(audit["orphaned_extraction"], [])
        self.assertEqual(audit["turns"], 1)


if __name__ == "__main__":
    unittest.main()
