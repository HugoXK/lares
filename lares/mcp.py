"""A dependency-free MCP server for Lares memory and persona tools.

The transport is newline-delimited JSON-RPC 2.0 over stdio: one JSON object per
line, one response per request line. HTTP-style ``Content-Length`` frames are
rejected with a typed error instead of being guessed at, because a second
framing mode in the same stream is ambiguous.

The server has no network listener and no ambient credentials. Tenant and user
identity come from the process binding (``LARES_TENANT_ID`` plus the bearer
token the host passes in ``LARES_TOKEN``); a tool argument named ``tenant_id``
or ``user_id`` is refused. Every tool call reuses :class:`lares.service.App`'s
existing dispatch path, so authentication, roles, rate limits, tenancy and the
audit journal stay in one place.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from typing import IO, Any, Dict, List, Mapping, Optional, Tuple

from . import __version__
from .auth import authenticate
from .decision import DecisionRecord, record_decision
from .errors import LaresError
from .otlp import should_sample
from .service import App
from .tracing import (
    MCP_ROOT_SPAN,
    TOOL_SPAN,
    TraceCollector,
    TraceContext,
    capture_trace,
    format_traceparent,
    new_trace_id,
    parse_traceparent,
    tool_attributes,
)

JSONRPC_VERSION = "2.0"
SERVER_NAME = "lares"
PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
MAX_LINE_BYTES = 1_000_000
AUDIT_EVENT_TYPE = "mcp.tool.called"
IDENTITY_ARGUMENTS = frozenset({"tenant_id", "user_id"})
RESOURCE_PATTERN = re.compile(
    r"^lares://character/([A-Za-z0-9_-]+)/(card|timeline)$"
)

# The schemas are intentionally strict: an unknown argument is a client bug,
# and silently ignoring one (especially an identity-shaped one) makes the
# boundary look softer than it is.
TOOLS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "relic_search",
        "description": (
            "Search this character's active relics and return scored results "
            "with citations (source turn, matched terms, components, reason)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "character_id": {"type": "string", "minLength": 1},
                "query": {"type": "string", "minLength": 1},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 50},
                "budget_tokens": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20000,
                },
                "branch": {"type": "string", "minLength": 1},
                # The reader: a search that names its conversation sees that
                # conversation's relics; one that does not is served the
                # character, profile and world only (#457).
                "conversation_id": {"type": "string", "minLength": 1},
            },
            "required": ["character_id", "query"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
    {
        "name": "relic_write",
        "description": (
            "Write one explicit relic. source_turn_id must name a real user "
            "turn of this character, either <conversation_id>:<turn> or the "
            "user message id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "character_id": {"type": "string", "minLength": 1},
                "kind": {
                    "type": "string",
                    "enum": [
                        "fact",
                        "event",
                        "preference",
                        "promise",
                        "relationship",
                    ],
                },
                "text": {"type": "string", "minLength": 1},
                "source_turn_id": {"type": "string", "minLength": 1},
                "branch": {"type": "string", "minLength": 1},
            },
            "required": ["character_id", "text", "source_turn_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False},
    },
    {
        "name": "memory_forget",
        "description": (
            "Tombstone one relic. Destructive: it requires confirm=true and "
            "writes a decision record with the returned decision_id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "minLength": 1},
                "confirm": {"type": "boolean"},
            },
            "required": ["memory_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
    {
        "name": "persona_render",
        "description": (
            "Read the character's persona card and its rendered system prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "character_id": {"type": "string", "minLength": 1},
            },
            "required": ["character_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
)

_TOOL_BY_NAME = {tool["name"]: tool for tool in TOOLS}


class MCPConfigError(RuntimeError):
    """The process cannot start with the configured identity binding."""


class MCPProtocolError(Exception):
    """A JSON-RPC protocol error, separate from a tool-level refusal."""

    def __init__(
        self,
        code: int,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = data


class MCPToolError(Exception):
    """A tool ran but the service refused or failed it."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        decision_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = str(code)
        self.message = str(message)
        self.decision_id = decision_id


class MCPStdioServer:
    """One MCP process bound to one tenant and one authenticated principal."""

    def __init__(
        self,
        app: App,
        *,
        tenant_id: Optional[str] = None,
        token: Optional[str] = None,
        input_stream: Optional[IO[str]] = None,
        output_stream: Optional[IO[str]] = None,
        error_stream: Optional[IO[str]] = None,
    ) -> None:
        self.app = app
        self.input_stream = input_stream or sys.stdin
        self.output_stream = output_stream or sys.stdout
        self.error_stream = error_stream or sys.stderr
        binding = os.getenv("LARES_TENANT_ID") if tenant_id is None else tenant_id
        binding = str(binding or "").strip()
        if not binding:
            raise MCPConfigError(
                "LARES_TENANT_ID is required: bind this MCP process to one tenant"
            )
        self.tenant_id = binding
        self.token = token
        self._user_id = self._bind_principal()

    def _bind_principal(self) -> str:
        auth_configured = bool(
            self.app.token or self.app.auth_secret or self.app.oidc_verifier
        )
        if auth_configured and not self.token:
            raise MCPConfigError(
                "a bearer token is required when authentication is configured; "
                "set LARES_TOKEN for the MCP process"
            )
        headers: Dict[str, str] = {}
        if self.token:
            headers["Authorization"] = "Bearer " + str(self.token)
        try:
            principal = authenticate(
                headers,
                static_token=self.app.token,
                auth_secret=self.app.auth_secret,
                oidc_verifier=self.app.oidc_verifier,
            )
        except LaresError as error:
            raise MCPConfigError(
                "the MCP bearer token is not valid for this server: "
                + str(error)
            ) from error
        if principal is None:
            principal = {
                "sub": "local",
                "mode": "local",
                "tenant_id": "default",
                "roles": ["admin"],
            }
        principal_tenant = str(principal.get("tenant_id") or "default")
        if principal_tenant != self.tenant_id:
            raise MCPConfigError(
                "LARES_TENANT_ID={!r} does not match the token's tenant {!r}".format(
                    self.tenant_id, principal_tenant
                )
            )
        return str(principal.get("sub") or "unknown")

    # --------------------------------------------------------------- transport
    def serve(self) -> int:
        """Read lines until EOF and write one JSON response per request."""

        for raw in self.input_stream:
            response = self.handle_line(raw)
            if response is None:
                continue
            self._write(response)
        return 0

    def handle_line(self, raw: Any) -> Optional[Dict[str, Any]]:
        if isinstance(raw, bytes):
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                return _error_response(
                    None,
                    -32700,
                    "parse error: input is not UTF-8",
                    {"code": "invalid_utf8"},
                )
        else:
            line = str(raw)
        line = line.rstrip("\r\n")
        if not line.strip():
            return None
        if len(line.encode("utf-8")) > MAX_LINE_BYTES:
            return _error_response(
                None,
                -32600,
                "request line is too large",
                {"code": "line_too_large", "max_bytes": MAX_LINE_BYTES},
            )
        if line.lstrip().lower().startswith("content-length:"):
            return _error_response(
                None,
                -32600,
                "Content-Length framing is not supported; send one JSON object per line",
                {"code": "content_length_framing_unsupported"},
            )
        try:
            request = json.loads(line)
        except (TypeError, ValueError):
            return _error_response(
                None, -32700, "parse error: invalid JSON", {"code": "parse_error"}
            )
        return self._handle_request(request)

    def _handle_request(self, request: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(request, dict):
            return _error_response(
                None,
                -32600,
                "invalid request: expected one JSON object",
                {"code": "batch_not_supported"},
            )
        notification = "id" not in request
        request_id = request.get("id")
        if request.get("jsonrpc") != JSONRPC_VERSION:
            if notification:
                return None
            return _error_response(
                request_id,
                -32600,
                "invalid request: jsonrpc must be '2.0'",
                {"code": "invalid_request"},
            )
        method = request.get("method")
        if not isinstance(method, str) or not method:
            if notification:
                return None
            return _error_response(
                request_id,
                -32600,
                "invalid request: method must be a non-empty string",
                {"code": "invalid_request"},
            )
        if notification:
            # JSON-RPC notifications never get a response. MCP only sends
            # ``notifications/initialized`` here, which needs no work.
            return None
        params = request.get("params", {})
        try:
            result = self._dispatch_method(method, params)
        except MCPProtocolError as error:
            return _error_response(
                request_id, error.code, error.message, error.data
            )
        except Exception as error:  # pragma: no cover - defensive boundary
            self._diagnostic("internal error in {}: {}".format(method, error))
            return _error_response(
                request_id,
                -32603,
                "internal error",
                {"code": "internal_error"},
            )
        return _ok_response(request_id, result)

    def _dispatch_method(self, method: str, params: Any) -> Any:
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [dict(tool) for tool in TOOLS]}
        if method == "tools/call":
            return self._tools_call(params)
        if method == "resources/list":
            return self._resources_list(params)
        if method == "resources/read":
            return self._resources_read(params)
        raise MCPProtocolError(
            -32601,
            "method not found: " + method,
            {"code": "method_not_found"},
        )

    def _initialize(self, params: Any) -> Dict[str, Any]:
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise MCPProtocolError(
                -32602,
                "initialize params must be an object",
                {"code": "invalid_params"},
            )
        requested = params.get("protocolVersion")
        if requested is not None and not isinstance(requested, str):
            raise MCPProtocolError(
                -32602,
                "protocolVersion must be a string",
                {"code": "invalid_params"},
            )
        version = (
            requested
            if requested in SUPPORTED_PROTOCOL_VERSIONS
            else PROTOCOL_VERSION
        )
        return {
            "protocolVersion": version,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
            "instructions": (
                "Lares memory tools. Tenant and user are fixed by the process "
                "binding; tool arguments cannot choose them. relic_write needs "
                "source_turn_id, and memory_forget needs confirm=true."
            ),
        }

    # ------------------------------------------------------------------- tools
    def _tools_call(self, params: Any) -> Dict[str, Any]:
        if not isinstance(params, dict):
            raise MCPProtocolError(
                -32602,
                "tools/call params must be an object",
                {"code": "invalid_params"},
            )
        name = params.get("name")
        if not isinstance(name, str) or name not in _TOOL_BY_NAME:
            raise MCPProtocolError(
                -32602,
                "unknown tool",
                {"code": "unknown_tool", "tool": str(name)},
            )
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise MCPProtocolError(
                -32602,
                "tool arguments must be an object",
                {"code": "invalid_arguments"},
            )
        self._validate_arguments(name, arguments)

        trace = self._start_tool_trace(name, arguments, params)
        if trace is None:
            return self._tools_call_body(name, arguments, {})
        with capture_trace(trace):
            try:
                with trace.span(
                    TOOL_SPAN, tool_attributes(name, arguments)
                ) as span:
                    meta = self._span_meta(trace, span)
                    result = self._tools_call_body(name, arguments, meta)
                    if result.get("isError"):
                        span["status"] = "error"
                        trace.status = "error"
                    return result
            except BaseException:
                trace.status = "error"
                raise
            finally:
                trace.finish(status=trace.status)

    def _tools_call_body(
        self,
        name: str,
        arguments: Mapping[str, Any],
        meta: Mapping[str, str],
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        trace_id = meta.get("trace_id")
        try:
            payload, result_count, decision_id = self._execute_tool(
                name, arguments
            )
        except MCPToolError as error:
            latency = (time.perf_counter() - started) * 1000.0
            self._record_tool_call(
                name,
                latency,
                0,
                False,
                error.decision_id,
                error.code,
                trace_id=trace_id,
            )
            return self._tool_error(
                error.code,
                error.message,
                error.status,
                error.decision_id,
                meta=meta,
            )
        except Exception as error:  # pragma: no cover - defensive boundary
            latency = (time.perf_counter() - started) * 1000.0
            self._record_tool_call(
                name,
                latency,
                0,
                False,
                None,
                "internal_error",
                trace_id=trace_id,
            )
            self._diagnostic("internal error in tool {}: {}".format(name, error))
            raise MCPProtocolError(
                -32603,
                "internal error",
                {"code": "internal_error"},
            ) from error
        latency = (time.perf_counter() - started) * 1000.0
        self._record_tool_call(
            name,
            latency,
            result_count,
            True,
            decision_id,
            None,
            trace_id=trace_id,
        )
        return self._tool_success(payload, meta=meta)

    def _start_tool_trace(
        self,
        name: str,
        arguments: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> Optional[TraceCollector]:
        """Start one provenance row for an MCP tool call.

        The caller may pass ``traceparent`` beside ``arguments`` (or inside
        ``_meta``) to join its own trace. With no inbound context the call gets
        a fresh trace. A tracing failure never fails the tool call: the caller
        falls back to the untraced path.
        """

        if not getattr(self.app, "trace_enabled", False):
            return None
        try:
            parent = self._inbound_traceparent(params)
            sampled = (
                parent.sampled
                if parent is not None
                else should_sample(getattr(self.app, "trace_sample_rate", 1.0))
            )
            trace = TraceCollector(
                self.app.repo,
                turn_id="mcp:" + uuid.uuid4().hex,
                trace_id=parent.trace_id if parent is not None else new_trace_id(),
                tenant_id=self.tenant_id,
                user_id=self._user_id,
                parent_span_id=parent.span_id if parent is not None else None,
                metrics=getattr(self.app, "metrics", None),
                enabled=True,
                clock=getattr(self.app, "now", None),
                root_name=MCP_ROOT_SPAN,
                exporter=getattr(self.app, "trace_exporter", None),
                sampled=sampled,
            )
            trace.set(
                {
                    "tenant_id": self.tenant_id,
                    "mcp.method": "tools/call",
                    "mcp.tool": str(name),
                }
            )
            return trace
        except Exception as error:
            self._diagnostic(
                "could not start tool trace: " + type(error).__name__
            )
            return None

    @staticmethod
    def _inbound_traceparent(params: Mapping[str, Any]) -> Optional[TraceContext]:
        raw = params.get("traceparent")
        if not raw:
            meta = params.get("_meta")
            if isinstance(meta, Mapping):
                raw = meta.get("traceparent")
        return parse_traceparent(raw if isinstance(raw, str) else None)

    @staticmethod
    def _span_meta(trace: TraceCollector, span: Mapping[str, Any]) -> Dict[str, str]:
        span_id = str(span.get("span_id") or trace.current_span_id() or "")
        return {
            "trace_id": trace.trace_id,
            "span_id": span_id,
            "turn_id": trace.turn_id,
            "traceparent": format_traceparent(
                TraceContext(trace.trace_id, span_id, sampled=trace.sampled)
            ),
        }

    def _validate_arguments(
        self, name: str, arguments: Mapping[str, Any]
    ) -> None:
        for key in arguments:
            if key in IDENTITY_ARGUMENTS:
                raise MCPProtocolError(
                    -32602,
                    "{} is not a tool argument; identity comes from the process binding".format(
                        key
                    ),
                    {
                        "code": "identity_argument_forbidden",
                        "argument": key,
                    },
                )
        schema = _TOOL_BY_NAME[name]["inputSchema"]
        properties = schema.get("properties") or {}
        for key in arguments:
            if key not in properties:
                raise MCPProtocolError(
                    -32602,
                    "unknown argument: " + str(key),
                    {"code": "unknown_argument", "argument": str(key)},
                )
        for key in schema.get("required") or []:
            if key not in arguments:
                raise MCPProtocolError(
                    -32602,
                    "missing required argument: " + key,
                    {"code": "missing_argument", "argument": key},
                )
        for key, value in arguments.items():
            rule = properties[key]
            expected = rule.get("type")
            if expected == "string":
                if not isinstance(value, str):
                    raise _invalid_argument(key, "must be a string")
                if rule.get("minLength") and len(value.strip()) < int(
                    rule["minLength"]
                ):
                    raise _invalid_argument(key, "must not be empty")
                allowed = rule.get("enum")
                if allowed is not None and value not in allowed:
                    raise _invalid_argument(
                        key, "must be one of: " + ", ".join(allowed)
                    )
            elif expected == "integer":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise _invalid_argument(key, "must be an integer")
                minimum = rule.get("minimum")
                maximum = rule.get("maximum")
                if minimum is not None and value < int(minimum):
                    raise _invalid_argument(
                        key, "must be >= {}".format(minimum)
                    )
                if maximum is not None and value > int(maximum):
                    raise _invalid_argument(
                        key, "must be <= {}".format(maximum)
                    )
            elif expected == "boolean":
                if not isinstance(value, bool):
                    raise _invalid_argument(key, "must be a boolean")

    def _execute_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> Tuple[Dict[str, Any], int, Optional[str]]:
        if name == "relic_search":
            body = {
                "character_id": arguments["character_id"],
                "query": arguments["query"],
            }
            for key in ("top_k", "budget_tokens", "branch", "conversation_id"):
                if key in arguments:
                    body[key] = arguments[key]
            payload = self._request("POST", "/v1/retrieve", body)
            # The HTTP route returns the stable public citation projection; the
            # MCP tool contract additionally exposes the relic's provenance
            # (#51), so merge it in from the relics the same call returned.
            relics = {
                str(relic.get("id")): relic for relic in payload.get("relics") or []
            }
            enriched = []
            for citation in payload.get("citations") or []:
                merged = dict(citation)
                relic = relics.get(str(citation.get("memory_id"))) or {}
                for key in (
                    "kind",
                    "status",
                    "branch_id",
                    "source_turn",
                    "source_id",
                    "rank",
                ):
                    if key not in merged and key in relic:
                        merged[key] = relic[key]
                enriched.append(merged)
            payload = dict(payload)
            payload["citations"] = enriched
            return payload, len(enriched), None

        if name == "relic_write":
            body = {
                "text": arguments["text"],
                "source_turn_id": arguments["source_turn_id"],
            }
            for key in ("kind", "branch"):
                if key in arguments:
                    body[key] = arguments[key]
            payload = self._request(
                "POST",
                "/v1/characters/{}/memories".format(
                    _quote_path(str(arguments["character_id"]))
                ),
                body,
            )
            return payload, 1, None

        if name == "persona_render":
            payload = self._request(
                "GET",
                "/v1/characters/{}".format(
                    _quote_path(str(arguments["character_id"]))
                ),
            )
            return payload, 1, None

        if name == "memory_forget":
            memory_id = str(arguments["memory_id"])
            if arguments.get("confirm") is not True:
                decision_id = self._record_forget_decision(
                    memory_id, outcome="refused", confirm=False
                )
                raise MCPToolError(
                    400,
                    "confirmation_required",
                    "memory_forget requires confirm=true",
                    decision_id=decision_id,
                )
            try:
                payload = self._request(
                    "DELETE",
                    "/v1/memories/{}".format(_quote_path(memory_id)),
                )
            except MCPToolError as error:
                decision_id = self._record_forget_decision(
                    memory_id, outcome="failed", confirm=True
                )
                error.decision_id = decision_id
                raise
            decision_id = self._record_forget_decision(
                memory_id, outcome="deleted", confirm=True
            )
            payload = dict(payload)
            payload["decision_id"] = decision_id
            return payload, 1, decision_id

        raise MCPProtocolError(
            -32602,
            "unknown tool",
            {"code": "unknown_tool", "tool": name},
        )

    def _request(
        self, method: str, path: str, body: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        headers: Dict[str, str] = {}
        if self.token:
            headers["Authorization"] = "Bearer " + str(self.token)
        status, payload = self.app.dispatch(
            method, path, body=body, headers=headers
        )
        if status >= 400:
            error = (
                payload.get("error")
                if isinstance(payload, dict)
                and isinstance(payload.get("error"), dict)
                else {}
            )
            raise MCPToolError(
                status,
                str(error.get("code") or "api_error"),
                str(error.get("message") or "request failed"),
            )
        return payload if isinstance(payload, dict) else {"data": payload}

    def _record_forget_decision(
        self, memory_id: str, *, outcome: str, confirm: bool
    ) -> Optional[str]:
        record = DecisionRecord.build(
            tenant_id=self.tenant_id,
            actor=self._user_id,
            action="memory_forget",
            subject=memory_id,
            inputs={
                "tool": "memory_forget",
                "memory_id": memory_id,
                "confirm": bool(confirm),
            },
            policy_version=self.app.policy_version,
            model_version=self.app.model_version,
            outcome=outcome,
            trace_id="mcp_" + uuid.uuid4().hex[:16],
            created_at=self.app.now(),
        )
        return record_decision(self.app.repo, record)

    def _record_tool_call(
        self,
        tool: str,
        latency_ms: float,
        result_count: int,
        ok: bool,
        decision_id: Optional[str],
        error_code: Optional[str],
        trace_id: Optional[str] = None,
    ) -> None:
        payload: Dict[str, Any] = {
            "tool": tool,
            "tenant_id": self.tenant_id,
            "user_id": self._user_id,
            "latency_ms": round(float(latency_ms), 3),
            "result_count": int(result_count),
            "ok": bool(ok),
        }
        if decision_id:
            payload["decision_id"] = decision_id
        if error_code:
            payload["error_code"] = str(error_code)
        if trace_id:
            payload["trace_id"] = str(trace_id)
        try:
            self.app.repo.append_event(
                {
                    "type": AUDIT_EVENT_TYPE,
                    "payload": payload,
                    "session_id": None,
                    "created_at": self.app.now(),
                }
            )
        except Exception as error:  # audit is loud, never fatal
            self._diagnostic("could not append MCP audit event: " + str(error))

    @staticmethod
    def _tool_success(
        payload: Dict[str, Any], *, meta: Optional[Mapping[str, str]] = None
    ) -> Dict[str, Any]:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        result = {
            "content": [{"type": "text", "text": text}],
            "structuredContent": payload,
            "isError": False,
        }
        if meta:
            result["_meta"] = dict(meta)
        return result

    @staticmethod
    def _tool_error(
        code: str,
        message: str,
        status: int,
        decision_id: Optional[str],
        *,
        meta: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        error: Dict[str, Any] = {
            "code": code,
            "message": message,
            "status": int(status),
        }
        if decision_id:
            error["decision_id"] = decision_id
        payload = {"error": error}
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        result = {
            "content": [{"type": "text", "text": text}],
            "structuredContent": payload,
            "isError": True,
        }
        if meta:
            result["_meta"] = dict(meta)
        return result

    # --------------------------------------------------------------- resources
    def _resources_list(self, params: Any) -> Dict[str, Any]:
        if params is not None and not isinstance(params, dict):
            raise MCPProtocolError(
                -32602,
                "resources/list params must be an object",
                {"code": "invalid_params"},
            )
        payload = self._request("GET", "/v1/characters?limit=100")
        resources: List[Dict[str, Any]] = []
        for character in payload.get("items") or []:
            character_id = str(character.get("id") or "")
            if not character_id:
                continue
            name = str(character.get("name") or character_id)
            resources.append(
                {
                    "uri": "lares://character/{}/card".format(character_id),
                    "name": name + " card",
                    "description": "Persona card and rendered system prompt",
                    "mimeType": "application/json",
                }
            )
            resources.append(
                {
                    "uri": "lares://character/{}/timeline".format(character_id),
                    "name": name + " timeline",
                    "description": "Memory timeline, including retired relics",
                    "mimeType": "application/json",
                }
            )
        return {"resources": resources}

    def _resources_read(self, params: Any) -> Dict[str, Any]:
        if not isinstance(params, dict):
            raise MCPProtocolError(
                -32602,
                "resources/read params must be an object",
                {"code": "invalid_params"},
            )
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise MCPProtocolError(
                -32602,
                "resources/read requires a string uri",
                {"code": "invalid_params"},
            )
        match = RESOURCE_PATTERN.fullmatch(uri)
        if match is None:
            raise _resource_not_found(uri)
        character_id, kind = match.group(1), match.group(2)
        if kind == "card":
            try:
                payload = self._request(
                    "GET",
                    "/v1/characters/{}".format(_quote_path(character_id)),
                )
            except MCPToolError as error:
                if error.status == 404:
                    raise _resource_not_found(uri)
                raise MCPProtocolError(
                    -32000,
                    "resource is unavailable",
                    {"code": "resource_unavailable", "uri": uri},
                )
        else:
            try:
                listing = self._request(
                    "GET",
                    "/v1/characters/{}/memories?status=all&limit=100".format(
                        _quote_path(character_id)
                    ),
                )
            except MCPToolError as error:
                if error.status == 404:
                    raise _resource_not_found(uri)
                raise MCPProtocolError(
                    -32000,
                    "resource is unavailable",
                    {"code": "resource_unavailable", "uri": uri},
                )
            payload = {
                "character_id": character_id,
                "items": listing.get("items") or [],
                "next_cursor": listing.get("next_cursor"),
            }
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": text,
                }
            ]
        }

    # ---------------------------------------------------------------- internals
    def _write(self, response: Dict[str, Any]) -> None:
        self.output_stream.write(
            json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        flush = getattr(self.output_stream, "flush", None)
        if flush is not None:
            flush()

    def _diagnostic(self, message: str) -> None:
        try:
            self.error_stream.write("lares mcp: " + message + "\n")
            flush = getattr(self.error_stream, "flush", None)
            if flush is not None:
                flush()
        except Exception:  # pragma: no cover - stderr must never break a turn
            pass


def serve_stdio(
    app: App,
    *,
    tenant_id: Optional[str] = None,
    token: Optional[str] = None,
    input_stream: Optional[IO[str]] = None,
    output_stream: Optional[IO[str]] = None,
    error_stream: Optional[IO[str]] = None,
) -> int:
    server = MCPStdioServer(
        app,
        tenant_id=tenant_id,
        token=token,
        input_stream=input_stream,
        output_stream=output_stream,
        error_stream=error_stream,
    )
    return server.serve()


def audit_mcp(repository: Any, *, limit: int = 100) -> Dict[str, Any]:
    """Read the durable MCP call journal, newest first, plus a by-tool rollup."""

    bounded = max(1, min(int(limit), 1000))
    events = repository.list_events(
        event_type=AUDIT_EVENT_TYPE, limit=bounded
    )
    calls: List[Dict[str, Any]] = []
    by_tool: Dict[str, Dict[str, Any]] = {}
    for event in events:
        payload = event.get("payload") or {}
        if not isinstance(payload, dict):
            continue
        tool = str(payload.get("tool") or "unknown")
        call = {
            "tool": tool,
            "tenant_id": str(payload.get("tenant_id") or ""),
            "user_id": str(payload.get("user_id") or ""),
            "latency_ms": float(payload.get("latency_ms") or 0.0),
            "result_count": int(payload.get("result_count") or 0),
            "ok": bool(payload.get("ok")),
            "decision_id": payload.get("decision_id"),
            "error_code": payload.get("error_code"),
            "created_at": event.get("created_at"),
        }
        calls.append(call)
        rollup = by_tool.setdefault(
            tool,
            {"calls": 0, "results": 0, "latency_ms": 0.0},
        )
        rollup["calls"] += 1
        rollup["results"] += call["result_count"]
        rollup["latency_ms"] += call["latency_ms"]
    for rollup in by_tool.values():
        count = max(1, int(rollup["calls"]))
        rollup["avg_latency_ms"] = round(rollup["latency_ms"] / count, 3)
        rollup["latency_ms"] = round(rollup["latency_ms"], 3)
    return {"calls": calls, "count": len(calls), "by_tool": by_tool}


def render_mcp_audit(report: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(dict(report), indent=2, sort_keys=True, ensure_ascii=False)
    calls = list(report.get("calls") or [])
    if not calls:
        return "no MCP tool calls recorded"
    lines = ["MCP tool calls: {}".format(report.get("count") or len(calls))]
    lines.append("by tool:")
    by_tool = report.get("by_tool") or {}
    for tool in sorted(by_tool):
        rollup = by_tool[tool]
        lines.append(
            "  {tool}: calls={calls} avg_latency_ms={latency} results={results}".format(
                tool=tool,
                calls=rollup.get("calls", 0),
                latency=rollup.get("avg_latency_ms", 0.0),
                results=rollup.get("results", 0),
            )
        )
    lines.append("")
    lines.append(
        "{:<16} {:<12} {:>10} {:>7} {:<4} {}".format(
            "TOOL", "TENANT", "latency_ms", "results", "ok", "decision"
        )
    )
    for call in calls:
        lines.append(
            "{:<16} {:<12} {:>10.3f} {:>7} {:<4} {}".format(
                str(call.get("tool") or "")[:16],
                str(call.get("tenant_id") or "")[:12],
                float(call.get("latency_ms") or 0.0),
                int(call.get("result_count") or 0),
                "yes" if call.get("ok") else "no",
                call.get("decision_id") or "-",
            )
        )
    return "\n".join(lines)


def _invalid_argument(argument: str, reason: str) -> MCPProtocolError:
    return MCPProtocolError(
        -32602,
        "invalid argument {}: {}".format(argument, reason),
        {"code": "invalid_argument", "argument": argument},
    )


def _resource_not_found(uri: str) -> MCPProtocolError:
    return MCPProtocolError(
        -32002,
        "resource not found",
        {"code": "resource_not_found", "uri": uri},
    )


def _quote_path(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")


def _ok_response(request_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def _error_response(
    request_id: Any,
    code: int,
    message: str,
    data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error}
