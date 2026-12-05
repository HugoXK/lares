"""Transport-independent client behaviour: retries, pagination, typed errors."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdks" / "python"))

from lares_sdk import (  # noqa: E402
    LaresApiError,
    LaresClient,
    LaresConnectionError,
    LaresPaginationError,
    LaresProtocolError,
    Response,
)


class ScriptedTransport:
    def __init__(self, script: List[Any]) -> None:
        self.script = list(script)
        self.calls: List[Any] = []

    def request(self, method, path, *, headers=None, body=None, timeout=None):
        self.calls.append((method, path, dict(headers or {}), body))
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def json_response(status: int, payload: Dict[str, Any], **headers: str) -> Response:
    return Response(
        status=status,
        headers={"Content-Type": "application/json", **headers},
        body=json.dumps(payload).encode("utf-8"),
    )


class RetryTests(unittest.TestCase):
    def test_retry_after_seconds_is_honoured(self):
        transport = ScriptedTransport(
            [
                Response(503, {"Retry-After": "2.5"}, b"{}"),
                json_response(200, {"status": "ok"}),
            ]
        )
        sleeps: List[float] = []
        client = LaresClient(
            transport=transport,
            sleep=sleeps.append,
            max_attempts=2,
            backoff_base=10.0,
        )
        self.assertEqual(client.get_health(), {"status": "ok"})
        self.assertEqual(sleeps, [2.5])
        self.assertEqual(len(transport.calls), 2)

    def test_backoff_is_jittered_and_capped(self):
        transport = ScriptedTransport(
            [Response(503, {}, b"{}"), Response(503, {}, b"{}"), Response(503, {}, b"{}")]
        )
        sleeps: List[float] = []
        client = LaresClient(
            transport=transport,
            sleep=sleeps.append,
            max_attempts=3,
            backoff_base=1.0,
            backoff_cap=1.5,
            rand=lambda: 1.0,
        )
        with self.assertRaises(LaresApiError) as caught:
            client.get_health()
        self.assertEqual(sleeps, [1.0, 1.5])
        self.assertEqual(caught.exception.status, 503)
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(len(transport.calls), 3)

    def test_non_idempotent_post_is_never_retried(self):
        transport = ScriptedTransport([Response(503, {}, b"{}")])
        sleeps: List[float] = []
        client = LaresClient(
            transport=transport, sleep=sleeps.append, max_attempts=4
        )
        with self.assertRaises(LaresApiError):
            client.post_characters({"name": "No retry"})
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(sleeps, [])

    def test_connection_errors_are_retried_only_for_idempotent_methods(self):
        get_transport = ScriptedTransport(
            [LaresConnectionError("boom"), json_response(200, {"ok": True})]
        )
        client = LaresClient(
            transport=get_transport, sleep=lambda _: None, max_attempts=2
        )
        self.assertEqual(client.get_ready(), {"ok": True})
        self.assertEqual(len(get_transport.calls), 2)

        post_transport = ScriptedTransport([LaresConnectionError("boom")])
        client = LaresClient(
            transport=post_transport, sleep=lambda _: None, max_attempts=4
        )
        with self.assertRaises(LaresConnectionError):
            client.post_characters({"name": "No retry"})
        self.assertEqual(len(post_transport.calls), 1)


class ProtocolTests(unittest.TestCase):
    def test_malformed_json_raises_the_typed_protocol_error(self):
        transport = ScriptedTransport(
            [Response(200, {"Content-Type": "application/json"}, b"not-json")]
        )
        client = LaresClient(transport=transport, max_attempts=1)
        with self.assertRaises(LaresProtocolError) as caught:
            client.get_health()
        self.assertIn("not valid JSON", str(caught.exception))


class TypedErrorTests(unittest.TestCase):
    def test_error_carries_code_message_request_id_and_retryable(self):
        transport = ScriptedTransport(
            [
                Response(
                    429,
                    {"X-Request-Id": "req_123", "Retry-After": "0"},
                    json.dumps(
                        {"error": {"code": "rate_limited", "message": "slow down"}}
                    ).encode("utf-8"),
                )
            ]
        )
        client = LaresClient(transport=transport, max_attempts=1)
        with self.assertRaises(LaresApiError) as caught:
            client.get_health()
        error = caught.exception
        self.assertEqual(error.status, 429)
        self.assertEqual(error.code, "rate_limited")
        self.assertEqual(error.message, "slow down")
        self.assertEqual(error.request_id, "req_123")
        self.assertTrue(error.retryable)

    def test_4xx_is_not_retryable_unless_it_is_429(self):
        transport = ScriptedTransport(
            [
                Response(
                    404,
                    {},
                    json.dumps(
                        {"error": {"code": "not_found", "message": "missing"}}
                    ).encode("utf-8"),
                )
            ]
        )
        client = LaresClient(transport=transport, max_attempts=3)
        with self.assertRaises(LaresApiError) as caught:
            client.get_characters_by_character_id("nope")
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(len(transport.calls), 1)

    def test_repr_redacts_authorization(self):
        error = LaresApiError(
            401,
            "unauthorized",
            "missing or invalid bearer token",
            request_id="req_1",
            retryable=False,
            request_headers={"Authorization": "Bearer super-secret-token"},
        )
        text = repr(error)
        self.assertNotIn("super-secret-token", text)
        self.assertIn("<redacted>", text)
        self.assertIn("req_1", text)


class PaginationTests(unittest.TestCase):
    def test_paginate_walks_next_cursor_to_exhaustion(self):
        pages = {
            None: {"items": [{"id": "a"}, {"id": "b"}], "next_cursor": "c1"},
            "c1": {"items": [{"id": "c"}, {"id": "d"}], "next_cursor": "c2"},
            "c2": {"items": [{"id": "e"}], "next_cursor": None},
        }
        seen: List[Optional[str]] = []

        def operation(*, cursor=None, limit=None):
            seen.append(cursor)
            return pages[cursor]

        client = LaresClient(transport=ScriptedTransport([]))
        ids = [item["id"] for item in client.paginate(operation, limit=2)]
        self.assertEqual(ids, ["a", "b", "c", "d", "e"])
        self.assertEqual(seen, [None, "c1", "c2"])

    def test_paginate_has_a_hard_page_cap(self):
        def operation(*, cursor=None, limit=None):
            return {"items": [{"id": "x"}], "next_cursor": "again"}

        client = LaresClient(transport=ScriptedTransport([]), max_pages=3)
        with self.assertRaises(LaresPaginationError):
            list(client.paginate(operation))

    def test_paginate_rejects_a_payload_without_items(self):
        def operation(*, cursor=None, limit=None):
            return {"next_cursor": None}

        client = LaresClient(transport=ScriptedTransport([]))
        with self.assertRaises(LaresPaginationError):
            list(client.paginate(operation))

    def test_paginate_rejects_a_repeated_cursor(self):
        def operation(*, cursor=None, limit=None):
            return {"items": [{"id": "x"}], "next_cursor": "same"}

        client = LaresClient(transport=ScriptedTransport([]), max_pages=10)
        with self.assertRaises(LaresPaginationError):
            list(client.paginate(operation))


if __name__ == "__main__":
    unittest.main()
