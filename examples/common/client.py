"""A copyable, standard-library-only client for the Lares HTTP API.

It never imports :mod:`lares`, so an integrator can lift it into their project.
"""

import http.client
import json
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import urlencode, urlsplit


class LaresError(Exception):
    """A non-2xx answer, carrying the status and the parsed body."""

    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self.body = body
        super().__init__("Lares API {}: {}".format(status, body))


class LaresClient:
    def __init__(
        self, base_url: str, api_key: Optional[str] = None, timeout: float = 30.0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def _request(
        self, method: str, path: str, body: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        data = None
        headers = self._headers()
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as error:
            raw = error.read().decode("utf-8", "replace")
            try:
                parsed: Any = json.loads(raw)
            except ValueError:
                parsed = raw
            raise LaresError(error.code, parsed) from None

    def create_character(self, name: str, **fields: Any) -> Dict[str, Any]:
        return self._request("POST", "/v1/characters", {"name": name, **fields})

    def create_conversation(self, character_id: str) -> Dict[str, Any]:
        return self._request(
            "POST", "/v1/conversations", {"character_id": character_id}
        )

    def get_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        path = "/v1/conversations/{}/messages".format(conversation_id)
        return self._request("GET", path).get("items", [])

    def post_message(self, conversation_id: str, text: str) -> Dict[str, Any]:
        path = "/v1/conversations/{}/messages".format(conversation_id)
        return self._request("POST", path, {"text": text})

    def stream_message(self, conversation_id: str, text: str) -> Iterator[str]:
        """Yield reply chunks from the SSE route; an error frame raises."""

        parts = urlsplit(self.base_url)
        secure = parts.scheme == "https"
        connection_cls = (
            http.client.HTTPSConnection if secure else http.client.HTTPConnection
        )
        connection = connection_cls(
            parts.hostname, parts.port or (443 if secure else 80), timeout=self.timeout
        )
        path = "{}/v1/conversations/{}/messages?{}".format(
            parts.path.rstrip("/"), conversation_id, urlencode({"stream": "1"})
        )
        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        headers["Content-Type"] = "application/json"
        try:
            connection.request(
                "POST",
                path,
                body=json.dumps({"text": text}).encode("utf-8"),
                headers=headers,
            )
            response = connection.getresponse()
            if response.status >= 400:
                raw = response.read().decode("utf-8", "replace")
                raise LaresError(response.status, json.loads(raw) if raw else {})
            event = None
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                if not line:
                    event = None
                elif line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    payload = json.loads(line[5:].strip())
                    if event == "chunk":
                        yield str(payload.get("text") or "")
                    elif event == "error":
                        raise LaresError(500, payload)
                    elif event == "done":
                        break
        finally:
            connection.close()

    def search_memories(
        self, character_id: str, query: Optional[str] = None, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """One page of relics, optionally filtered by a case-insensitive substring."""

        path = "/v1/characters/{}/memories?{}".format(
            character_id, urlencode({"limit": limit})
        )
        items = self._request("GET", path).get("items", [])
        if not query:
            return items
        needle = query.casefold()
        return [
            item
            for item in items
            if needle in str(item.get("text") or "").casefold()
        ]

    def branch(self, conversation_id: str) -> Dict[str, Any]:
        path = "/v1/conversations/{}/branch".format(conversation_id)
        return self._request("POST", path, {})

    def rollback(self, conversation_id: str, to_turn: int = 0) -> Dict[str, Any]:
        path = "/v1/conversations/{}/rollback".format(conversation_id)
        return self._request("POST", path, {"to_turn": to_turn})
