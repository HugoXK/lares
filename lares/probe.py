"""Synthetic probe for a served deployment (#61 P58).

The probe exercises the paths a user needs, in order: readiness, character,
conversation, chat turn, memory write, memory read and a proactive decision.
It runs under the caller's tenant (a dedicated probe key), uses the served
model rather than importing the app, and every request has a bound so a dead
host fails the probe instead of hanging a release job.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

Request = Callable[[str, str, Optional[Dict[str, Any]]], Tuple[int, Dict[str, Any]]]
DEFAULT_TIMEOUT = 5.0


class ProbeFailure(RuntimeError):
    """One scripted step failed; the probe stops at that step."""

    def __init__(self, step: str, detail: str) -> None:
        super().__init__(f"{step}: {detail}")
        self.step = step
        self.detail = detail


def _http_request(
    base_url: str, token: Optional[str], timeout: float
) -> Request:
    root = base_url.rstrip("/")

    def request(
        method: str, path: str, body: Optional[Dict[str, Any]]
    ) -> Tuple[int, Dict[str, Any]]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"content-type": "application/json"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        call = urllib.request.Request(
            root + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(call, timeout=timeout) as response:
                status = response.status
                raw = response.read()
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read()
        except (OSError, ValueError) as error:
            raise ProbeFailure(path, str(error)) from error
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            payload = {}
        return status, payload

    return request


def _expect(
    step: str,
    response: Tuple[int, Dict[str, Any]],
    code: int = 200,
) -> Dict[str, Any]:
    status, payload = response
    if status != code:
        raise ProbeFailure(step, f"HTTP {status}: {payload}")
    return payload


def run_probe(
    base_url: str,
    *,
    token: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
    request: Optional[Request] = None,
) -> Dict[str, Any]:
    """Run the scripted probe and return a deterministic report document."""

    call = request or _http_request(base_url, token, timeout)
    steps: List[Dict[str, Any]] = []
    started = time.perf_counter()
    state: Dict[str, Any] = {}

    def step(name: str, action: Callable[[], None]) -> None:
        at = time.perf_counter()
        try:
            action()
        except ProbeFailure as error:
            detail = (
                error.detail
                if error.step == name
                else f"{error.step}: {error.detail}"
            )
            steps.append(
                {
                    "step": name,
                    "ok": False,
                    "duration_ms": _ms(at),
                    "detail": detail,
                }
            )
            raise ProbeFailure(name, detail) from error
        except Exception as error:  # noqa: BLE001 - a probe must name its failure
            # A 2xx response whose body is missing a key is a step failure, not a
            # traceback: the wrong-host / version-skew case is what the probe is
            # for, and the report has to name the step that saw it.
            detail = f"{type(error).__name__}: {error}"
            steps.append(
                {
                    "step": name,
                    "ok": False,
                    "duration_ms": _ms(at),
                    "detail": detail,
                }
            )
            raise ProbeFailure(name, detail) from error
        steps.append({"step": name, "ok": True, "duration_ms": _ms(at)})

    suffix = uuid.uuid4().hex[:10]
    try:
        step(
            "readiness",
            lambda: _expect("readiness", call("GET", "/ready", None)),
        )

        def create_character() -> None:
            payload = _expect(
                "character",
                call(
                    "POST",
                    "/v1/characters",
                    {
                        "name": f"Probe {suffix}",
                        "description": "Synthetic probe character.",
                        "system_prompt": "You are the probe. Answer briefly.",
                    },
                ),
                201,
            )
            state["character_id"] = payload["id"]

        step("character", create_character)

        def create_conversation() -> None:
            payload = _expect(
                "conversation",
                call(
                    "POST",
                    "/v1/conversations",
                    {"character_id": state["character_id"]},
                ),
                201,
            )
            state["conversation_id"] = payload["id"]

        step("conversation", create_conversation)

        def chat() -> None:
            payload = _expect(
                "chat",
                call(
                    "POST",
                    f"/v1/conversations/{state['conversation_id']}/messages",
                    {"text": "Probe check-in: are you there?"},
                ),
            )
            state["turn"] = payload["turn"]

        step("chat", chat)

        def write_memory() -> None:
            payload = _expect(
                "memory-write",
                call(
                    "POST",
                    f"/v1/characters/{state['character_id']}/memories",
                    {
                        "kind": "fact",
                        "text": f"The probe ran at {suffix}.",
                        "source_turn_id": state["turn"],
                    },
                ),
                201,
            )
            state["memory_id"] = payload["memory"]["id"]

        step("memory-write", write_memory)

        def read_memory() -> None:
            payload = _expect(
                "memory-read",
                call(
                    "GET",
                    f"/v1/characters/{state['character_id']}/memories",
                    None,
                ),
            )
            ids = {item.get("id") for item in payload.get("items") or []}
            if state["memory_id"] not in ids:
                raise ProbeFailure(
                    "memory-read", "the written relic is not in the read page"
                )

        step("memory-read", read_memory)
        step(
            "proactive",
            lambda: _expect(
                "proactive",
                call(
                    "POST",
                    "/v1/proactive/decide",
                    {
                        "character_id": state["character_id"],
                        "user_id": f"probe-{suffix}",
                        "candidates": [
                            {
                                "kind": "check_in",
                                "relationship_gain": 1.0,
                                "event_value": 1.0,
                                "interruption_cost": 0.0,
                            }
                        ],
                    },
                ),
            ),
        )
        ok, failed = True, None
    except ProbeFailure as error:
        ok, failed = False, error.step

    return {
        "ok": ok,
        "failed_step": failed,
        "base_url": _display_base_url(base_url),
        "steps": steps,
        "duration_ms": _ms(started),
    }


def _display_base_url(base_url: str) -> str:
    """The base URL with any userinfo removed, for reports and logs."""

    split = urllib.parse.urlsplit(base_url)
    if "@" not in split.netloc:
        return base_url
    host = split.hostname or ""
    if split.port:
        host = f"{host}:{split.port}"
    return urllib.parse.urlunsplit(
        (split.scheme, host, split.path, split.query, split.fragment)
    )


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)
