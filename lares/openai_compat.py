"""OpenAI-compatible chat completions (issue #52).

This module is the wire-format boundary only: it validates and shapes the
OpenAI request/response/SSE objects. The turn itself is served by
``App.chat_completions`` / ``App.open_chat_completions_stream``, which reuse the
native prelude, retrieval, screening, generation, and citation helpers. Keeping
the shape here means the compatibility surface can be reviewed without touching
the chat path, and a future OpenAI revision does not reach into the service.

Non-standard additions are deliberate and documented in ``docs/API.md``:

* ``lares`` on the completion/finish chunk carries ``turn_id``, ``citations``
  and ``usage``;
* ``usage.estimated`` says whether the token counts came from the provider
  ledger or were estimated from the text;
* errors use the service envelope ``{"error": {code, message, type, param}}``.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from .errors import ApiError, LaresError

MODEL_PREFIX = "lares:"
DONE_FRAME = "data: [DONE]\n\n"
_DELTA_RE = re.compile(r"\S+\s*|\s+")

_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    402: "quota_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "invalid_request_error",
    415: "invalid_request_error",
    429: "rate_limit_error",
    500: "server_error",
    502: "api_error",
    503: "api_error",
}


def error_type(status: int) -> str:
    return _ERROR_TYPES.get(int(status), "api_error")


def compat_error(
    status: int,
    code: str,
    message: str,
    *,
    param: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> ApiError:
    """An ``ApiError`` whose body already has OpenAI's error-member fields."""

    payload: Dict[str, Any] = {"type": error_type(status), "param": param}
    if extra:
        payload.update(extra)
    return ApiError(status, code, message, payload)


def adapt_error(
    error: LaresError, *, param: Optional[str] = None, remap_policy: bool = False
) -> LaresError:
    """Re-raise a native error in the compat envelope, keeping code/message.

    Input policy blocks leave the native path as ``403 policy_blocked`` so the
    native route keeps its historical status. The compat route maps that one
    case to 400, which is what an OpenAI client expects from a rejected prompt.
    """

    status = error.status
    if remap_policy and status == 403 and error.code == "policy_blocked":
        status = 400
    extra = dict(error.extra)
    extra.setdefault("type", error_type(status))
    extra.setdefault("param", param)
    return LaresError(
        error.message, status=status, code=error.code, extra=extra
    )


def unknown_model(model: str) -> ApiError:
    return compat_error(
        400,
        "unknown_model",
        f"unknown model {model!r}; configure LARES_OPENAI_MODELS or use "
        f"'{MODEL_PREFIX}<character_id>'",
        param="model",
    )


def unknown_character(character_id: str) -> ApiError:
    return compat_error(
        400,
        "unknown_model",
        f"unknown character {character_id!r} in this tenant",
        param="metadata.character_id",
    )


@dataclass(frozen=True)
class ChatCompletionRequest:
    model: str
    prompt: str
    conversation_id: str
    character_id: Optional[str] = None
    stream: bool = False
    include_usage: bool = False


def parse_request(body: Any) -> ChatCompletionRequest:
    """Validate the public request shape and return only what the turn needs.

    Prior ``messages`` entries are accepted for client compatibility but are
    not replayed: the Lares conversation is the single history source, so
    persona, memory and history are assembled exactly once by the native path.
    """

    if not isinstance(body, dict):
        raise compat_error(
            400, "invalid_request", "request body must be a JSON object"
        )

    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise compat_error(
            400, "invalid_request", "model is required", param="model"
        )

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise compat_error(
            400,
            "invalid_request",
            "messages must be a non-empty array",
            param="messages",
        )
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise compat_error(
                400,
                "invalid_request",
                "each message must be an object",
                param=f"messages[{index}]",
            )
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise compat_error(
                400,
                "invalid_request",
                f"unsupported message role {role!r}",
                param=f"messages[{index}].role",
            )
        if not isinstance(message.get("content"), str):
            raise compat_error(
                400,
                "invalid_request",
                "message content must be a string",
                param=f"messages[{index}].content",
            )
    if messages[-1]["role"] != "user":
        raise compat_error(
            400,
            "invalid_request",
            "the last message must have role 'user'",
            param="messages",
        )
    prompt = messages[-1]["content"]
    if not prompt.strip():
        raise compat_error(
            400,
            "invalid_request",
            "the last user message must not be empty",
            param="messages[-1].content",
        )

    # Tool calling is out of this slice. Reject it instead of silently dropping
    # the parameter and answering as if no tool had been offered.
    for name in ("tools", "functions", "tool_choice"):
        if body.get(name):
            raise compat_error(
                400,
                "unsupported_parameter",
                f"{name} is not supported by this endpoint",
                param=name,
            )

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise compat_error(
            400, "invalid_request", "stream must be a boolean", param="stream"
        )

    include_usage = False
    stream_options = body.get("stream_options")
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            raise compat_error(
                400,
                "invalid_request",
                "stream_options must be an object",
                param="stream_options",
            )
        unknown = sorted(set(stream_options) - {"include_usage"})
        if unknown:
            raise compat_error(
                400,
                "invalid_request",
                f"unsupported stream_options field {unknown[0]!r}",
                param=f"stream_options.{unknown[0]}",
            )
        if not isinstance(stream_options.get("include_usage", False), bool):
            raise compat_error(
                400,
                "invalid_request",
                "include_usage must be a boolean",
                param="stream_options.include_usage",
            )
        include_usage = bool(stream_options.get("include_usage", False))
        if include_usage and not stream:
            raise compat_error(
                400,
                "invalid_request",
                "stream_options.include_usage requires stream=true",
                param="stream_options.include_usage",
            )

    n = body.get("n")
    if n is not None and (
        isinstance(n, bool) or not isinstance(n, int) or n != 1
    ):
        raise compat_error(
            400, "invalid_request", "only n=1 is supported", param="n"
        )

    metadata = body.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise compat_error(
            400, "invalid_request", "metadata must be an object", param="metadata"
        )
    conversation_id = (metadata or {}).get("conversation_id")
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise compat_error(
            400,
            "missing_conversation",
            "metadata.conversation_id is required",
            param="metadata.conversation_id",
        )

    character_id = (metadata or {}).get("character_id")
    if character_id is not None:
        if not isinstance(character_id, str) or not character_id.strip():
            raise compat_error(
                400,
                "invalid_request",
                "metadata.character_id must be a character id string",
                param="metadata.character_id",
            )
        character_id = character_id.strip()

    return ChatCompletionRequest(
        model=model.strip(),
        prompt=prompt,
        conversation_id=conversation_id,
        character_id=character_id,
        stream=stream,
        include_usage=include_usage,
    )


def new_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex


def delta_parts(text: str):
    """Split a delivered reply into SSE-sized deltas that rejoin exactly."""

    return _DELTA_RE.findall(text) or ([text] if text else [])


def usage_payload(
    prompt_tokens: int, completion_tokens: int, *, estimated: bool
) -> Dict[str, Any]:
    prompt_tokens = max(0, int(prompt_tokens))
    completion_tokens = max(0, int(completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated": bool(estimated),
    }


def completion_object(
    *,
    completion_id: str,
    created: int,
    model: str,
    reply: str,
    usage: Mapping[str, Any],
    lares: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": dict(usage),
        "lares": dict(lares),
    }


def chunk_object(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: Optional[Mapping[str, Any]] = None,
    finish_reason: Optional[str] = None,
    lares: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": dict(delta or {}),
                "finish_reason": finish_reason,
            }
        ],
    }
    if lares is not None:
        payload["lares"] = dict(lares)
    return payload


def usage_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    usage: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": dict(usage),
    }


def sse(payload: Mapping[str, Any]) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
