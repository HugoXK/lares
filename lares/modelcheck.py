"""One-call preflight for the configured model provider.

``lares doctor`` deliberately makes no network call: it reports whether a
provider is configured, not whether it answers. That leaves a wrong key, a
wrong model id, or a blocked egress path to be discovered by a user turn that
fails with ``502``. This module is the explicit, cheap probe an operator runs
before or after a deploy: one completion, a bounded output, and an actionable
reason when it fails.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from .config import Config
from .errors import UpstreamError
from .llm import OpenAICompatibleGateway
from .persona import PersonaSpec

#: A preflight is not a persona turn: it asks for one short answer and lets the
#: rest of the prompt machinery stay out of the way.
PREFLIGHT_CARD = {
    "name": "Preflight",
    "description": "A provider health check.",
    "personality": "Direct and brief.",
    "system_prompt": "Reply with exactly one word: pong.",
    "greeting": "pong",
    "canon": [],
}
PREFLIGHT_TOKENS = 32
MAX_PREFLIGHT_TIMEOUT = 30.0


def check_model(
    config: Optional[Config] = None,
    *,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Send one tiny completion and report what the provider actually did.

    The result never contains the API key. ``reason`` is ``not_configured``
    when no provider is set, the error code when the provider failed, or
    ``deterministic`` when the reference gateway would be used. The caller
    decides the exit code; this function never raises for a provider failure.
    """

    config = config or Config.from_env()
    base_url = config.model_base_url
    api_key = config.model_api_key
    if not base_url or not api_key:
        return {
            "ok": False,
            "configured": False,
            "reason": "not_configured",
            "message": (
                "LARES_MODEL_BASE_URL and LARES_MODEL_API_KEY are not both set; "
                "the deterministic gateway would answer instead"
            ),
            "model": config.model_name,
        }

    gateway = OpenAICompatibleGateway(
        base_url,
        api_key,
        config.model_name,
        timeout=min(timeout or config.model_timeout, MAX_PREFLIGHT_TIMEOUT),
        max_tokens=PREFLIGHT_TOKENS,
    )
    spec = PersonaSpec.from_card(PREFLIGHT_CARD)
    started = time.monotonic()
    try:
        reply = gateway.reply(spec, [], "ping")
    except UpstreamError as error:
        result: Dict[str, Any] = {
            "ok": False,
            "configured": True,
            "reason": error.code,
            "message": error.message,
            "model": config.model_name,
            "base_url": base_url,
            "latency_ms": round((time.monotonic() - started) * 1000.0, 1),
        }
        for key in ("provider_status", "hint", "detail"):
            if error.extra.get(key) is not None:
                result[key] = error.extra[key]
        return result

    return {
        "ok": True,
        "configured": True,
        "reason": "ok",
        "model": config.model_name,
        "served_model": getattr(gateway, "last_model", None) or config.model_name,
        "base_url": base_url,
        "latency_ms": round((time.monotonic() - started) * 1000.0, 1),
        "reply": reply[:80],
    }
