"""Record chat calls and replay them offline (#231, P65 slice a).

Keyed by the canonical request hash over ``(model, messages, temperature,
params)``. A missing fixture raises ``MissingFixture`` and never falls through
to a transport; every value is redacted before it is written. Nothing in
production imports this yet: wiring a call site is slice b.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

SCHEMA_VERSION = 1

_REDACTION_RULES = (
    ("authorization",
     re.compile(r"(?i)(authorization\s*:\s*)(?:bearer\s+)?[^\s,;\"']+"),
     r"\1[redacted]"),
    ("api_key", re.compile(r"(?i)(\bapi[_-]?key\s*=\s*)[^\s,;&\"']+"),
     r"\1[redacted]"),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"), "sk-[redacted]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
     "[redacted-email]"),
)


class FixtureError(RuntimeError):
    """Base class for fixture problems."""


class MissingFixture(FixtureError):
    """Replay had no recording for this request; there is no network fallback."""


def redact_text(text: str) -> Tuple[str, Dict[str, int]]:
    """Rewrite secrets in ``text``; return the text and a per-kind count."""

    counts: Dict[str, int] = {}
    for kind, pattern, replacement in _REDACTION_RULES:
        text, hits = pattern.subn(replacement, text)
        if hits:
            counts[kind] = counts.get(kind, 0) + hits
    return text, counts


def _redact_value(value: Any, counts: Dict[str, int]) -> Any:
    if isinstance(value, str):
        text, hits = redact_text(value)
        for kind, count in hits.items():
            counts[kind] = counts.get(kind, 0) + count
        return text
    if isinstance(value, dict):
        return {key: _redact_value(item, counts) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, counts) for item in value]
    return value


@dataclass(frozen=True)
class ChatRequest:
    """The part of a chat call a fixture is keyed by."""

    model: str
    messages: Sequence[Mapping[str, str]]
    temperature: float = 0.0
    params: Mapping[str, Any] = field(default_factory=dict)

    def canonical(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "messages": [dict(message) for message in self.messages],
            "temperature": float(self.temperature),
            "params": dict(self.params),
        }

    def digest(self) -> str:
        body = json.dumps(
            self.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(body.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Fixture:
    """One recorded chat call: schema, the request it answers, the reply."""

    schema_version: int
    request_hash: str
    model: str
    temperature: float
    redaction_manifest: Dict[str, Any]
    reply: str
    chunks: Tuple[str, ...] = ()
    request: Optional[Dict[str, Any]] = None

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "Fixture":
        version = document.get("schema_version")
        if version != SCHEMA_VERSION:
            raise FixtureError(
                f"unsupported fixture schema_version {version!r}, want {SCHEMA_VERSION}"
            )
        return cls(
            schema_version=int(version),
            request_hash=str(document.get("request_hash") or ""),
            model=str(document.get("model") or ""),
            temperature=float(document.get("temperature") or 0.0),
            redaction_manifest=dict(document.get("redaction_manifest") or {}),
            reply=str(document.get("reply") or ""),
            chunks=tuple(str(chunk) for chunk in document.get("chunks") or ()),
            request=document.get("request"),
        )


class FixtureStore:
    """A directory of recorded chat calls; the only way out is a fixture."""

    def __init__(
        self,
        directory: Union[str, Path],
        *,
        transport: Optional[Callable[[ChatRequest], Fixture]] = None,
    ) -> None:
        self.directory = Path(directory)
        # Slice b plugs a real transport in here. Replay never consults it.
        self.transport = transport

    def path_for(self, request: ChatRequest) -> Path:
        return self.directory / f"{request.digest()}.json"

    def record(
        self, request: ChatRequest, reply: str, *, chunks: Sequence[str] = ()
    ) -> Fixture:
        """Write one redacted fixture; the request hash stays over the raw ask."""

        document = {
            "schema_version": SCHEMA_VERSION,
            "request_hash": request.digest(),
            "model": request.model,
            "temperature": float(request.temperature),
            "request": request.canonical(),
            "reply": reply,
            "chunks": list(chunks),
        }
        counts: Dict[str, int] = {}
        redacted = _redact_value(document, counts)
        redacted["redaction_manifest"] = {
            "version": 1,
            "redactions": dict(sorted(counts.items())),
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path_for(request).write_text(
            json.dumps(redacted, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return Fixture.from_document(redacted)

    def load(self, request: ChatRequest) -> Fixture:
        path = self.path_for(request)
        if not path.is_file():
            raise MissingFixture(
                f"no fixture for request {request.digest()[:12]} at {path}"
            )
        return Fixture.from_document(json.loads(path.read_text(encoding="utf-8")))

    def replay(self, request: ChatRequest) -> str:
        return self.load(request).reply

    def replay_stream(self, request: ChatRequest) -> Iterator[str]:
        fixture = self.load(request)
        if fixture.chunks:
            yield from fixture.chunks
        else:
            yield fixture.reply
