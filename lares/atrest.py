"""P46b-2a: seal message text at the storage boundary (#622).

The AEAD adapter (P46b-1) is only a port until something writes through it.
This module is that seam for message text: ``SealedMessages`` wraps any
repository, seals ``messages.text`` on the way in, and opens it on the way out.
Keeping it at the repository boundary -- rather than in each route -- means a
branch copy, a rollback, a regenerate, and a DSAR export all see plaintext and
all store ciphertext, including routes added later.

Sealed values are prefixed and base64-wrapped, and the field name is bound
inside the authenticated plaintext. A value without the prefix is a row written
before the switch and is returned unchanged (forward-only migration); a value
with the prefix that fails to open raises ``CryptoError`` instead of returning
the ciphertext. Sealing is opt-in: ``LARES_AT_REST=off`` (the default) makes
every method a passthrough, and ``seal`` refuses the framing-only adapter, so a
deployment cannot believe it is encrypted while ``DevCipher`` is writing the
tenant id next to the text.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .auth import current_tenant
from .crypto import CryptoError
from .memory import Memory

PREFIX = "LAR1:"
MESSAGE_KIND = "message"
MEMORY_KIND = "memory"
TRACE_KIND = "trace_preview"
#: Must match ``lares.repository._TRACE_SPANS_KIND``; the adapter seals the
#: ``spans_json`` blob itself so its merge can stay inside the transaction.
TRACE_SPANS_KIND = "trace_spans"
AT_REST_ENV = "LARES_AT_REST"
OFF = "off"
SEAL = "seal"


class AtRest:
    """Seal and open one field kind under the tenant's key.

    The field name is part of the authenticated plaintext, so a sealed message
    moved into a memory column fails to open even though the tenant and key are
    unchanged.
    """

    def __init__(self, cipher: Optional[Any] = None, *, metrics: Optional[Any] = None) -> None:
        self._cipher = cipher
        self._metrics = metrics

    @property
    def enabled(self) -> bool:
        return self._cipher is not None

    def seal(self, tenant_id: str, kind: str, text: str) -> str:
        if self._cipher is None:
            return text
        plaintext = (kind + "\x00").encode("utf-8") + (text or "").encode("utf-8")
        blob = self._cipher.seal(tenant_id, plaintext)
        if self._metrics is not None:
            self._metrics.inc("lares_at_rest_writes_total", labels={"kind": kind})
        return PREFIX + base64.urlsafe_b64encode(blob).decode("ascii")

    def open(self, tenant_id: str, kind: str, value: str) -> str:
        if self._cipher is None:
            return value
        if not isinstance(value, str) or not value.startswith(PREFIX):
            if self._metrics is not None:
                self._metrics.inc(
                    "lares_at_rest_opens_total", labels={"kind": kind, "state": "legacy"}
                )
            return value
        try:
            blob = base64.urlsafe_b64decode(value[len(PREFIX) :].encode("ascii"))
            frame = self._cipher.open(tenant_id, blob)
        except (CryptoError, ValueError, binascii.Error) as error:
            raise CryptoError(f"cannot open a sealed {kind}") from error
        prefix = (kind + "\x00").encode("utf-8")
        if not frame.startswith(prefix):
            raise CryptoError(f"the sealed value belongs to another field, not {kind}")
        if self._metrics is not None:
            self._metrics.inc(
                "lares_at_rest_opens_total", labels={"kind": kind, "state": "sealed"}
            )
        try:
            return frame[len(prefix) :].decode("utf-8")
        except UnicodeDecodeError as error:
            raise CryptoError(f"the sealed {kind} is not text") from error


class SealedMessages:
    """A repository that seals ``messages.text`` and opens it on read.

    Every other method is delegated unchanged, so the wrapper is adapter
    independent: SQLite, Postgres, and the in-memory store get the same
    behaviour, and a future adapter does too.
    """

    def __init__(self, inner: Any, at_rest: AtRest) -> None:
        self._inner = inner
        self._at_rest = at_rest

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _tenant(self, conversation_id: str) -> str:
        conversation = self._inner.get_conversation(conversation_id) or {}
        # A conversation erased between a write and its tenant lookup still
        # refuses the write inside the store, so the fallback never lands a row
        # under the wrong tenant; it only avoids a crash while closing.
        return str(conversation.get("tenant_id") or current_tenant())

    def _seal(self, message: Mapping[str, Any], conversation_id: str) -> Dict[str, Any]:
        row = dict(message)
        row["conversation_id"] = conversation_id
        row["text"] = self._at_rest.seal(
            self._tenant(conversation_id), MESSAGE_KIND, row.get("text") or ""
        )
        return row

    def append_message(self, message: Dict[str, Any]) -> None:
        self._inner.append_message(self._seal(message, message["conversation_id"]))

    def append_message_if_conversation_exists(self, message: Dict[str, Any]) -> bool:
        return self._inner.append_message_if_conversation_exists(
            self._seal(message, message["conversation_id"])
        )

    def replace_messages(
        self, conversation_id: str, messages: Sequence[Dict[str, Any]]
    ) -> bool:
        sealed = [self._seal(message, conversation_id) for message in messages]
        return self._inner.replace_messages(conversation_id, sealed)

    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        tenant = self._tenant(conversation_id)
        rows = self._inner.list_messages(conversation_id)
        for row in rows:
            row["text"] = self._at_rest.open(tenant, MESSAGE_KIND, row["text"])
        return rows


class SealedMemories:
    """A repository that seals ``Memory.text`` and opens it on read.

    A memory row carries no tenant column: the tenant is the one on its
    character path, exactly as :func:`lares.repository.memory_tenant` decides.
    The resolver here uses the public ``get_character`` so it works for every
    adapter, and a per-call cache keeps a list of memories from turning into a
    character lookup per row.
    """

    def __init__(self, inner: Any, at_rest: AtRest) -> None:
        self._inner = inner
        self._at_rest = at_rest

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _resolver(self) -> Any:
        cache: Dict[str, str] = {}

        def tenant_for(memory: Memory) -> str:
            character_id = str((memory.meta or {}).get("character_id") or "")
            if not character_id:
                return "default"
            if character_id not in cache:
                character = self._inner.get_character(character_id) or {}
                cache[character_id] = str(character.get("tenant_id") or "default")
            return cache[character_id]

        return tenant_for

    def _seal(self, memory: Memory, tenant_for: Any) -> Memory:
        return replace(
            memory,
            text=self._at_rest.seal(tenant_for(memory), MEMORY_KIND, memory.text),
        )

    def _open(self, memory: Memory, tenant_for: Any) -> Memory:
        return replace(
            memory,
            text=self._at_rest.open(tenant_for(memory), MEMORY_KIND, memory.text),
        )

    def save_memory(self, memory: Memory, *, require_evidence: bool = False) -> None:
        self._inner.save_memory(
            self._seal(memory, self._resolver()), require_evidence=require_evidence
        )

    def save_memory_if_present(self, memory: Memory) -> bool:
        return self._inner.save_memory_if_present(
            self._seal(memory, self._resolver())
        )

    def get_memory(self, memory_id: str, *, tenant_id: Optional[str] = None) -> Any:
        memory = self._inner.get_memory(memory_id, tenant_id=tenant_id)
        return self._open(memory, self._resolver()) if memory is not None else memory

    def list_memories(self, *args: Any, **kwargs: Any) -> List[Memory]:
        tenant_for = self._resolver()
        return [
            self._open(memory, tenant_for)
            for memory in self._inner.list_memories(*args, **kwargs)
        ]


class SealedTraces:
    """A repository that seals the quoted prompt preview of a turn trace.

    ``turn_traces.prompt_preview`` is a redacted summary, but it still quotes
    the caller's words, so it is sealed under the row's own tenant. Every
    method that reads or writes a trace goes through this wrapper, and merge
    stays inside the adapter: the wrapper seals the incoming preview, the
    adapter merges the (already sealed) rows under its transaction, and the
    wrapper opens the result. Sealing the preview as an opaque string is safe
    because the merge rule only copies it whole; it never inspects its body.

    Span attributes stay redacted structural data. Encrypting the ``spans_json``
    blob would have to stay merge-aware inside the adapter, so it is tracked
    separately rather than half-done here.
    """

    def __init__(self, inner: Any, at_rest: AtRest) -> None:
        self._inner = inner
        self._at_rest = at_rest

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @staticmethod
    def _tenant(trace: Mapping[str, Any]) -> str:
        # The adapter normalises a missing tenant to ``default``, so the key
        # must be picked with the same fallback or the read cannot open it.
        return str(trace.get("tenant_id") or "default")

    def _seal(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        row = dict(trace)
        preview = row.get("prompt_preview")
        if preview:
            row["prompt_preview"] = self._at_rest.seal(
                self._tenant(row), TRACE_KIND, str(preview)
            )
        return row

    def _open(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        preview = trace.get("prompt_preview")
        if not preview:
            return trace
        row = dict(trace)
        row["prompt_preview"] = self._at_rest.open(
            self._tenant(trace), TRACE_KIND, preview
        )
        return row

    def save_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        return self._open(self._inner.save_turn_trace(self._seal(trace)))

    def merge_turn_trace(self, trace: Dict[str, Any]) -> Dict[str, Any]:
        return self._open(self._inner.merge_turn_trace(self._seal(trace)))

    def merge_turn_trace_if_conversation_exists(
        self, trace: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        merged = self._inner.merge_turn_trace_if_conversation_exists(
            self._seal(trace)
        )
        return self._open(merged) if merged is not None else None

    def get_turn_trace(
        self, turn_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        trace = self._inner.get_turn_trace(turn_id, tenant_id=tenant_id)
        return self._open(trace) if trace is not None else None

    def list_turn_traces(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        return [self._open(trace) for trace in self._inner.list_turn_traces(*args, **kwargs)]


def build_at_rest(config: Any, *, metrics: Optional[Any] = None) -> AtRest:
    """The configured seam; ``seal`` requires the real adapter, not a frame."""

    mode = str(getattr(config, "at_rest_mode", OFF) or OFF).strip().lower()
    if mode == OFF:
        return AtRest(None, metrics=metrics)
    if mode != SEAL:
        raise CryptoError(f"{AT_REST_ENV} must be {OFF} or {SEAL}, not {mode!r}")
    from .crypto import AesGcmCipher, build_cipher
    from .keyring import Keyring

    cipher = build_cipher(keyring=Keyring(), metrics=metrics)
    if not isinstance(cipher, AesGcmCipher):
        raise CryptoError(
            f"{AT_REST_ENV}={SEAL} requires LARES_CIPHER=aead; "
            f"refusing to seal with {type(cipher).__name__}"
        )
    return AtRest(cipher, metrics=metrics)
