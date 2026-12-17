"""P46b-2a: seal message text at the storage boundary (#622).

The AEAD adapter (P46b-1) is only a port until something writes through it.
This module is that seam for message text: ``SealedMessages`` wraps any
repository, seals ``messages.text`` on the way in, and opens it on the way out.
Keeping it at the repository boundary -- rather than in each route -- means a
branch copy, a rollback, a regenerate, and a DSAR export all see plaintext and
all store ciphertext, including routes added later.

Sealed values are prefixed and base64-wrapped, and the field name is bound
inside the authenticated plaintext. The prefix alone does not decide: it is
plain ASCII and a message body is arbitrary UTF-8, so a row written before the
switch can begin with ``LAR1:`` (#646 review). A value is a sealed frame only
when its bytes carry the adapter's ``frame_magic``; anything else is legacy text
and is returned unchanged (forward-only migration). A frame that carries the
magic but fails to authenticate still raises ``CryptoError`` instead of
returning the ciphertext, so tampering stays fail-closed. Sealing is opt-in:
``LARES_AT_REST=off`` (the default) makes every method a passthrough, and
``seal`` refuses the framing-only adapter, so a deployment cannot believe it is
encrypted while ``DevCipher`` is writing the tenant id next to the text.
"""

from __future__ import annotations

import base64
import binascii
import json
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
APPROVAL_KIND = "approval_payload"
AT_REST_ENV = "LARES_AT_REST"
OFF = "off"
SEAL = "seal"


def _frame_header(magic: bytes) -> str:
    """The base64url prefix every frame carrying ``magic`` begins with.

    Only whole base64 groups are compared, so a frame whose body was edited is
    still recognised as a frame (and then fails the tag check), while text that
    merely starts with :data:`PREFIX` is not.
    """

    aligned = magic[: len(magic) - len(magic) % 3]
    if not aligned:
        return ""
    return base64.urlsafe_b64encode(aligned).decode("ascii").rstrip("=")


def _carries_frame(cipher: Any, payload: str) -> bool:
    """True when ``payload`` (the part after :data:`PREFIX`) is a cipher frame."""

    magic = getattr(cipher, "frame_magic", None)
    if magic is None:
        # An adapter that declares no frame keeps the marker-only rule: a
        # failed open is an error, never a silent pass-through.
        return True
    header = _frame_header(magic)
    if header and payload.startswith(header):
        return True
    try:
        blob = base64.urlsafe_b64decode(
            payload.encode("ascii") + b"=" * (-len(payload) % 4)
        )
    except (ValueError, binascii.Error, UnicodeEncodeError):
        return False
    return blob.startswith(magic)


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

    def _legacy(self, kind: str, value: str) -> str:
        if self._metrics is not None:
            self._metrics.inc(
                "lares_at_rest_opens_total", labels={"kind": kind, "state": "legacy"}
            )
        return value

    def open(self, tenant_id: str, kind: str, value: str) -> str:
        if self._cipher is None:
            return value
        if not isinstance(value, str) or not value.startswith(PREFIX):
            return self._legacy(kind, value)
        payload = value[len(PREFIX) :]
        if not _carries_frame(self._cipher, payload):
            # A pre-switch row whose text happens to begin with PREFIX is the
            # user's own message, not a damaged frame.
            return self._legacy(kind, value)
        try:
            blob = base64.urlsafe_b64decode(payload.encode("ascii"))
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



class SealedApprovals:
    """A repository that seals the pending-approval payload (#55 slice 4c).

    The payload is the request an approver replays, and by construction it holds
    the text the PII detector just flagged -- plus the evidence span quoting the
    same turn. Storing it verbatim would make ``memory_approvals`` a second,
    readable copy of exactly what the write refused to store. Sealing the whole
    payload, rather than one field, keeps the detector's finding out of the
    plaintext without teaching the replay path a new shape: ``get_memory_approval``
    returns the same dict that was saved.

    A row written before the switch carries a plain object and is returned
    unchanged (forward-only migration), the same rule ``SealedMessages`` uses. A
    frame that cannot be opened raises ``CryptoError`` instead of leaking the
    ciphertext as a payload.
    """

    def __init__(self, inner: Any, at_rest: AtRest) -> None:
        self._inner = inner
        self._at_rest = at_rest

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @staticmethod
    def _tenant(row: Mapping[str, Any]) -> str:
        # The store normalises a missing tenant to ``default``, so the key must
        # be picked with the same fallback or the read cannot open the frame.
        return str(row.get("tenant_id") or "default")

    def _seal(self, record: Dict[str, Any]) -> Dict[str, Any]:
        row = dict(record)
        payload = row.get("payload")
        if not self._at_rest.enabled or not isinstance(payload, dict) or not payload:
            return row
        row["payload"] = {
            "sealed": self._at_rest.seal(
                self._tenant(row),
                APPROVAL_KIND,
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
            )
        }
        return row

    def _open(self, row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not row:
            return row
        payload = row.get("payload")
        if not isinstance(payload, dict) or set(payload) != {"sealed"}:
            return row
        sealed = payload["sealed"]
        if not isinstance(sealed, str) or not sealed.startswith(PREFIX):
            return row
        try:
            opened = json.loads(
                self._at_rest.open(self._tenant(row), APPROVAL_KIND, sealed)
            )
        except (CryptoError, ValueError) as error:
            raise CryptoError("cannot open the sealed approval payload") from error
        if not isinstance(opened, dict):
            raise CryptoError("the sealed approval payload is not an object")
        value = dict(row)
        value["payload"] = opened
        return value

    def save_memory_approval(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return self._open(self._inner.save_memory_approval(self._seal(record)))

    def get_memory_approval(
        self, approval_id: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        return self._open(self._inner.get_memory_approval(approval_id, tenant_id))

    def list_memory_approvals(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        return [
            self._open(row)
            for row in self._inner.list_memory_approvals(*args, **kwargs)
        ]

    def resolve_memory_approval(
        self, approval_id: str, tenant_id: str, status: str, now: float
    ) -> Optional[Dict[str, Any]]:
        return self._open(
            self._inner.resolve_memory_approval(approval_id, tenant_id, status, now)
        )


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

    def get_memories(
        self, memory_ids: Sequence[str], *, tenant_id: Optional[str] = None
    ) -> Dict[str, Memory]:
        # The batch read is a read like any other: without this override the
        # wrapper falls through ``__getattr__`` to the bare adapter and a caller
        # (message receipts) sees ``LAR1:`` frames instead of text.
        tenant_for = self._resolver()
        return {
            memory_id: self._open(memory, tenant_for)
            for memory_id, memory in self._inner.get_memories(
                memory_ids, tenant_id=tenant_id
            ).items()
        }


class SealedTraces:
    """A repository that seals the quoted prompt preview of a turn trace.

    ``turn_traces.prompt_preview`` is a redacted summary, but it still quotes
    the caller's words, so it is sealed under the row's own tenant. Every
    method that reads or writes a trace goes through this wrapper, and merge
    stays inside the adapter: the wrapper seals the incoming preview, the
    adapter merges the (already sealed) rows under its transaction, and the
    wrapper opens the result. Sealing the preview as an opaque string is safe
    because the merge rule only copies it whole; it never inspects its body.

    Span attributes are sealed too, but by the adapter beneath this wrapper:
    ``spans_json`` has to be opened before the merge inspects span ids and
    sealed again on the way out, so it stays inside the adapter's transaction.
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

    def get_turn_traces(
        self, turn_ids: Sequence[str], tenant_id: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        # Same shape as ``list_turn_traces``: every preview in the batch is
        # opened. ``__getattr__`` would otherwise hand back sealed rows to the
        # receipts path, which reads several traces per message page.
        return {
            turn_id: self._open(trace)
            for turn_id, trace in self._inner.get_turn_traces(
                turn_ids, tenant_id
            ).items()
        }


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
