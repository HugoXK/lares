"""P44 (#47): the tamper-evident audit ledger, as a pure hash chain.

A ledger row is ``(seq, tenant_id, event_type, actor, payload_json, prev_hash,
hash, created_at)``. ``seq`` is adapter-native and global; each tenant has its
own chain, so ``prev_hash`` is the ``hash`` of that tenant's previous row (or
:data:`GENESIS` for its first). The hash is::

    sha256(prev_hash || canonical_json({seq, tenant_id, event_type, actor,
                                        payload_json, created_at}))

``payload_json`` is stored as the canonical JSON string, and verification
hashes the stored string verbatim: re-serialising key order must not change the
hash, and editing the string must.

This module has no storage in it. Adapters append rows under a serialised read
of the tenant tail (:meth:`Repository.append_audit`) and verify a range with
:func:`verify_chain`; both are pure decisions here so SQLite, Postgres and the
in-memory repository cannot drift.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, Iterable, Mapping, Optional

from .decision import canonical_json

LEDGER_VERSION = 1
#: The predecessor of a tenant's first row. 64 zeros cannot collide with a
#: real sha256 hex digest in practice, and it makes "this is not the first row"
#: checkable without a nullable column.
GENESIS = "0" * 64

#: The fields covered by the hash, in the order the ledger stores them.
HASHED_FIELDS = (
    "seq",
    "tenant_id",
    "event_type",
    "actor",
    "payload_json",
    "created_at",
)

REASON_HASH = "hash_mismatch"
REASON_GAP = "gap"
REASON_ORPHAN = "orphan"


def payload_json(payload: Mapping[str, Any]) -> str:
    """The stored form of a payload: canonical, so equal payloads hash equal."""

    return canonical_json(payload)


def hashed_document(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """Exactly the fields the hash binds, and nothing the store adds."""

    return {field: entry[field] for field in HASHED_FIELDS}


def entry_hash(prev_hash: str, entry: Mapping[str, Any]) -> str:
    """The chain hash for ``entry`` after ``prev_hash``."""

    material = (prev_hash or GENESIS) + canonical_json(hashed_document(entry))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def make_entry(
    *,
    seq: int,
    tenant_id: str,
    event_type: str,
    actor: str,
    payload: Mapping[str, Any],
    prev_hash: str,
    created_at: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a complete row, including ``payload_json`` and ``hash``.

    The caller supplies ``prev_hash`` from the tenant tail it read; the store
    then inserts this row in the same serialised step that read the tail.
    """

    entry: Dict[str, Any] = {
        "seq": int(seq),
        "tenant_id": str(tenant_id),
        "event_type": str(event_type),
        "actor": str(actor),
        "payload_json": payload_json(payload),
        "created_at": float(time.time() if created_at is None else created_at),
        "prev_hash": str(prev_hash or GENESIS),
    }
    entry["hash"] = entry_hash(entry["prev_hash"], entry)
    return entry


def _divergence(seq: Any, reason: str, tenant_id: Any, detail: str) -> Dict[str, Any]:
    return {
        "seq": seq,
        "reason": reason,
        "tenant_id": tenant_id,
        "detail": detail,
    }


def _seq_or_none(row: Mapping[str, Any]) -> Optional[int]:
    """The row's ``seq`` when it is an integer, else ``None``.

    A damaged export reaches verification as data, so an absent, null, or
    non-integer ``seq`` is reported as a ``gap`` here rather than raised as
    ``KeyError``/``TypeError``/``ValueError``/``OverflowError``. Only an actual
    ``int`` is accepted: ``True``/``False`` are bools, a float is not a
    sequence number (``2.7`` must not become ``2``), and ``1e400`` decodes to
    ``inf``, which an ``int()`` conversion would raise on. A damaged export is
    data, never an exception, and the offending value is not echoed back.
    """

    value = row.get("seq")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_chain(
    rows: Iterable[Mapping[str, Any]],
    *,
    anchors: Optional[Mapping[str, str]] = None,
    allow_truncated_head: bool = False,
) -> Dict[str, Any]:
    """Verify a ledger range and name the first divergence.

    ``anchors`` maps a tenant id to the hash of the row *before* the first row
    in the range; it is what makes a mid-chain export verifiable without the
    full history. ``allow_truncated_head`` is the looser form for the first row
    of a tenant in the range: trust its ``prev_hash`` as the anchor instead.
    Without either, a tenant's first row must point at :data:`GENESIS`.

    Divergences are checked in this order at each row: a missing, null, or
    non-integer ``seq`` is a ``gap``; a ``prev_hash`` that does not name the previous row is
    an ``orphan``; a recomputed hash that differs is ``hash_mismatch``. The
    range is returned intact, so the caller can report the row rather than
    raise.
    """

    def sort_key(row: Mapping[str, Any]) -> int:
        seq = _seq_or_none(row)
        # A row that lost its seq cannot be ordered against its neighbours; put
        # it first so the loop below reports it as a `gap` at the top of range.
        return -1 if seq is None else seq

    ordered = sorted(rows, key=sort_key)
    result: Dict[str, Any] = {
        "ok": True,
        "count": len(ordered),
        "first_seq": _seq_or_none(ordered[0]) if ordered else None,
        "last_seq": _seq_or_none(ordered[-1]) if ordered else None,
        "last_hash": str(ordered[-1].get("hash", "")) if ordered else None,
        "first_divergence": None,
    }
    if not ordered:
        return result

    last_hash_by_tenant: Dict[str, str] = {}
    for tenant_id, anchor in (anchors or {}).items():
        last_hash_by_tenant[str(tenant_id)] = str(anchor)

    previous_seq: Optional[int] = None
    for row in ordered:
        seq = _seq_or_none(row)
        tenant_id = row.get("tenant_id")

        if seq is None:
            result["ok"] = False
            result["first_divergence"] = _divergence(
                None, REASON_GAP, tenant_id, "row has no seq"
            )
            return result

        # A global sequence means a deleted row is a hole in every export that
        # spans it; check it before the per-tenant link so the reason is `gap`.
        if previous_seq is not None and seq != previous_seq + 1:
            result["ok"] = False
            result["first_divergence"] = _divergence(
                seq, REASON_GAP, tenant_id,
                "expected seq %d after %d" % (previous_seq + 1, previous_seq),
            )
            return result
        previous_seq = seq

        tenant_key = str(tenant_id)
        if tenant_key in last_hash_by_tenant:
            expected_prev = last_hash_by_tenant[tenant_key]
        elif allow_truncated_head:
            # A range that starts mid-chain names its own anchor; the manifest
            # binds that anchor, and every later row is checked normally.
            expected_prev = str(row.get("prev_hash") or GENESIS)
        else:
            expected_prev = GENESIS

        actual_prev = str(row.get("prev_hash") or GENESIS)
        if actual_prev != expected_prev:
            result["ok"] = False
            result["first_divergence"] = _divergence(
                seq, REASON_ORPHAN, tenant_id,
                "prev_hash %s does not follow %s" % (actual_prev, expected_prev),
            )
            return result

        recomputed = entry_hash(actual_prev, row)
        if recomputed != str(row.get("hash", "")):
            result["ok"] = False
            result["first_divergence"] = _divergence(
                seq, REASON_HASH, tenant_id,
                "stored hash %s, recomputed %s"
                % (str(row.get("hash", "")), recomputed),
            )
            return result

        last_hash_by_tenant[tenant_key] = str(row["hash"])

    result["tenants"] = sorted({str(row.get("tenant_id")) for row in ordered})
    return result
