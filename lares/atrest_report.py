"""P46b-4a: report which stored payloads are sealed and which are still readable.

Sealing is forward-only: a row written before ``LARES_AT_REST=seal`` stays
plaintext until it is rewritten, and a key shred only removes the ability to
open *sealed* rows. That makes "is the tenant actually encrypted or shredded?"
a question about the stored bytes, not about configuration. This module answers
it from the raw columns, without a cipher: a value that carries the sealed
prefix counts as sealed, anything else counts as readable plaintext.

The scan is read-only and uses the adapter's own connection, so it sees rows a
running process wrote after it started. It is deliberately not a decryptor:
counting a sealed row does not need the key, which means ``check`` still works
after the key is gone and can prove a shred instead of trusting it.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .atrest import PREFIX
from .crypto import AEAD_MAGIC, AEAD_VERSION

#: One raw ``SELECT`` per payload column: the base SQL, the tenant predicate to
#: add when a single tenant is asked for, and any condition every scan needs.
#: The adapters share these table and column names; attribution matches the
#: write side (a message belongs to its conversation, a memory to its character,
#: a trace to its own row).
_QUERIES: Dict[str, Tuple[str, str, str]] = {
    "messages": (
        "SELECT COALESCE(c.tenant_id, 'default') AS tenant_id, m.text AS value "
        "FROM messages m LEFT JOIN conversations c ON m.conversation_id = c.id",
        "c.tenant_id = ?",
        "",
    ),
    "memories": (
        "SELECT COALESCE(c.tenant_id, 'default') AS tenant_id, m.text AS value "
        "FROM memories m LEFT JOIN characters c ON m.character_id = c.id",
        "COALESCE(c.tenant_id, 'default') = ?",
        "",
    ),
    "trace_spans": (
        "SELECT tenant_id, spans_json AS value FROM turn_traces",
        "tenant_id = ?",
        "",
    ),
    "trace_previews": (
        "SELECT tenant_id, prompt_preview AS value FROM turn_traces",
        "tenant_id = ?",
        "prompt_preview IS NOT NULL",
    ),
}


def _blank() -> Dict[str, int]:
    return {"total": 0, "sealed": 0, "legacy": 0}


def _count(bucket: Dict[str, int], value: Any) -> None:
    bucket["total"] += 1
    if isinstance(value, str) and value.startswith(PREFIX):
        bucket["sealed"] += 1
    else:
        bucket["legacy"] += 1


def _rows(repository: Any, name: str, tenant_id: Optional[str]):
    base, predicate, always = _QUERIES[name]
    clauses = [always] if always else []
    params: Tuple[Any, ...] = ()
    if tenant_id is not None:
        clauses.append(predicate)
        params = (tenant_id,)
    sql = base + (" WHERE " + " AND ".join(clauses) if clauses else "")
    return repository._fetchall(sql, params) if params else repository._fetchall(sql)


def _summarise(tables: Dict[str, Dict[str, int]], tenant_id: str) -> Dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "tables": tables,
        "sealed": sum(table["sealed"] for table in tables.values()),
        "legacy": sum(table["legacy"] for table in tables.values()),
        "total": sum(table["total"] for table in tables.values()),
    }


def coverage(
    repository: Any,
    *,
    tenant_id: Optional[str] = None,
    keyring: Optional[Any] = None,
) -> Dict[str, Any]:
    """Return sealed/legacy counts, per tenant unless ``tenant_id`` is given.

    ``key_present`` is the keyring's answer for the same tenant, or ``None``
    when no keyring is configured. A shredded tenant is proven by sealed rows
    plus an absent key: the bytes are there and cannot be opened.
    """

    if tenant_id is not None:
        tables = {name: _blank() for name in _QUERIES}
        for name in _QUERIES:
            for row in _rows(repository, name, tenant_id):
                _count(tables[name], row["value"])
        result = _summarise(tables, tenant_id)
        if keyring is not None:
            try:
                result["key_present"] = tenant_id in keyring.list_tenants()
            except Exception:  # pragma: no cover - a missing key dir is not a count
                result["key_present"] = None
        return result

    grouped: Dict[str, Dict[str, Dict[str, int]]] = {}
    for name in _QUERIES:
        for row in _rows(repository, name, None):
            owner = str(row["tenant_id"] or "default")
            bucket = grouped.setdefault(
                owner, {q: _blank() for q in _QUERIES}
            )[name]
            _count(bucket, row["value"])
    tenants = [_summarise(grouped[owner], owner) for owner in sorted(grouped)]
    return {
        "tenants": tenants,
        "sealed": sum(row["sealed"] for row in tenants),
        "legacy": sum(row["legacy"] for row in tenants),
        "total": sum(row["total"] for row in tenants),
    }


def frame_key_id(value: Any) -> Optional[str]:
    """The key id in a sealed frame header, or ``None`` if it is unreadable.

    Only the header is inspected; the payload is never decrypted. A value
    without the sealed prefix is not a frame and returns ``None`` too, so
    callers should check ``startswith(PREFIX)`` first when they need to tell a
    legacy row from a malformed frame.
    """

    if not isinstance(value, str) or not value.startswith(PREFIX):
        return None
    try:
        blob = base64.urlsafe_b64decode(value[len(PREFIX) :].encode("ascii"))
    except (ValueError, binascii.Error):
        return None
    head = len(AEAD_MAGIC)
    if not blob.startswith(AEAD_MAGIC) or len(blob) < head + 2:
        return None
    version, id_length = blob[head], blob[head + 1]
    start = head + 2
    if version != AEAD_VERSION or not id_length or len(blob) < start + id_length:
        return None
    try:
        return blob[start : start + id_length].decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None


def current_key_problems(
    repository: Any, *, tenant_id: Optional[str] = None, keyring: Any
) -> List[str]:
    """Reasons sealed rows are not under ``keyring``'s current key; empty is clean.

    A sealed row whose frame carries a retired key id still needs that retired
    key to be readable, so the documented cleanup must not drop it until this
    gate passes. Rows whose header or current key cannot be examined fail
    closed instead of being counted as current.
    """

    stale: Dict[str, int] = {}
    unreadable: Dict[str, int] = {}
    missing: set[str] = set()
    current: Dict[str, Optional[str]] = {}

    def current_id(owner: str) -> Optional[str]:
        if owner not in current:
            load = getattr(keyring, "load", None)
            value = None
            if load is not None:
                try:
                    value = str(getattr(load(owner), "key_id", "") or "") or None
                except Exception:  # pragma: no cover - fail closed on key errors
                    value = None
            current[owner] = value
        return current[owner]

    for name in _QUERIES:
        for row in _rows(repository, name, tenant_id):
            value = row["value"]
            if not (isinstance(value, str) and value.startswith(PREFIX)):
                continue
            owner = str(row["tenant_id"] or "default")
            wanted = current_id(owner)
            key_id = frame_key_id(value)
            if wanted is None:
                missing.add(owner)
            elif key_id is None:
                unreadable[owner] = unreadable.get(owner, 0) + 1
            elif key_id != wanted:
                stale[owner] = stale.get(owner, 0) + 1
    reasons: List[str] = []
    for owner in sorted(missing):
        reasons.append("the current key for tenant %s is not available" % owner)
    for owner in sorted(unreadable):
        reasons.append(
            "%d sealed row(s) for tenant %s have an unreadable key id"
            % (unreadable[owner], owner)
        )
    for owner in sorted(stale):
        reasons.append(
            "%d sealed row(s) for tenant %s still use a retired key"
            % (stale[owner], owner)
        )
    return reasons


def readable_after_shred(
    report: Mapping[str, Any], *, key_present: Optional[bool]
) -> List[str]:
    """The reasons a claimed shred is not proven; empty means clean.

    A reader can always read a legacy row. A sealed row is unreadable only once
    the key is gone, so a present key contradicts a shredded claim as well.
    """

    reasons: List[str] = []
    if key_present:
        reasons.append("the tenant key is still present")
    legacy = int(report.get("legacy") or 0)
    if legacy > 0:
        reasons.append("%d plaintext row(s) remain readable" % legacy)
    return reasons
