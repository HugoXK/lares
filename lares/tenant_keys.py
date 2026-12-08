"""#49 (P46): crypto-shredding that records the fact it destroyed the key.

Deleting a key file is not a transaction. This module keeps the two systems in
an order that never claims success it cannot back: the key is renamed out of the
loadable path, the ``tenant.key_shredded`` event is written, and only then is
the renamed file deleted. If the event write fails the key is restored; if the
final delete fails the event is already durable and the caller gets a
``ShredError`` naming the staged file, which ``Keyring.list_staged`` reports.

The event carries the tenant id and the key id. It never carries key bytes, and
no other event is appended.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from .keyring import Keyring

SHRED_EVENT = "tenant.key_shredded"


class ShredError(Exception):
    """The key and its audit record are not in the same state."""


def shred_tenant(
    repository: Any,
    keyring: Keyring,
    tenant_id: str,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Delete ``tenant_id``'s key and append exactly one shred event."""

    handle = keyring.stage_shred(tenant_id)
    event = {
        "type": SHRED_EVENT,
        "payload": {"tenant_id": handle.tenant_id, "key_id": handle.key_id},
        "session_id": None,
        "created_at": time.time() if now is None else now,
    }
    try:
        stored = repository.append_event(event)
    except BaseException as error:
        try:
            keyring.restore_shred(handle)
        except Exception as restore_error:  # pragma: no cover - double failure
            raise ShredError(
                "shred event failed and the key could not be restored; it is "
                "staged at %s" % handle.staged_path
            ) from restore_error
        raise error
    try:
        keyring.finish_shred(handle)
    except Exception as error:
        raise ShredError(
            "shred event %s is recorded but the key is still staged at %s"
            % (stored.get("id"), handle.staged_path)
        ) from error
    return stored
