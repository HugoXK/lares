"""Payment webhooks.

Stripe signature verification and a small ledger apply path. No Stripe SDK: the
signature scheme is HMAC-SHA256 over ``timestamp + "." + raw_body``. Events are
idempotent by ``(provider, event_id)``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional

from .errors import BadRequest, Unauthorized
from .repository import Repository


def verify_stripe_signature(
    raw_body: bytes,
    header: str,
    secret: Optional[str],
    *,
    tolerance: int = 300,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    if not secret:
        raise BadRequest("Stripe webhook secret is not configured")
    if not header:
        raise Unauthorized("missing Stripe-Signature header")

    timestamp: Optional[int] = None
    signatures = []
    for part in header.split(","):
        key, _, value = part.strip().partition("=")
        if key == "t":
            try:
                timestamp = int(value)
            except ValueError:
                raise Unauthorized("malformed Stripe-Signature timestamp")
        elif key == "v1":
            signatures.append(value)

    if timestamp is None or not signatures:
        raise Unauthorized("malformed Stripe-Signature header")

    current = time.time() if now is None else now
    if tolerance > 0 and abs(current - timestamp) > tolerance:
        raise Unauthorized("Stripe webhook timestamp outside tolerance")

    signed = f"{timestamp}.".encode("ascii") + raw_body
    expected = hmac.new(
        secret.encode("utf-8"), signed, hashlib.sha256
    ).hexdigest()
    if not any(hmac.compare_digest(expected, signature) for signature in signatures):
        raise Unauthorized("invalid Stripe signature")

    try:
        return json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BadRequest("invalid Stripe payload")


def _amount(obj: Dict[str, Any]) -> float:
    for key in ("amount_total", "amount_paid", "amount_due", "amount"):
        value = obj.get(key)
        if value is not None:
            try:
                return float(value) / 100.0
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def handle_stripe_event(
    event: Dict[str, Any],
    repository: Repository,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    now = time.time() if now is None else now
    event_id = str(event.get("id") or "")
    event_type = str(event.get("type") or "")
    if not event_id or not event_type:
        raise BadRequest("Stripe event requires id and type")

    data = event.get("data") or {}
    obj = data.get("object") or {}
    metadata = obj.get("metadata") or {}
    tenant_id = str(metadata.get("tenant_id") or "default")

    if not repository.record_webhook_event(
        "stripe", event_id, tenant_id, event_type, event
    ):
        return {
            "received": True,
            "duplicate": True,
            "event_id": event_id,
            "type": event_type,
            "tenant_id": tenant_id,
        }

    user_id = metadata.get("user_id") or obj.get("client_reference_id")
    plan = str(metadata.get("plan") or "plus")
    result: Dict[str, Any] = {
        "received": True,
        "duplicate": False,
        "event_id": event_id,
        "type": event_type,
        "tenant_id": tenant_id,
    }
    if not user_id:
        result["ignored"] = "event has no user_id"
        return result
    user_id = str(user_id)

    subscription: Optional[Dict[str, Any]] = None
    transaction: Optional[Dict[str, Any]] = None

    if event_type in (
        "checkout.session.completed",
        "customer.subscription.created",
        "customer.subscription.updated",
    ):
        period_end = obj.get("current_period_end")
        subscription = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "plan": plan,
            "status": str(obj.get("status") or "active"),
            "expires_at": float(period_end) if period_end else None,
            "updated_at": now,
        }
        repository.save_subscription(subscription)
        transaction = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "sku": f"plan.{plan}",
            "amount": _amount(obj),
            "currency": str(obj.get("currency") or "usd").upper(),
            "provider": "stripe",
            "status": "succeeded",
            "created_at": now,
        }
        repository.append_transaction(transaction)
    elif event_type == "invoice.paid":
        transaction = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "sku": str(obj.get("lines", {}).get("data", [{}])[0].get("price", {}).get("id") or "invoice"),
            "amount": _amount(obj),
            "currency": str(obj.get("currency") or "usd").upper(),
            "provider": "stripe",
            "status": "succeeded",
            "created_at": now,
        }
        repository.append_transaction(transaction)
    elif event_type in (
        "customer.subscription.deleted",
        "customer.subscription.paused",
    ):
        existing = repository.get_subscription(user_id, tenant_id=tenant_id) or {}
        subscription = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "plan": str(existing.get("plan") or plan),
            "status": "canceled",
            "expires_at": now,
            "updated_at": now,
        }
        repository.save_subscription(subscription)

    result["subscription"] = subscription
    result["transaction"] = transaction
    return result
