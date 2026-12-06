"""Error taxonomy for the Lares service.

The API returns a stable envelope::

    {"error": {"code": "...", "message": "...", ...extras}}

``status`` is the HTTP status, ``code`` is a machine-readable string, and
``extra`` carries structured details (for example policy labels).
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class LaresError(Exception):
    default_status = 500
    default_code = "internal_error"

    def __init__(
        self,
        message: str = "internal error",
        *,
        status: Optional[int] = None,
        code: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status = self.default_status if status is None else status
        self.code = self.default_code if code is None else code
        self.message = message
        self.extra = dict(extra or {})

    def to_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "error": {"code": self.code, "message": self.message}
        }
        payload["error"].update(self.extra)
        return payload


class ApiError(LaresError):
    """Backward-compatible constructor: ``ApiError(status, code, message)``."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message, status=status, code=code, extra=extra)


class BadRequest(LaresError):
    default_status = 400
    default_code = "bad_request"


class Unauthorized(LaresError):
    default_status = 401
    default_code = "unauthorized"


class Forbidden(LaresError):
    default_status = 403
    default_code = "forbidden"


class NotFound(LaresError):
    default_status = 404
    default_code = "not_found"


class Conflict(LaresError):
    default_status = 409
    default_code = "conflict"


class QuotaExceeded(LaresError):
    default_status = 402
    default_code = "quota_exceeded"


class BudgetCurrencyMismatch(LaresError):
    """The guard's currency has no spend while the window holds another.

    Not a quota decision: no limit was compared. Reading zero here would let a
    tenant over its cap through, so the guard refuses to answer instead.
    """

    default_status = 500
    default_code = "budget_currency_mismatch"


class PayloadTooLarge(LaresError):
    default_status = 413
    default_code = "payload_too_large"


class EmbeddingDimensionMismatch(LaresError):
    """A write tried to mix vector identities inside one tenant.

    ``memory_embeddings`` stores the model and the dimension with every vector
    (v19), so a tenant's rows can be compared at all. Two identities in one
    table are not comparable by cosine, and a reader cannot tell which rows it
    may compare without re-deriving it per row; the write is therefore refused
    where the disagreement is observable, and the caller has to re-embed
    deliberately (``delete_embeddings`` then write again) if that is what it
    means to do.
    """

    default_status = 400
    default_code = "embedding_identity_mismatch"

    def __init__(
        self,
        *,
        stored_model: str,
        stored_dim: Optional[int],
        offered_model: str,
        offered_dim: int,
    ) -> None:
        self.stored_model = str(stored_model)
        self.stored_dim = None if stored_dim is None else int(stored_dim)
        self.offered_model = str(offered_model)
        self.offered_dim = int(offered_dim)
        stored = (
            f"{self.stored_model}/{self.stored_dim}"
            if self.stored_dim is not None
            else self.stored_model
        )
        super().__init__(
            f"embedding identity mismatch: stored {stored}, "
            f"offered {self.offered_model}/{self.offered_dim}",
            extra={
                "stored_model": self.stored_model,
                "stored_dim": self.stored_dim,
                "offered_model": self.offered_model,
                "offered_dim": self.offered_dim,
            },
        )


class TooManyRequests(LaresError):
    default_status = 429
    default_code = "rate_limited"


class UpstreamError(LaresError):
    default_status = 502
    default_code = "upstream_error"
