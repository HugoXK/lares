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


class EmbeddingDimensionMismatch(Conflict):
    """A vector disagrees with the tenant's stored model or dimension (#459)."""

    default_code = "embedding_dimension_mismatch"

    def __init__(
        self,
        stored_model: str,
        stored_dim: int,
        offered_model: str,
        offered_dim: int,
    ) -> None:
        super().__init__(
            "embedding identity mismatch: stored "
            f"{stored_model!r} dim {stored_dim}, offered "
            f"{offered_model!r} dim {offered_dim}",
            extra={
                "stored_model": stored_model,
                "stored_dim": stored_dim,
                "offered_model": offered_model,
                "offered_dim": offered_dim,
            },
        )
        self.stored_model = stored_model
        self.stored_dim = stored_dim
        self.offered_model = offered_model
        self.offered_dim = offered_dim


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


class TooManyRequests(LaresError):
    default_status = 429
    default_code = "rate_limited"


class UpstreamError(LaresError):
    default_status = 502
    default_code = "upstream_error"
    #: A retry is only useful for a transport/provider failure. A deterministic
    #: refusal (a truncated reply at the output limit) must not spend a second
    #: call, so the retry wrapper checks this before backing off.
    retryable = True


class ModelTruncated(UpstreamError):
    """The provider stopped at ``max_tokens`` instead of finishing the reply.

    The partial text is still valid and has already been streamed; the error
    exists so the turn is not stored and shown as if it were complete. Raising
    it is deliberately *not* retryable: the same budget produces the same cut.
    """

    default_code = "model_truncated"
    retryable = False


class StreamIncomplete(UpstreamError):
    """A stream ended without ``[DONE]`` or a terminal ``finish_reason``.

    A proxy that closes early and a provider that dies mid-answer both look
    like EOF. Without this check the partial text is accepted as a complete
    reply, which is the silent-truncation bug behind the production report.
    """

    default_code = "stream_incomplete"


class ModelFiltered(UpstreamError):
    """The provider stopped the completion with its own content filter.

    The local output screen is still authoritative, but a provider-side cut
    means the text the user is about to see is not the answer the persona
    produced. Treat it as a failure instead of a finished turn.
    """

    default_code = "model_filtered"
    retryable = False
