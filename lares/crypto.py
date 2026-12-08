"""#49 (P46): the envelope-encryption seam and the loud dev adapter.

No cipher dependency is added here. ``Cipher`` is the port a real AEAD plugs
into; ``DevCipher`` is a framing-only adapter that cannot be enabled by
accident. Key custody lives in :mod:`lares.keyring`, so this module stays a
protocol plus a test adapter.

The dev adapter is deliberately not encryption: ``seal`` writes the tenant id
and the plaintext back out. Its value is that every caller, test, and migration
reads through the same two methods as a future AES-GCM adapter, and that
enabling it requires the explicit ``LARES_INSECURE_KEYS=1`` switch, logs
``security.insecure_cipher`` on every call, and increments a metric so a
deployment that stays in dev mode is visible rather than assumed.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

LOGGER = logging.getLogger("lares.crypto")

INSECURE_KEYS_ENV = "LARES_INSECURE_KEYS"
DEV_MAGIC = b"LRDEV1\x00"
_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class CryptoError(Exception):
    """A sealed value or a key cannot be used; callers must fail closed."""


class InsecureCipherError(CryptoError):
    """``DevCipher`` was constructed without the explicit dev switch."""


def tenant_name(tenant_id: str) -> str:
    """A tenant id that is safe as one path component and one frame field."""

    value = str(tenant_id or "")
    if not _TENANT_RE.match(value):
        raise CryptoError(
            "tenant id must be 1-64 characters of letters, digits, dot, "
            "underscore, or dash"
        )
    return value


@runtime_checkable
class Cipher(Protocol):
    """The port every tenant-data cipher implements.

    ``blob`` is opaque to callers. A real adapter must authenticate it and bind
    it to ``tenant_id``, so a ciphertext copied into another tenant's row does
    not open. The dev adapter frames the tenant id and checks it on ``open``,
    which is the same contract without the cryptography.
    """

    def seal(self, tenant_id: str, plaintext: bytes) -> bytes: ...

    def open(self, tenant_id: str, blob: bytes) -> bytes: ...


class DevCipher:
    """Framing-only ``Cipher`` with an explicit, loud dev switch.

    It is useful for local runs and for the test suite, never for a deployment
    that holds real tenant text. Construction refuses without
    ``LARES_INSECURE_KEYS=1``; every ``seal``/``open`` logs
    ``security.insecure_cipher`` and increments
    ``lares_insecure_cipher_total{operation=...}``.
    """

    def __init__(
        self,
        *,
        env: Optional[Mapping[str, str]] = None,
        logger: Optional[logging.Logger] = None,
        metrics: Optional[Any] = None,
    ) -> None:
        source = os.environ if env is None else env
        if source.get(INSECURE_KEYS_ENV) != "1":
            raise InsecureCipherError(
                "DevCipher requires %s=1; it does not encrypt" % INSECURE_KEYS_ENV
            )
        self._logger = logger or LOGGER
        self._metrics = metrics

    def _note(self, operation: str, tenant_id: str) -> None:
        self._logger.info(
            "security.insecure_cipher",
            extra={"fields": {"operation": operation, "tenant_id": tenant_id}},
        )
        if self._metrics is not None:
            self._metrics.inc(
                "lares_insecure_cipher_total", labels={"operation": operation}
            )

    def seal(self, tenant_id: str, plaintext: bytes) -> bytes:
        name = tenant_name(tenant_id)
        self._note("seal", name)
        encoded = name.encode("utf-8")
        return DEV_MAGIC + len(encoded).to_bytes(2, "big") + encoded + bytes(plaintext)

    def open(self, tenant_id: str, blob: bytes) -> bytes:
        name = tenant_name(tenant_id)
        self._note("open", name)
        raw = bytes(blob)
        if not raw.startswith(DEV_MAGIC):
            raise CryptoError("not a DevCipher blob")
        start = len(DEV_MAGIC)
        if len(raw) < start + 2:
            raise CryptoError("truncated DevCipher header")
        length = int.from_bytes(raw[start : start + 2], "big")
        start += 2
        if len(raw) < start + length:
            raise CryptoError("truncated DevCipher tenant")
        encoded = raw[start : start + length]
        if encoded != name.encode("utf-8"):
            raise CryptoError("blob belongs to another tenant")
        return raw[start + length :]


def build_cipher(
    env: Optional[Mapping[str, str]] = None,
    *,
    logger: Optional[logging.Logger] = None,
    metrics: Optional[Any] = None,
) -> Cipher:
    """The configured cipher; only the dev adapter exists today.

    A real adapter is selected by the same seam once ADR 0012's dependency is
    accepted. Until then an unset switch is a startup error, not a silent
    fallback to plaintext.
    """

    return DevCipher(env=env, logger=logger, metrics=metrics)
