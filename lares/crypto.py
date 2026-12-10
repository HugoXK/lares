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
from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable

LOGGER = logging.getLogger("lares.crypto")

INSECURE_KEYS_ENV = "LARES_INSECURE_KEYS"
CIPHER_ENV = "LARES_CIPHER"
AEAD_NAME = "aead"
DEV_MAGIC = b"LRDEV1\x00"
AEAD_MAGIC = b"LRAEAD1\x00"
AEAD_VERSION = 1
NONCE_BYTES = 12
MAX_KEY_ID_BYTES = 64
KEY_BYTES = 32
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


def _aead_aad(tenant_id: str, key_id: str) -> bytes:
    """The associated data that binds a blob to one tenant *and* one key.

    The tenant is normalised the way :func:`tenant_name` does it and joined to
    the key id with a NUL, a byte that neither field can contain, so the pair
    is unambiguous: ``("a", "b\\x00c")`` and ``("a\\x00b", "c")`` cannot
    produce the same AAD.
    """

    return tenant_name(tenant_id).encode("utf-8") + b"\x00" + key_id.encode("utf-8")


class AesGcmCipher:
    """AES-256-GCM over the tenant keys held by :mod:`lares.keyring`.

    Key custody stays where P46 put it: the adapter is constructed with a
    ``key_provider(tenant_id) -> KeyMaterial`` callable and asks it on every
    call, so a shredded tenant makes ``seal``/``open`` fail rather than fall
    back to plaintext. It never opens a key file itself.

    The blob is self-describing — ``magic | version | key_id_len | key_id |
    nonce | ciphertext+tag`` — and the AAD is ``tenant_id NUL key_id``, so a
    ciphertext copied into another tenant's row, or read after a rotation under
    a different key id, fails the tag check instead of decrypting. The
    ``cryptography`` import happens on first use, not at import time, so a
    deployment that never selects this adapter does not need the extra; without
    it the call raises :class:`CryptoError` rather than degrading to the dev
    adapter.
    """

    def __init__(
        self,
        key_provider: Callable[[str], Any],
        *,
        logger: Optional[logging.Logger] = None,
        metrics: Optional[Any] = None,
    ) -> None:
        self._key_provider = key_provider
        self._logger = logger or LOGGER
        self._metrics = metrics
        self._engine: Optional[Any] = None

    def __repr__(self) -> str:  # pragma: no cover - keeps custody details out
        return "AesGcmCipher(key_provider=%r)" % (getattr(
            self._key_provider, "__qualname__", type(self._key_provider).__name__
        ),)

    def _aead(self) -> Any:
        if self._engine is None:
            try:
                from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            except ImportError as error:  # pragma: no cover - environment
                raise CryptoError(
                    "AES-GCM needs the 'crypto' extra: pip install 'lares[crypto]'"
                ) from error
            self._engine = AESGCM
        return self._engine

    def _material(self, tenant_id: str) -> Any:
        material = self._key_provider(tenant_name(tenant_id))
        key = bytes(getattr(material, "key", b""))
        if len(key) != KEY_BYTES:
            raise CryptoError(
                "tenant key must be %d bytes, got %d" % (KEY_BYTES, len(key))
            )
        key_id = str(getattr(material, "key_id", "") or "")
        if not key_id or len(key_id.encode("utf-8")) > MAX_KEY_ID_BYTES:
            raise CryptoError("tenant key id must be 1-64 bytes")
        return material

    def seal(self, tenant_id: str, plaintext: bytes) -> bytes:
        material = self._material(tenant_id)
        key_id = str(material.key_id)
        encoded = key_id.encode("utf-8")
        nonce = os.urandom(NONCE_BYTES)
        body = self._aead()(bytes(material.key)).encrypt(
            nonce, bytes(plaintext), _aead_aad(tenant_id, key_id)
        )
        return (
            AEAD_MAGIC
            + bytes([AEAD_VERSION, len(encoded)])
            + encoded
            + nonce
            + body
        )

    def open(self, tenant_id: str, blob: bytes) -> bytes:
        key_id, nonce, body = self._parse(bytes(blob))
        material = self._material(tenant_id)
        if str(material.key_id) != key_id:
            raise CryptoError("blob was sealed under another key id")
        try:
            return self._aead()(bytes(material.key)).decrypt(
                nonce, body, _aead_aad(tenant_id, key_id)
            )
        except Exception as error:  # InvalidTag, and any library error
            raise CryptoError("sealed blob failed authentication") from error

    @staticmethod
    def _parse(raw: bytes) -> Any:
        start = len(AEAD_MAGIC)
        if not raw.startswith(AEAD_MAGIC):
            raise CryptoError("not an AesGcmCipher blob")
        if len(raw) < start + 2:
            raise CryptoError("truncated AEAD header")
        version = raw[start]
        if version != AEAD_VERSION:
            raise CryptoError("unsupported AEAD blob version %d" % version)
        length = raw[start + 1]
        start += 2
        if not length or length > MAX_KEY_ID_BYTES:
            raise CryptoError("AEAD blob names an impossible key id length")
        if len(raw) < start + length + NONCE_BYTES:
            raise CryptoError("truncated AEAD blob")
        key_id = raw[start : start + length].decode("utf-8", "strict")
        start += length
        nonce = raw[start : start + NONCE_BYTES]
        return key_id, nonce, raw[start + NONCE_BYTES :]


def build_cipher(
    env: Optional[Mapping[str, str]] = None,
    *,
    logger: Optional[logging.Logger] = None,
    metrics: Optional[Any] = None,
) -> Cipher:
    """The configured cipher: the dev adapter unless ``LARES_CIPHER=aead``.

    An unknown value is an error rather than a silent fallback, and an unset
    switch still needs ``LARES_INSECURE_KEYS=1`` for :class:`DevCipher`, so a
    deployment cannot drift into framing-only "encryption" by omission. The
    AEAD adapter takes its keys from :class:`lares.keyring.Keyring` under the
    same environment, which keeps custody in one module.
    """

    source = os.environ if env is None else env
    selected = str(source.get(CIPHER_ENV) or "").strip().lower() or "dev"
    if selected == AEAD_NAME:
        from .keyring import Keyring

        return AesGcmCipher(Keyring(env=source).load, logger=logger, metrics=metrics)
    if selected in ("dev", "insecure"):
        return DevCipher(env=source, logger=logger, metrics=metrics)
    raise CryptoError("unknown %s value: %r" % (CIPHER_ENV, selected))
