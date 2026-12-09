"""#49 (P46): the envelope-encryption seam, the real AEAD, and the dev adapter.

``Cipher`` is the port a real AEAD plugs into. ``AesGcmCipher`` is the
production adapter: AES-256-GCM from the optional ``crypto`` extra, with a
self-describing frame and tenant/key-bound associated data. ``DevCipher`` is a
framing-only adapter that cannot be enabled by accident. Key custody lives in
:mod:`lares.keyring`, so this module stays a protocol plus the adapters.

The dev adapter is deliberately not encryption: ``seal`` writes the tenant id
and the plaintext back out. Its value is that every caller, test, and migration
reads through the same two methods as the AEAD adapter, and that enabling it
requires the explicit ``LARES_INSECURE_KEYS=1`` switch, logs
``security.insecure_cipher`` on every call, and increments a metric so a
deployment that stays in dev mode is visible rather than assumed.

Selecting the real adapter is explicit: ``LARES_CIPHER=aead`` plus a keyring.
An unavailable ``cryptography`` install is a startup error, never a silent
downgrade to the dev adapter.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

LOGGER = logging.getLogger("lares.crypto")

INSECURE_KEYS_ENV = "LARES_INSECURE_KEYS"
CIPHER_ENV = "LARES_CIPHER"
AEAD = "aead"
DEV_MAGIC = b"LRDEV1\x00"
AEAD_MAGIC = b"LRAES1\x00"
AEAD_VERSION = 1
NONCE_BYTES = 12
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

    frame_magic = DEV_MAGIC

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


class AesGcmCipher:
    """AES-256-GCM ``Cipher`` backed by per-tenant keys.

    Frame: ``magic || version || key_id_len || key_id || nonce || ciphertext``.
    ``frame_magic`` is public so the storage seam can tell a frame from a
    plaintext row that happens to start with the seam's marker.
    The tag is appended to the ciphertext by GCM. The associated data is
    ``tenant_id \\x00 key_id``, so a blob copied to another tenant, opened with
    another key, or edited in transit fails authentication instead of
    returning bytes.

    The adapter owns the envelope: callers never pass a key, nonce, or key id.
    ``cryptography`` is imported at construction, so a deployment that selects
    ``LARES_CIPHER=aead`` without the extra gets a typed startup error.
    """

    frame_magic = AEAD_MAGIC

    def __init__(
        self,
        keyring: Any,
        *,
        logger: Optional[logging.Logger] = None,
        metrics: Optional[Any] = None,
    ) -> None:
        try:
            from cryptography.exceptions import InvalidTag
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as error:  # pragma: no cover - environment specific
            raise CryptoError(
                "LARES_CIPHER=aead requires the optional 'crypto' extra: "
                "pip install 'lares[crypto]'"
            ) from error
        self._keyring = keyring
        self._aesgcm = AESGCM
        self._invalid_tag = InvalidTag
        self._logger = logger or LOGGER
        self._metrics = metrics

    def __repr__(self) -> str:  # pragma: no cover - never show key material
        return "AesGcmCipher(keyring=%r)" % (self._keyring,)

    @staticmethod
    def _aad(tenant_id: str, key_id: str) -> bytes:
        return tenant_id.encode("utf-8") + b"\x00" + key_id.encode("utf-8")

    def _note_auth_failure(self, tenant_id: str) -> None:
        # #622 review finding 1: a tampered blob used to fail silently. Only
        # the validated tenant name is logged; no key bytes, nonce, or
        # plaintext reach the log line.
        self._logger.warning(
            "security.cipher_auth_failed",
            extra={"fields": {"tenant_id": tenant_id, "operation": "open"}},
        )
        if self._metrics is not None:
            self._metrics.inc(
                "lares_cipher_auth_failed_total", labels={"operation": "open"}
            )

    def _key(self, tenant_id: str) -> Any:
        material = self._keyring.load(tenant_id)
        key_id = str(getattr(material, "key_id", "") or "")
        key = getattr(material, "key", None)
        if not key_id or not isinstance(key, (bytes, bytearray)):
            raise CryptoError("key material for %r is malformed" % tenant_id)
        if len(key) != 32:
            raise CryptoError(
                "key material for %r must be 32 bytes" % tenant_id
            )
        return key_id, bytes(key)

    def _key_for(self, tenant_id: str, key_id: str) -> Any:
        """The key with this id, so a rotated predecessor still opens a blob."""

        loader = getattr(self._keyring, "load_key", None)
        material = (
            loader(tenant_id, key_id)
            if loader is not None
            else self._keyring.load(tenant_id)
        )
        found = str(getattr(material, "key_id", "") or "")
        key = getattr(material, "key", None)
        if found != key_id or not isinstance(key, (bytes, bytearray)):
            raise CryptoError(
                "key id %r is not available for tenant %r" % (key_id, tenant_id)
            )
        if len(key) != 32:
            raise CryptoError(
                "key material for %r must be 32 bytes" % tenant_id
            )
        return bytes(key)

    def seal(self, tenant_id: str, plaintext: bytes) -> bytes:
        name = tenant_name(tenant_id)
        key_id, key = self._key(name)
        encoded = key_id.encode("utf-8")
        if not 0 < len(encoded) <= 255:
            raise CryptoError("key id must be 1-255 bytes")
        nonce = os.urandom(NONCE_BYTES)
        sealed = self._aesgcm(key).encrypt(
            nonce, bytes(plaintext), self._aad(name, key_id)
        )
        return (
            AEAD_MAGIC
            + bytes([AEAD_VERSION, len(encoded)])
            + encoded
            + nonce
            + sealed
        )

    def open(self, tenant_id: str, blob: bytes) -> bytes:
        name = tenant_name(tenant_id)
        raw = bytes(blob)
        head = len(AEAD_MAGIC)
        if not raw.startswith(AEAD_MAGIC):
            raise CryptoError("not an AES-GCM blob")
        if len(raw) < head + 2:
            raise CryptoError("truncated AES-GCM header")
        version, id_length = raw[head], raw[head + 1]
        if version != AEAD_VERSION:
            raise CryptoError("unsupported AES-GCM blob version %d" % version)
        start = head + 2
        if not id_length or len(raw) < start + id_length + NONCE_BYTES:
            raise CryptoError("truncated AES-GCM frame")
        # #622 review: a tampered key id is a tamper like any other byte of the
        # frame, so it must reach the documented ``CryptoError`` rather than
        # escaping as ``UnicodeDecodeError`` and bypassing a caller's
        # fail-closed ``except CryptoError``.
        try:
            key_id = raw[start : start + id_length].decode("utf-8", "strict")
        except UnicodeDecodeError as error:
            raise CryptoError("key id is not valid UTF-8") from error
        start += id_length
        nonce = raw[start : start + NONCE_BYTES]
        sealed = raw[start + NONCE_BYTES :]
        key = self._key_for(name, key_id)
        try:
            return self._aesgcm(key).decrypt(
                nonce, sealed, self._aad(name, key_id)
            )
        except self._invalid_tag as error:
            self._note_auth_failure(name)
            raise CryptoError("ciphertext failed authentication") from error


def build_cipher(
    env: Optional[Mapping[str, str]] = None,
    *,
    logger: Optional[logging.Logger] = None,
    metrics: Optional[Any] = None,
    keyring: Optional[Any] = None,
) -> Cipher:
    """The configured cipher, selected explicitly by ``LARES_CIPHER``.

    ``aead`` needs a keyring and the optional extra; ``dev``/unset keeps the
    loud framing adapter, which itself refuses without ``LARES_INSECURE_KEYS``.
    Selecting ``aead`` without a usable key directory is refused here, at
    construction, so an operator does not learn about it on the first ``seal``.
    """

    source = os.environ if env is None else env
    selected = str(source.get(CIPHER_ENV) or "").strip().lower()
    if selected == AEAD:
        if keyring is None:
            raise CryptoError("LARES_CIPHER=aead requires a keyring")
        # #622 review F2: the lazy case used to construct a cipher and only
        # fail on the first seal(); the key directory is validated here.
        key_dir = getattr(keyring, "key_dir", None)
        if not key_dir:
            raise CryptoError("LARES_CIPHER=aead requires LARES_KEY_DIR to be set")
        if not os.path.isdir(str(key_dir)):
            raise CryptoError(
                "LARES_KEY_DIR does not exist: %s" % key_dir
            )
        return AesGcmCipher(keyring, logger=logger, metrics=metrics)
    if selected in ("", "dev", "insecure"):
        return DevCipher(env=source, logger=logger, metrics=metrics)
    raise CryptoError("unknown LARES_CIPHER value %r" % selected)

