"""#49 (P46): per-tenant key custody under ``LARES_KEY_DIR``.

A key file is ``<tenant>.key`` and contains
``{"key_id": "...", "key": "<base64 32 bytes>", "created_at": <float>}``. It
must be a regular, non-symlink file owned by the process and mode ``0600``;
anything else is refused rather than repaired, because silently loosening
custody is how a key ends up world-readable.

The key id travels with the key so a later rotation can decrypt with the id
recorded on a row, not with whichever key happens to be current.

Key bytes stay out of logs: ``repr(Keyring)`` shows only the directory, and
``repr(KeyMaterial)`` shows the tenant, key id and path with the bytes replaced
by a redacted marker. Neither string contains the key, so either object can be
logged or pasted into an incident report without leaking the material.
"""

from __future__ import annotations

import base64
import json
import os
import stat
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

from .crypto import CryptoError, tenant_name

KEY_DIR_ENV = "LARES_KEY_DIR"
KEY_SUFFIX = ".key"
KEY_BYTES = 32
SHRED_SUFFIX = ".shredding"


class KeyringError(CryptoError):
    """A key file is missing, mispermissioned, or malformed."""


@dataclass(frozen=True)
class KeyMaterial:
    """One tenant's key file, validated and parsed.

    ``key`` is excluded from the generated ``repr``; the explicit ``__repr__``
    below names the tenant, key id and path and puts a redacted marker where
    the bytes would be, so the material can be logged without leaking it.
    """

    tenant_id: str
    key_id: str
    key: bytes = field(repr=False)
    path: str

    def __repr__(self) -> str:
        return "KeyMaterial(tenant_id=%r, key_id=%r, secret=<redacted %d bytes>, path=%r)" % (
            self.tenant_id,
            self.key_id,
            len(self.key),
            self.path,
        )


@dataclass(frozen=True)
class ShredHandle:
    """A key moved out of the live path but not yet deleted.

    Shredding crosses two systems — the filesystem and the audit store — so the
    key is first renamed to ``<tenant>.key.shredding``. The caller records the
    event, then calls ``finish_shred``; if the event write fails it calls
    ``restore_shred`` and the live key is back. A crash between the two steps
    leaves a ``.shredding`` file that is no longer loadable by tenant and is
    reported by ``Keyring.list_staged``.
    """

    tenant_id: str
    key_id: str
    path: str
    staged_path: str


@dataclass(frozen=True)
class Rotation:
    """The result of one key rotation: the predecessor and the new current key."""

    tenant_id: str
    old_key_id: str
    material: KeyMaterial


class Keyring:
    """Per-tenant key files under ``LARES_KEY_DIR``."""

    def __init__(
        self,
        key_dir: Optional[str] = None,
        *,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        source = os.environ if env is None else env
        selected = key_dir if key_dir is not None else source.get(KEY_DIR_ENV)
        self.key_dir = os.path.abspath(selected) if selected else None

    def __repr__(self) -> str:  # pragma: no cover - keeps key bytes out of logs
        return "Keyring(%r)" % (self.key_dir,)

    def _directory(self) -> str:
        if not self.key_dir:
            raise KeyringError("%s is not set" % KEY_DIR_ENV)
        if not os.path.isdir(self.key_dir):
            raise KeyringError("key directory does not exist: %s" % self.key_dir)
        return self.key_dir

    def path_for(self, tenant_id: str) -> str:
        try:
            name = tenant_name(tenant_id)
        except CryptoError as error:
            raise KeyringError(str(error)) from error
        return os.path.join(self._directory(), name + KEY_SUFFIX)

    def _read_document(self, tenant_id: str) -> Tuple[str, Dict[str, object]]:
        """Read and validate the file, returning the path and the document."""

        path = self.path_for(tenant_id)
        try:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            raise KeyringError("no key for tenant %r" % tenant_id)
        except OSError as error:
            raise KeyringError("cannot open key for tenant %r: %s" % (tenant_id, error))
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise KeyringError("key for tenant %r is not a regular file" % tenant_id)
            if info.st_uid != os.geteuid():
                raise KeyringError(
                    "key for tenant %r is owned by uid %d, not %d"
                    % (tenant_id, info.st_uid, os.geteuid())
                )
            if stat.S_IMODE(info.st_mode) != 0o600:
                raise KeyringError(
                    "key for tenant %r must have mode 0600, got %04o"
                    % (tenant_id, stat.S_IMODE(info.st_mode))
                )
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                raw = handle.read()
        finally:
            os.close(descriptor)
        try:
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise KeyringError("key for tenant %r is not JSON: %s" % (tenant_id, error))
        if not isinstance(document, dict):
            raise KeyringError("key for tenant %r is not an object" % tenant_id)
        return path, document

    @staticmethod
    def _material(
        tenant_id: str, path: str, key_id: object, encoded: object
    ) -> KeyMaterial:
        if not isinstance(key_id, str) or not key_id.strip():
            raise KeyringError("key for tenant %r needs a non-empty key_id" % tenant_id)
        if not isinstance(encoded, str):
            raise KeyringError("key for tenant %r needs a base64 key" % tenant_id)
        try:
            key = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            raise KeyringError("key for tenant %r is not valid base64" % tenant_id)
        if len(key) != KEY_BYTES:
            raise KeyringError(
                "key for tenant %r must be %d bytes, got %d"
                % (tenant_id, KEY_BYTES, len(key))
            )
        return KeyMaterial(tenant_id=tenant_id, key_id=key_id, key=key, path=path)

    @staticmethod
    def _retired(document: Dict[str, object], path: str, tenant_id: str) -> List[Dict[str, object]]:
        retired = document.get("retired") or []
        if not isinstance(retired, list):
            raise KeyringError("key for tenant %r has a non-list retired field" % tenant_id)
        cleaned: List[Dict[str, object]] = []
        for entry in retired:
            if not isinstance(entry, dict):
                raise KeyringError(
                    "key for tenant %r has a malformed retired key" % tenant_id
                )
            Keyring._material(
                tenant_id, path, entry.get("key_id"), entry.get("key")
            )
            cleaned.append(entry)
        return cleaned

    def load(self, tenant_id: str) -> KeyMaterial:
        """The current key, which is the one new writes are sealed under."""

        path, document = self._read_document(tenant_id)
        return self._material(
            tenant_id, path, document.get("key_id"), document.get("key")
        )

    def load_key(self, tenant_id: str, key_id: str) -> KeyMaterial:
        """The key with this id, current or retired, for reading old blobs.

        Rotation keeps the predecessor in the same 0600 file under ``retired``
        so a blob framed with the old id still opens during the dual-read
        window, and a shred still removes the whole history with the file.
        """

        path, document = self._read_document(tenant_id)
        current = self._material(
            tenant_id, path, document.get("key_id"), document.get("key")
        )
        if current.key_id == key_id:
            return current
        for entry in self._retired(document, path, tenant_id):
            if entry.get("key_id") == key_id:
                return self._material(
                    tenant_id, path, entry.get("key_id"), entry.get("key")
                )
        raise KeyringError(
            "key id %r is not available for tenant %r" % (key_id, tenant_id)
        )

    def rotate(
        self,
        tenant_id: str,
        *,
        key_id: Optional[str] = None,
        now: Optional[float] = None,
    ) -> "Rotation":
        """Make a new key current, keeping the predecessor for reads.

        The write is a temp file plus ``os.replace`` in the same directory, so
        a reader never sees a half-written key file. The old key stays in the
        same 0600 document, not in a second path that could drift in mode.
        """

        path, document = self._read_document(tenant_id)
        current = self._material(
            tenant_id, path, document.get("key_id"), document.get("key")
        )
        retired = self._retired(document, path, tenant_id)
        retired.append(
            {
                "key_id": current.key_id,
                "key": base64.b64encode(current.key).decode("ascii"),
                "retired_at": float(now if now is not None else time.time()),
            }
        )
        new_id = key_id or ("kid-" + os.urandom(8).hex())
        used = {current.key_id} | {
            str(entry.get("key_id")) for entry in retired
        }
        if new_id in used:
            raise KeyringError(
                "the new key id must not reuse a current or retired id"
            )
        new_key = os.urandom(KEY_BYTES)
        updated = {
            "key_id": new_id,
            "key": base64.b64encode(new_key).decode("ascii"),
            "created_at": float(now if now is not None else time.time()),
            "retired": retired,
        }
        self._write_document(path, updated)
        material = KeyMaterial(
            tenant_id=tenant_id, key_id=new_id, key=new_key, path=path
        )
        return Rotation(
            tenant_id=tenant_id, old_key_id=current.key_id, material=material
        )

    @staticmethod
    def _write_document(path: str, document: Dict[str, object]) -> None:
        directory = os.path.dirname(path)
        # A fixed name would make a temp file left by a crash block every
        # later rotation with EEXIST, so each attempt gets its own name.
        temporary = "%s.tmp.%d.%s" % (path, os.getpid(), os.urandom(4).hex())
        try:
            descriptor = os.open(
                temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
        except OSError as error:
            raise KeyringError("cannot stage the key rewrite: %s" % error)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(
                    json.dumps(document, ensure_ascii=False).encode("utf-8")
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        try:
            directory_fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        except OSError:
            pass
        finally:
            os.close(directory_fd)

    def stage_shred(self, tenant_id: str) -> ShredHandle:
        """Move a live key out of the loadable path, keeping it recoverable.

        The caller records the shred and then calls ``finish_shred``. If the
        record fails, ``restore_shred`` puts the key back. Refusing to overwrite
        an existing ``.shredding`` file matters: a leftover is either a crashed
        shred or a key whose event was never written, and neither is safe to
        destroy silently.
        """

        material = self.load(tenant_id)
        staged = material.path + SHRED_SUFFIX
        if os.path.lexists(staged):
            raise KeyringError(
                "tenant %r already has a staged shred: %s" % (tenant_id, staged)
            )
        directory = os.path.dirname(material.path)
        prefix = os.path.basename(material.path) + ".tmp"
        leftovers = sorted(
            name for name in os.listdir(directory) if name.startswith(prefix)
        )
        if leftovers:
            raise KeyringError(
                "tenant %r has a leftover rewrite temp file: %s"
                % (tenant_id, os.path.join(directory, leftovers[0]))
            )
        try:
            os.replace(material.path, staged)
        except OSError as error:
            raise KeyringError("cannot stage key for tenant %r: %s" % (tenant_id, error))
        return ShredHandle(
            tenant_id=tenant_id,
            key_id=material.key_id,
            path=material.path,
            staged_path=staged,
        )

    def finish_shred(self, handle: ShredHandle) -> None:
        """Delete a staged key once its shred event is durable."""

        try:
            os.unlink(handle.staged_path)
        except FileNotFoundError:
            return
        except OSError as error:
            raise KeyringError(
                "cannot delete staged key for tenant %r: %s"
                % (handle.tenant_id, error)
            )

    def restore_shred(self, handle: ShredHandle) -> None:
        """Put a staged key back after the shred event could not be written.

        A live key that reappeared at ``handle.path`` after the stage is a new
        key, not this one: replacing it would destroy material nobody decided
        to shred. Refusing leaves both files on disk for reconciliation.
        """

        if os.path.lexists(handle.path):
            raise KeyringError(
                "cannot restore staged key for tenant %r: a live key reappeared "
                "at %s" % (handle.tenant_id, handle.path)
            )
        try:
            os.replace(handle.staged_path, handle.path)
        except OSError as error:
            raise KeyringError(
                "cannot restore staged key for tenant %r: %s"
                % (handle.tenant_id, error)
            )

    def shred(self, tenant_id: str) -> str:
        """Delete one tenant's key and return its key id.

        This is the filesystem half only. Callers that need the recorded fact
        use :func:`lares.tenant_keys.shred_tenant`, which stages the file, writes
        the event, and only then deletes it.
        """

        handle = self.stage_shred(tenant_id)
        self.finish_shred(handle)
        return handle.key_id

    def list_staged(self) -> list[str]:
        """Tenants with a staged shred left behind, likely by a crash."""

        directory = self._directory()
        suffix = KEY_SUFFIX + SHRED_SUFFIX
        return sorted(
            entry[: -len(suffix)]
            for entry in os.listdir(directory)
            if entry.endswith(suffix) and entry[: -len(suffix)]
        )

    def list_tenants(self) -> list[str]:
        """Tenant ids that have a key-shaped filename; ``load`` validates one."""

        directory = self._directory()
        names = []
        for entry in os.listdir(directory):
            if not entry.endswith(KEY_SUFFIX):
                continue
            tenant = entry[: -len(KEY_SUFFIX)]
            try:
                tenant_name(tenant)
            except CryptoError:
                continue
            names.append(tenant)
        return sorted(names)
