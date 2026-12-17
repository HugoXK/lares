"""Forward persona-spec schema upcasters (#28 short follow-up for #25).

Stored persona versions are immutable JSON. When the spec schema changes, reads
upcast a private deep copy through one registered step per version and return a
version-tagged spec; the stored document is never mutated. Missing upcasters,
future versions, downgrade requests, malformed input and invalid canon raise
typed :class:`PersonaSpecMigrationError` instead of crashing mid-read.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, Mapping, Optional

from .migrations import canonical_spec_json

CURRENT_SPEC_SCHEMA = 1
MIN_SPEC_SCHEMA = 0

Upcaster = Callable[[Dict[str, Any]], Mapping[str, Any]]


class PersonaSpecMigrationError(ValueError):
    """A persona spec cannot be upcast to the requested schema version."""


def _version(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PersonaSpecMigrationError(f"{label} must be an integer")
    if value < MIN_SPEC_SCHEMA or value > CURRENT_SPEC_SCHEMA:
        raise PersonaSpecMigrationError(
            f"{label} {value} is outside supported range "
            f"{MIN_SPEC_SCHEMA}..{CURRENT_SPEC_SCHEMA}"
        )
    return value


def _schema_version_raw(spec: Mapping) -> Any:
    """Read the version marker from the spec or a legacy card wrapper."""

    current: Any = spec
    seen = set()
    while isinstance(current, Mapping) and id(current) not in seen:
        seen.add(id(current))
        if "schema_version" in current:
            return current["schema_version"]
        nested = None
        for key in ("spec", "data"):
            candidate = current.get(key)
            if isinstance(candidate, Mapping):
                nested = candidate
                break
        current = nested
    return CURRENT_SPEC_SCHEMA


def spec_schema_version(spec: Any) -> int:
    """Schema version of a stored spec; an unversioned spec is current.

    Legacy cards may carry the marker inside a ``spec`` or ``data`` wrapper;
    those wrappers are inspected so the marker is not silently ignored.
    """

    if not isinstance(spec, Mapping):
        raise PersonaSpecMigrationError("persona spec must be an object")
    return _version(_schema_version_raw(spec), "schema_version")


def _v0_to_v1(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Unwrap the legacy native/SillyTavern card containers into flat fields.

    v0 accepted ``{"spec": {"data": {...}}}``, ``{"data": {...}}`` and flat
    mappings (the same shapes ``PersonaSpec.from_card`` reads). v1 keeps the
    semantic top-level fields only, drops the wrapper keys, and tags the
    version so later steps have an unambiguous source.
    """

    container = spec.get("spec") if isinstance(spec.get("spec"), Mapping) else spec
    data = container.get("data") if isinstance(container.get("data"), Mapping) else container
    return {str(key): copy.deepcopy(value) for key, value in data.items()
            if key not in ("spec", "data", "schema_version")}


#: Built-in steps keyed by the version they migrate *from*.
UPCASTERS: Dict[int, Upcaster] = {0: _v0_to_v1}


def upcast_persona_spec(
    spec: Any,
    *,
    target_version: int = CURRENT_SPEC_SCHEMA,
    upcasters: Optional[Mapping[int, Upcaster]] = None,
) -> Dict[str, Any]:
    """Return a deep-copied, validated spec migrated to ``target_version``.

    The input mapping and its nested values are never mutated. Every step must
    return a mapping; canon is compiled when present so an upcast cannot hide a
    contradiction, and the result is round-tripped through the canonical spec
    encoder so non-finite or non-JSON values fail as typed migration errors and
    the returned value is canonical (for example tuples become lists).
    """

    if not isinstance(spec, Mapping):
        raise PersonaSpecMigrationError("persona spec must be an object")
    target = _version(target_version, "target_version")
    source = spec_schema_version(spec)
    if target < source:
        raise PersonaSpecMigrationError(
            f"cannot downgrade persona spec schema v{source} to v{target}"
        )
    chain = UPCASTERS if upcasters is None else upcasters
    try:
        working = copy.deepcopy(dict(spec))
    except RecursionError:
        raise PersonaSpecMigrationError(
            "persona spec is too deeply nested or cyclic to copy"
        ) from None
    version = source
    while version < target:
        step = chain.get(version)
        if step is None:
            raise PersonaSpecMigrationError(
                f"no upcaster from persona spec schema v{version} to v{version + 1}"
            )
        try:
            migrated = step(copy.deepcopy(working))
        except PersonaSpecMigrationError:
            raise
        except RecursionError:
            raise PersonaSpecMigrationError(
                f"persona spec upcaster v{version} exceeded recursion depth"
            ) from None
        except Exception as error:
            raise PersonaSpecMigrationError(
                f"persona spec upcaster v{version} failed: {type(error).__name__}"
            ) from None
        if not isinstance(migrated, Mapping):
            raise PersonaSpecMigrationError(
                f"persona spec upcaster v{version} must return an object"
            )
        try:
            working = copy.deepcopy(dict(migrated))
        except RecursionError:
            raise PersonaSpecMigrationError(
                f"persona spec upcaster v{version} result is too deeply nested or cyclic"
            ) from None
        version += 1
        working["schema_version"] = version
    working["schema_version"] = target
    if "canon" in working or "canon_rules" in working:
        from .persona import compile_canon

        try:
            compile_canon(working)
        except RecursionError:
            raise PersonaSpecMigrationError(
                f"persona spec v{target} canon is too deeply nested or cyclic"
            ) from None
        except ValueError as error:
            raise PersonaSpecMigrationError(
                f"persona spec v{target} has invalid canon: {error}"
            ) from None
    try:
        canonical = canonical_spec_json(working)
    except RecursionError:
        raise PersonaSpecMigrationError(
            f"persona spec v{target} is too deeply nested or cyclic"
        ) from None
    except (TypeError, ValueError) as error:
        raise PersonaSpecMigrationError(
            f"persona spec v{target} is not JSON-serializable: {error}"
        ) from None
    return json.loads(canonical)


def upcast_stored_spec_json(
    raw_json: str, *, target_version: int = CURRENT_SPEC_SCHEMA
) -> str:
    """Read a stored JSON document as an upcasted canonical string.

    The original string is untouched; malformed JSON becomes the same typed
    migration error as an incompatible spec.
    """

    if not isinstance(raw_json, str):
        raise PersonaSpecMigrationError("stored persona spec must be JSON text")
    try:
        parsed = json.loads(raw_json)
    except RecursionError:
        raise PersonaSpecMigrationError(
            "stored persona spec is too deeply nested"
        ) from None
    except ValueError:
        raise PersonaSpecMigrationError("stored persona spec is not valid JSON") from None
    result = upcast_persona_spec(parsed, target_version=target_version)
    try:
        return canonical_spec_json(result)
    except RecursionError:
        raise PersonaSpecMigrationError(
            "stored persona spec is too deeply nested or cyclic"
        ) from None
    except (TypeError, ValueError) as error:
        raise PersonaSpecMigrationError(
            f"stored persona spec is not JSON-serializable: {error}"
        ) from None
