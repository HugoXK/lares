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


def spec_schema_version(spec: Any) -> int:
    """Schema version of a stored spec; an unversioned spec is current."""

    if not isinstance(spec, Mapping):
        raise PersonaSpecMigrationError("persona spec must be an object")
    raw = spec.get("schema_version", CURRENT_SPEC_SCHEMA)
    return _version(raw, "schema_version")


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
    encoder so non-finite or non-JSON values fail as typed migration errors.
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
    working = copy.deepcopy(dict(spec))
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
        except Exception as error:
            raise PersonaSpecMigrationError(
                f"persona spec upcaster v{version} failed: {type(error).__name__}"
            ) from None
        if not isinstance(migrated, Mapping):
            raise PersonaSpecMigrationError(
                f"persona spec upcaster v{version} must return an object"
            )
        working = copy.deepcopy(dict(migrated))
        version += 1
        working["schema_version"] = version
    working["schema_version"] = target
    if "canon" in working or "canon_rules" in working:
        from .persona import compile_canon

        try:
            compile_canon(working)
        except ValueError as error:
            raise PersonaSpecMigrationError(
                f"persona spec v{target} has invalid canon: {error}"
            ) from None
    try:
        canonical_spec_json(working)
    except (TypeError, ValueError) as error:
        raise PersonaSpecMigrationError(
            f"persona spec v{target} is not JSON-serializable: {error}"
        ) from None
    return working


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
    except ValueError:
        raise PersonaSpecMigrationError("stored persona spec is not valid JSON") from None
    return canonical_spec_json(
        upcast_persona_spec(parsed, target_version=target_version)
    )
