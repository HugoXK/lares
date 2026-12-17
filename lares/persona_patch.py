"""Reviewed persona patch workflow (#28).

A patch is a JSON-merge-patch mapping over one immutable persona version.
``preview`` normalises the patch, validates canon, computes the candidate spec,
its canonical hash, the changed fields, and the semver the new version would
receive, then binds all of it to a ``reviewed_hash``. Applying requires that
exact hash and refuses to run when a newer version has landed since the base:
the operator must preview the new head instead of silently stacking a stale
review.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping

from .migrations import canonical_spec_hash, canonical_spec_json

PATCH_VERSION = "persona-patch/1"


class PersonaPatchError(ValueError):
    """A persona patch is malformed, invalid, or a no-op."""


def _json_safe(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PersonaPatchError(f"{path} must be a finite number")
        return value
    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        result: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise PersonaPatchError(f"{path} keys must be non-empty strings")
            result[key] = _json_safe(item, f"{path}.{key}")
        return result
    raise PersonaPatchError(f"{path} must be JSON-compatible")


def normalize_persona_patch(patch: Any) -> Dict[str, Any]:
    if not isinstance(patch, Mapping):
        raise PersonaPatchError("patch must be an object")
    clean = _json_safe(dict(patch), "patch")
    if not clean:
        raise PersonaPatchError("patch must name at least one spec field")
    return clean


def _merge_mapping(base: Mapping[str, Any], patch: Mapping[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, Mapping):
            existing = result.get(key)
            child = existing if isinstance(existing, Mapping) else {}
            result[key] = _merge_mapping(child, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def merge_persona_spec(base: Any, patch: Any) -> Dict[str, Any]:
    """Apply a normalised JSON-merge patch and validate canon constraints."""

    if not isinstance(base, Mapping):
        raise PersonaPatchError("base persona spec must be an object")
    clean = normalize_persona_patch(patch)
    candidate = _merge_mapping(base, clean)
    if canonical_spec_json(candidate) == canonical_spec_json(base):
        raise PersonaPatchError("patch makes no change to the spec")
    if "canon" in candidate or "canon_rules" in candidate:
        from .persona import compile_canon

        try:
            compile_canon(candidate)
        except ValueError as error:
            raise PersonaPatchError(str(error)) from None
    return candidate


_MISSING = object()


def _same_json_value(left: Any, right: Any) -> bool:
    if left is _MISSING or right is _MISSING:
        return left is right
    return canonical_spec_json(left) == canonical_spec_json(right)


def patch_changes(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Changed top-level fields as sorted ``{field, before, after}`` rows."""

    changes: List[Dict[str, Any]] = []
    for field in sorted(set(base) | set(candidate)):
        before = base[field] if field in base else _MISSING
        after = candidate[field] if field in candidate else _MISSING
        if _same_json_value(before, after):
            continue
        changes.append(
            {"field": field,
             "before": copy.deepcopy(None if before is _MISSING else before),
             "after": copy.deepcopy(None if after is _MISSING else after)}
        )
    return changes


def persona_patch_review_hash(
    character_id: str,
    base_version_id: str,
    base_spec_hash: str,
    patch: Mapping[str, Any],
    candidate_spec_hash: str,
) -> str:
    payload = {
        "version": PATCH_VERSION,
        "character_id": character_id,
        "base_version_id": base_version_id,
        "base_spec_hash": base_spec_hash,
        "patch": patch,
        "candidate_spec_hash": candidate_spec_hash,
    }
    return canonical_spec_hash(payload)
