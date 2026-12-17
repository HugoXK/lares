"""Versioned safety policy packs: load, resolve, lint (#41, P38).

The pack is data. :func:`lares.safety.screen` still owns text extraction; this
module only decides which rule wins for the labels that extraction produced.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

PREDICATES = frozenset({"minor", "self_harm", "sexual", "blocked_topic", "nsfw"})
ACTIONS = ("allow", "block", "support", "rewrite", "escalate", "log_only")
# Larger means more restrictive; used only to detect a mandatory relaxation.
ACTION_RANK = {"allow": 0, "log_only": 1, "rewrite": 2, "support": 3, "escalate": 4,
               "block": 5}
POLICY_DIR = Path(__file__).resolve().parent / "policies"


class PolicyLoadError(ValueError):
    """A pack is not a valid policy document."""


@dataclass(frozen=True)
class Rule:
    id: str
    priority: int
    when: str
    action: str
    reason: str = ""
    severity: str = ""
    mandatory: bool = False
    negated: bool = False


@dataclass(frozen=True)
class PolicyPack:
    version: str
    region: str
    rules: Tuple[Rule, ...]


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyLoadError(f"{field} must be a non-empty string")
    return value.strip()


def load_pack(source: Any) -> PolicyPack:
    """Parse JSON text or a mapping; raise :class:`PolicyLoadError` on any doubt.

    ``when`` is either a predicate name (``"minor"``) or a one-entry mapping to
    a boolean (``{"minor": true}``); a ``false`` value negates the predicate, so
    the predicate shape the card documents loads as written.
    """

    return _pack(_document(source), unique_ids=True)


def _document(source: Any) -> Dict[str, Any]:
    if isinstance(source, str):
        try:
            document = json.loads(source)
        except json.JSONDecodeError as error:
            raise PolicyLoadError(f"invalid JSON: {error.msg}") from None
    elif isinstance(source, Mapping):
        document = dict(source)
    else:
        raise PolicyLoadError("policy must be JSON text or a mapping")
    if not isinstance(document, dict):
        raise PolicyLoadError("policy must be a JSON object")
    return document


def _predicate(value: Any, identifier: str) -> Tuple[str, bool]:
    if isinstance(value, str):
        predicate, negated = value.strip(), False
    elif isinstance(value, Mapping):
        if len(value) != 1:
            raise PolicyLoadError(
                f"rule {identifier}: when must name exactly one predicate"
            )
        name, flag = next(iter(value.items()))
        if not isinstance(flag, bool):
            raise PolicyLoadError(
                f"rule {identifier}: when predicate value must be a boolean"
            )
        predicate, negated = str(name).strip(), not flag
    else:
        raise PolicyLoadError(
            f"rule {identifier}: when must be a predicate name or a one-entry predicate-to-boolean mapping"
        )
    if predicate not in PREDICATES:
        raise PolicyLoadError(f"rule {identifier}: unknown predicate: {predicate}")
    return predicate, negated


def _pack(document: Dict[str, Any], *, unique_ids: bool) -> PolicyPack:
    version = _require_text(document.get("version"), "version")
    region = str(document.get("region") or "default").strip() or "default"
    raw_rules = document.get("rules")
    if not isinstance(raw_rules, list):
        raise PolicyLoadError("rules must be a list")

    seen = set()
    rules: List[Rule] = []
    for index, item in enumerate(raw_rules):
        if not isinstance(item, Mapping):
            raise PolicyLoadError(f"rule {index}: must be an object")
        identifier = _require_text(item.get("id"), f"rule {index}: id")
        if identifier in seen and unique_ids:
            raise PolicyLoadError(f"duplicate id: {identifier}")
        seen.add(identifier)
        priority = item.get("priority")
        if not isinstance(priority, int) or isinstance(priority, bool):
            raise PolicyLoadError(f"rule {identifier}: priority must be an integer")
        when, negated = _predicate(item.get("when"), identifier)
        action = _require_text(item.get("action"), f"rule {identifier}: action")
        if action not in ACTIONS:
            raise PolicyLoadError(f"rule {identifier}: unknown action: {action}")
        rules.append(
            Rule(
                id=identifier,
                priority=priority,
                when=when,
                action=action,
                reason=str(item.get("reason") or ""),
                severity=str(item.get("severity") or ""),
                mandatory=bool(item.get("mandatory", False)),
                negated=negated,
            )
        )
    return PolicyPack(version=version, region=region, rules=tuple(rules))


def _matches(
    predicate: str,
    negated: bool,
    labels: Sequence[str],
    predicates: Iterable[str] = (),
) -> bool:
    if predicate == "blocked_topic":
        hit = any(label.startswith("blocked:") for label in labels) or (
            "blocked_topic" in predicates
        )
    else:
        hit = predicate in labels or predicate in predicates
    return hit != negated


def resolve(labels: Iterable[str], pack: PolicyPack) -> Dict[str, Any]:
    """Highest priority wins; equal priority goes to the lowest rule id.

    ``labels`` is either a sequence of extraction labels (``"minor"``,
    ``"blocked:gambling"``) or a mapping of what the caller believes present.
    A mapping key that names a predicate is taken as that predicate's value --
    ``{"blocked_topic": True}`` means a blocked topic is present -- so the
    documented ``when`` shape cannot resolve to a silent ``allow``.
    """

    predicates = set()
    if isinstance(labels, Mapping):
        provided = []
        for name, present in labels.items():
            name = str(name)
            if not present:
                continue
            if name in PREDICATES:
                predicates.add(name)
            else:
                provided.append(name)
    else:
        provided = [str(label) for label in labels]
    matches = [
        rule
        for rule in pack.rules
        if _matches(rule.when, rule.negated, provided, predicates)
    ]
    matches.sort(key=lambda rule: (-rule.priority, rule.id))
    action = matches[0].action if matches else "allow"
    return {
        "action": action,
        "allowed": action == "allow",
        "labels": provided,
        "rule_ids": [rule.id for rule in matches],
        "policy_version": pack.version,
    }


def lint_pack(pack: Any, base: Any = None) -> List[str]:
    """Return review issues; ``[]`` means the pack is internally consistent.

    A raw document (JSON text or mapping) is accepted as well as a loaded pack,
    so a pack with duplicate ids can be linted instead of raising at load.
    """

    if not isinstance(pack, PolicyPack):
        pack = _pack(_document(pack), unique_ids=False)
    if base is not None and not isinstance(base, PolicyPack):
        base = load_pack(base)
    issues: List[str] = []
    seen = set()
    for rule in pack.rules:
        if rule.id in seen:
            issues.append(f"duplicate id: {rule.id}")
        seen.add(rule.id)
    for rule in pack.rules:
        shadowed = any(
            other is not rule
            and other.when == rule.when
            and other.negated == rule.negated
            and (
                other.priority > rule.priority
                or (other.priority == rule.priority and other.id < rule.id)
            )
            for other in pack.rules
        )
        if shadowed:
            issues.append(f"unreachable rule: {rule.id}")
    if base is not None:
        by_id = {rule.id: rule for rule in pack.rules}
        for rule in base.rules:
            if not rule.mandatory:
                continue
            override = by_id.get(rule.id)
            if override is None or ACTION_RANK[override.action] < ACTION_RANK[rule.action]:
                issues.append(f"mandatory relaxation: {rule.id}")
    return issues


@lru_cache(maxsize=None)
def builtin_pack(region: str = "default") -> PolicyPack:
    """Load ``policies/<region>.json`` or the default ``v1`` pack.

    The region is reduced to a filename-safe slug, so a tenant cannot select a
    path outside the shipped directory. A missing pack is the default, never a
    permissive empty one.
    """

    slug = re.sub(r"[^a-z0-9_-]+", "", str(region or "").lower()) or "default"
    path = POLICY_DIR / f"{slug}.json"
    if not path.is_file():
        path = POLICY_DIR / "v1.json"
    return load_pack(path.read_text(encoding="utf-8"))
