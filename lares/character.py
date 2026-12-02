"""Character card lint, diff, and import (#32) - offline, no model, no network.

Every finding is a JSON record ``{code, severity, path, message}``; human
output derives from it. Lint reads the compiled spec: required fields and the
empty-canon rule are ``PersonaSpec.validate`` (P22/#25's validators when they
land) and the safety screen is ``lares.safety.screen``.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .persona import OOC_MARKERS, PersonaSpec, parse_min_age
from .safety import Policy, screen

MAX_PROMPT_CHARS = 6000

# ``PersonaSpec.validate`` speaks review sentences; the report needs stable
# machine codes. This is an adaptor table, not a second validator.
_CODES = {
    "name is required": ("character.name.missing", "error"),
    "identity.description is empty": ("character.description.empty", "warning"),
    "voice.system_prompt and traits.personality are both empty": (
        "character.voice.empty", "error"),
    "canon is empty; persona consistency cannot be evaluated": ("canon.empty", "error"),
    "boundaries.min_age must be >= 18 for the default policy": ("boundaries.min_age", "error"),
    "boundaries.min_age must be an integer": ("boundaries.min_age", "error"),
}
_SLUG = re.compile(r"[^a-z0-9]+")


def finding(code: str, severity: str, path: str, message: str) -> Dict[str, str]:
    return {"code": code, "severity": severity, "path": path, "message": message}


def load_card(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            card = json.load(handle)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: not valid JSON ({error.msg} at line {error.lineno})")
    except OSError as error:
        raise ValueError(f"{path}: {error.strerror or error}")
    if not isinstance(card, dict):
        raise ValueError(f"{path}: card must be a JSON object")
    return card


def _data(card: Dict[str, Any]) -> Dict[str, Any]:
    spec = card.get("spec") if isinstance(card.get("spec"), dict) else card
    return spec.get("data") if isinstance(spec.get("data"), dict) else spec


def _tavern(card: Dict[str, Any]) -> List[Dict[str, str]]:
    """Broken Tavern fields the compiler would otherwise drop silently."""

    data, found = _data(card), []
    book = data.get("character_book")
    if isinstance(book, dict):
        entries = book.get("entries", [])
        if not isinstance(entries, list):
            found.append(finding("card.tavern.entries", "error", "character_book.entries",
                                 "entries must be a list of lore objects"))
            entries = []
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                found.append(finding("card.tavern.entry", "error",
                                     f"character_book.entries[{index}]",
                                     "entry must be an object"))
    elif book is not None:
        found.append(finding("card.tavern.character_book", "error", "character_book",
                             "character_book must be an object"))
    examples = data.get("mes_example")
    if examples is not None and not isinstance(examples, (str, list, tuple)):
        found.append(finding("card.tavern.mes_example", "error", "mes_example",
                             "mes_example must be a string or a list"))
    return found


def _canon(spec: PersonaSpec) -> List[Dict[str, str]]:
    found: List[Dict[str, str]] = []
    seen: Dict[str, int] = {}
    labels: Dict[str, Tuple[int, str]] = {}
    for index, entry in enumerate(spec.canon):
        folded = entry.strip().lower()
        if folded in seen:
            found.append(finding("canon.duplicate", "warning", f"canon[{index}]",
                                 f"duplicates canon[{seen[folded]}]"))
            continue
        seen[folded] = index
        label, separator, content = entry.partition(":")
        key = label.strip().lower()
        if separator and key:
            if key in labels and labels[key][1] != content.strip():
                found.append(finding("canon.conflict", "error", f"canon[{index}]",
                                     f"'{key}' is fixed differently at canon[{labels[key][0]}]"))
            labels.setdefault(key, (index, content.strip()))
    return found


def _budget(spec: PersonaSpec) -> List[Dict[str, str]]:
    prompt = spec.render_system_prompt(max_chars=0)
    if len(prompt) <= MAX_PROMPT_CHARS:
        return []
    sections = spec.sections()
    largest = max(sections, key=lambda name: len(sections[name])) if sections else ""
    return [finding(
        "budget.prompt.oversized", "error", "prompt",
        f"{len(prompt)} chars exceeds the {MAX_PROMPT_CHARS}-char budget "
        f"(~{len(prompt) // 4} tokens); largest section '{largest}' is "
        f"{len(sections.get(largest, ''))} chars - trim it first")]


def _safety(spec: PersonaSpec) -> List[Dict[str, str]]:
    boundaries = spec.boundaries or {}
    min_age = parse_min_age(boundaries.get("min_age", 18))
    policy = Policy(min_age=18 if min_age is None else min_age,
                    nsfw=bool(boundaries.get("nsfw", False)),
                    blocked_topics=[str(t) for t in boundaries.get("blocked_topics", [])])
    prompt = spec.render_system_prompt(max_chars=0)
    verdict = screen(prompt, policy)
    found: List[Dict[str, str]] = []
    if verdict["action"] == "block":
        found.append(finding("safety.blocked", "error", "prompt",
                             "card text trips: " + ", ".join(verdict["labels"])))
    elif verdict["action"] == "support":
        found.append(finding("safety.support", "warning", "prompt",
                             "self-harm language; the runtime answers with resources"))
    for language, markers in OOC_MARKERS.items():
        for marker in [item for item in markers if item in prompt.lower()]:
            found.append(finding("safety.ooc_marker", "warning", "prompt",
                                 f"out-of-character marker ({language}): {marker}"))
    return found


def lint_card(card: Dict[str, Any]) -> List[Dict[str, str]]:
    """Return findings sorted by path then code; empty means a clean card."""

    found = _tavern(card)
    try:
        spec = PersonaSpec.from_card(card)
    except (TypeError, ValueError, AttributeError) as error:
        found.append(finding("card.unreadable", "error", "$",
                             f"cannot compile the card: {error}"))
        return sorted(found, key=lambda item: (item["path"], item["code"]))
    for issue in spec.validate():
        code, severity = _CODES.get(issue, ("character.invalid", "warning"))
        found.append(finding(code, severity, "spec", issue))
    found.extend(_canon(spec))
    found.extend(_budget(spec))
    found.extend(_safety(spec))
    return sorted(found, key=lambda item: (item["path"], item["code"]))


def exit_code(findings: List[Dict[str, str]]) -> int:
    return 1 if any(item["severity"] == "error" for item in findings) else 0


def _comparable(spec: PersonaSpec) -> Dict[str, str]:
    fields: Dict[str, str] = {}

    def walk(value: Any, prefix: str) -> None:
        if isinstance(value, dict):
            for key in value:
                walk(value[key], f"{prefix}.{key}" if prefix else str(key))
        else:
            fields[prefix] = json.dumps(
                list(value) if isinstance(value, (list, tuple)) else value,
                ensure_ascii=False, sort_keys=True)

    walk({key: getattr(spec, key) for key in (
        "identity", "traits", "voice", "boundaries", "relationships",
        "canon", "examples", "greeting")}, "")
    return fields


def _breaking(path: str, before: Optional[str], after: Optional[str]) -> bool:
    if path.startswith("canon"):
        return True
    if path == "boundaries.min_age" and None not in (before, after):
        old, new = parse_min_age(json.loads(before)), parse_min_age(json.loads(after))
        if old is None or new is None:
            return True
        return new < old
    return False


def diff_specs(before: PersonaSpec, after: PersonaSpec) -> List[Dict[str, Any]]:
    left, right = _comparable(before), _comparable(after)
    changes: List[Dict[str, Any]] = []
    for path in sorted(set(left) | set(right)):
        old, new = left.get(path), right.get(path)
        if old == new:
            continue
        change = "added" if old is None else "removed" if new is None else "changed"
        changes.append({"path": path, "change": change,
                        "from": None if old is None else json.loads(old),
                        "to": None if new is None else json.loads(new),
                        "breaking": _breaking(path, old, new)})
    return changes


def normalized_card(card: Dict[str, Any], spec: PersonaSpec) -> Dict[str, Any]:
    data = dict(_data(card))
    data.update({
        "name": spec.name,
        "description": spec.identity.get("description", ""),
        "scenario": spec.identity.get("scenario", ""),
        "personality": spec.traits.get("personality", ""),
        "system_prompt": spec.voice.get("system_prompt", ""),
        "style": spec.voice.get("style", ""),
        "post_history_instructions": spec.voice.get("post_history_instructions", ""),
        "verbal_tics": list(spec.voice.get("verbal_tics", [])),
        "boundaries": dict(spec.boundaries), "relationships": dict(spec.relationships),
        "canon": list(spec.canon), "greeting": spec.greeting,
    })
    return {"spec": {"data": data}}


def import_card(path: str, out_dir: str) -> Tuple[List[Dict[str, str]], Optional[str]]:
    card = load_card(path)
    findings = lint_card(card)
    if exit_code(findings):
        return findings, None
    spec = PersonaSpec.from_card(card)
    slug = _SLUG.sub("-", spec.name.lower()).strip("-") or "character"
    target = os.path.join(out_dir, f"{slug}.json")
    os.makedirs(out_dir, exist_ok=True)
    payload = json.dumps(normalized_card(card, spec), indent=2, sort_keys=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(payload + "\n")
    return findings, target
