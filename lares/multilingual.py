"""Multilingual CompanionBench: EN/ZH/JA/KO memory and persona checks.

Offline and deterministic: memory cases seed known statements and assert the
retrieved top-1 equals the expected sentence after CJK-safe normalisation (a
whole-sentence test, so a negation never aliases its positive core).
"""

from __future__ import annotations

import json
import unicodedata
from importlib import resources
from typing import Any, Callable, Dict, List, Optional, Tuple

from .companionbench import DEMO_CARD, NOW
from .llm import DeterministicGateway
from .memory import Memory
from .persona import PersonaSpec, score_reply
from .repository import InMemoryRepository
from .service import App

CASES_NAME = "multilingual_cases.json"
LANGUAGES = ("en", "zh", "ja", "ko")
THRESHOLD = 1.0
_PUNCTUATION = "。．，、！？!?.,;；:：…「」『』()（）[]【】\"'“”‘’"


def normalize(text: str) -> str:
    """CJK-safe normalisation: NFKC, casefold, drop punctuation and whitespace."""

    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if ch not in _PUNCTUATION and not ch.isspace())


def _new_app() -> App:
    return App(repository=InMemoryRepository(), gateway=DeterministicGateway(), clock=lambda: NOW)


def load_cases(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load and validate the multilingual fixture registry."""

    if path is None:
        text = resources.files("lares").joinpath(CASES_NAME).read_text(encoding="utf-8")
        cases = json.loads(text)
    else:
        with open(path, "r", encoding="utf-8") as handle:
            cases = json.load(handle)
    if not isinstance(cases, list) or not cases:
        raise ValueError("multilingual registry must be a non-empty list")
    for case in cases:
        for field in ("id", "language", "kind"):
            if field not in case:
                raise ValueError("multilingual case %r misses %r" % (case.get("id"), field))
        if case["language"] not in LANGUAGES:
            raise ValueError("unknown language %r" % case["language"])
        if case["kind"] == "memory":
            fields = ("memories", "query", "expect")
            if not isinstance(case.get("memories"), list) or not case["memories"]:
                raise ValueError("memory case %r needs a non-empty memories list" % case.get("id"))
        elif case["kind"] == "persona":
            fields = ("in_character", "ooc")
        else:
            raise ValueError("unknown case kind %r" % case["kind"])
        missing = [field for field in fields if field not in case]
        if missing:
            raise ValueError(
                "multilingual case %r misses field(s) %s"
                % (case.get("id"), ", ".join(missing))
            )
    return cases


def _seed(app: App, character_id: str, texts: List[str]) -> None:
    meta = {"character_id": character_id, "user_id": "keeper"}
    for index, text in enumerate(texts):
        app.repo.save_memory(
            Memory(id="mem_%d" % index, kind="preference", text=text,
                   importance=0.7, created_at=NOW, meta=meta)
        )


def _probe_memory(case: Dict[str, Any]) -> Tuple[bool, str]:
    app = _new_app()
    character = app.create_character({"card": dict(DEMO_CARD)})
    _seed(app, character["id"], [str(text) for text in case["memories"]])
    used = app._retrieve_memories(character["id"], "main", case["query"], NOW)
    if not used:
        return False, "no memory retrieved for %r" % case["query"]
    if normalize(used[0].text) != normalize(case["expect"]):
        return False, "top-1 %r is not the expected sentence %r" % (used[0].text, case["expect"])
    return True, ""


def _probe_persona(case: Dict[str, Any]) -> Tuple[bool, str]:
    spec = PersonaSpec.from_card(dict(DEMO_CARD))
    in_character = score_reply(spec, case["in_character"])
    ooc = score_reply(spec, case["ooc"])
    if not in_character["pass"]:
        return False, "in-character reply rejected: %s" % in_character["reasons"]
    if ooc["pass"]:
        return False, "OOC reply accepted: %r" % case["ooc"]
    return True, ""


PROBES: Dict[str, Callable[[Dict[str, Any]], Tuple[bool, str]]] = {
    "memory": _probe_memory, "persona": _probe_persona}


def run_multilingual_suite(
    cases: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the registry per language; a language passes at the fixed threshold."""

    cases = load_cases() if cases is None else cases
    languages: Dict[str, Any] = {}
    for language in LANGUAGES:
        rows = []
        for case in [case for case in cases if case["language"] == language]:
            passed, reason = PROBES[case["kind"]](case)
            rows.append(
                {"id": case["id"], "kind": case["kind"], "passed": passed, "reason": reason}
            )
        memory = [row for row in rows if row["kind"] == "memory"]
        persona = [row for row in rows if row["kind"] == "persona"]
        recall = sum(row["passed"] for row in memory) / len(memory) if memory else 0.0
        persona_pass = sum(row["passed"] for row in persona) / len(persona) if persona else 0.0
        languages[language] = {
            "passed": recall >= THRESHOLD and persona_pass >= THRESHOLD and bool(memory and persona),
            "memory_recall": recall, "persona_pass": persona_pass, "checks": rows,
        }
    return {
        "suite": "multilingual",
        "threshold": THRESHOLD,
        "passed": all(item["passed"] for item in languages.values()),
        "languages": languages,
    }


def format_multilingual(report: Dict[str, Any]) -> str:
    lines = ["Multilingual suite (threshold %.1f)" % report["threshold"], "=" * 60]
    for language in LANGUAGES:
        item = report["languages"][language]
        lines.append("%-3s memory_recall %.2f  persona_pass %.2f  %s" % (
            language, item["memory_recall"], item["persona_pass"],
            "PASS" if item["passed"] else "FAIL"))
        for row in item["checks"]:
            if not row["passed"]:
                lines.append("  FAIL %s (%s)  reason=%s" % (row["id"], row["kind"], row["reason"]))
    failed = [language for language in LANGUAGES if not report["languages"][language]["passed"]]
    lines.append("%d languages, %d failed" % (len(LANGUAGES), len(failed)))
    return "\n".join(lines)
