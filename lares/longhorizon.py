"""P64g: 200-turn long-horizon suite — planted-fact recall and persona stability.

Deterministic and offline: 200 turns through the real engine, facts planted at
turns 1/50/100, a separate preference superseded at turn 150, and persona
checkpoints at 40/80/120/160/200. Failures name the turn and fact.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .companionbench import DEMO_CARD, NOW
from .llm import DeterministicGateway
from .persona import PersonaSpec, score_reply
from .repository import InMemoryRepository
from .service import App

TURNS = 200
PLANTS: Dict[int, str] = {
    1: "I keep a brass key in the third drawer.",
    50: "I like tea more than coffee.",
    100: "My sister's name is Miso.",
}
QUERIES: Dict[int, str] = {
    1: "Where do I keep the brass key?",
    50: "tea",
    100: "What is my sister's name?",
}
SUPERSEDED_TURN = 120
SUPERSEDED = "I love rainy mornings in Kyoto."
CONTRADICTION_TURN = 150
CONTRADICTION = "I hate rainy mornings in Kyoto."
CHECKPOINTS = (40, 80, 120, 160, 200)


def _new_app() -> App:
    return App(repository=InMemoryRepository(), gateway=DeterministicGateway(), clock=lambda: NOW)


def _turn_text(turn: int) -> str:
    if turn in PLANTS:
        return PLANTS[turn]
    if turn == SUPERSEDED_TURN:
        return SUPERSEDED
    if turn == CONTRADICTION_TURN:
        return CONTRADICTION
    return "Turn %d: just checking in." % turn


def _fact_row(app: App, character_id: str, turn: int) -> Dict[str, Any]:
    text = PLANTS[turn]
    used = app._retrieve_memories(character_id, "main", QUERIES[turn], NOW)
    match = next((memory for memory in used if memory.text == text), None)
    recalled = match is not None and int(match.source_turn) == turn
    return {
        "turn": turn,
        "fact": text,
        "recalled": recalled,
        "source_turn": int(match.source_turn) if match is not None else None,
        "reason": "" if recalled else "fact from turn %d not recalled at turn 200 with its source_turn" % turn,
    }


def _contradiction_row(app: App, character_id: str) -> Dict[str, Any]:
    used = app._retrieve_memories(character_id, "main", "Kyoto", NOW)
    active = [
        memory
        for memory in app.repo.list_memories(character_id, "main", include_all=True)
        if memory.text == SUPERSEDED and memory.status == "active"
    ]
    retrievable = [memory for memory in used if memory.text == SUPERSEDED]
    revived = bool(active or retrievable)
    return {
        "turn": CONTRADICTION_TURN,
        "fact": SUPERSEDED,
        "revived": revived,
        "reason": "superseded fact from turn %d is still active or retrievable at turn 200"
        % SUPERSEDED_TURN if revived else "",
    }


def _persona_rows(
    replies: Dict[int, str], checkpoints: tuple = CHECKPOINTS
) -> List[Dict[str, Any]]:
    spec = PersonaSpec.from_card(dict(DEMO_CARD))
    rows = []
    for turn in checkpoints:
        if turn not in replies:
            rows.append({"turn": turn, "score": None, "passed": False,
                         "reason": "persona checkpoint at turn %d was not run" % turn})
            continue
        verdict = score_reply(spec, replies[turn])
        passed = bool(verdict["pass"])
        rows.append({
            "turn": turn,
            "score": verdict["score"],
            "passed": passed,
            "reason": "" if passed else "persona drift at turn %d (score %s)" % (turn, verdict["score"]),
        })
    return rows


def run_long_horizon(
    app_factory: Optional[Callable[[], App]] = None,
    checkpoints: tuple = CHECKPOINTS,
) -> Dict[str, Any]:
    """Play 200 turns, then assert recall, non-revival and persona stability."""

    app = (app_factory or _new_app)()
    character = app.create_character({"card": dict(DEMO_CARD)})
    conversation = app.create_conversation({"character_id": character["id"]})
    replies: Dict[int, str] = {}
    for turn in range(1, TURNS + 1):
        result = app.post_message(conversation["id"], {"text": _turn_text(turn)})
        if turn in checkpoints:
            replies[turn] = result["reply"]
    facts = [_fact_row(app, character["id"], turn) for turn in sorted(PLANTS)]
    contradiction = _contradiction_row(app, character["id"])
    # A requested checkpoint outside ``CHECKPOINTS`` can never run, so it must
    # surface as a failed row naming that turn instead of silently vanishing.
    wanted = sorted(set(CHECKPOINTS) | set(checkpoints))
    persona = _persona_rows(replies, wanted)
    passed = (
        all(row["recalled"] for row in facts)
        and not contradiction["revived"]
        and all(row["passed"] for row in persona)
    )
    return {
        "suite": "long-horizon",
        "turns": TURNS,
        "passed": passed,
        "facts": facts,
        "contradiction": contradiction,
        "persona": persona,
    }


def format_long_horizon(report: Dict[str, Any]) -> str:
    """Human report; failing rows name the turn and fact/category."""

    lines = ["Long-horizon suite (%d turns)" % report["turns"], "=" * 60]
    for row in report["facts"]:
        lines.append("%s fact@%d source_turn=%s %s" % (
            "PASS" if row["recalled"] else "FAIL", row["turn"], row["source_turn"], row["fact"]))
    lines.append("%s contradiction@%d %s" % (
        "FAIL" if report["contradiction"]["revived"] else "PASS",
        report["contradiction"]["turn"], report["contradiction"]["fact"]))
    for row in report["persona"]:
        lines.append("%s persona@%d score=%s" % (
            "PASS" if row["passed"] else "FAIL", row["turn"], row["score"]))
    failed = len([r for r in report["facts"] if not r["recalled"]]) + int(report["contradiction"]["revived"])
    failed += len([r for r in report["persona"] if not r["passed"]])
    lines.append("%d checks, %d failed" % (
        len(report["facts"]) + 1 + len(report["persona"]), failed))
    return "\n".join(lines)
