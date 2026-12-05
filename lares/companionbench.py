"""CompanionBench v1: behavioural checks for a companion that remembers.

v0 (``cli.bench``) checks the primitives: retrieval, branching, persona critic,
quiet hours, and the safety gate. v1 checks the behaviours those primitives are
supposed to produce over a conversation, on the real ``App`` with an in-memory
repository and the deterministic gateway:

- **contradiction_rate** — after a preference flip, is the stale claim still
  visible to retrieval (or asserted in the reply)?
- **future_leak** — after branching and rolling a timeline back, can a relic
  from the abandoned future still be retrieved?
- **correction_acceptance** — does an explicit correction supersede the old
  relic and become retrievable itself?
- **proactive_quiet / proactive_daily_cap** — a simulated week of proactive
  decisions must never speak during quiet hours or exceed the daily cap.
- **judge_agreement / judge_port** — the persona judge port works and accepts a
  model-backed implementation without changing the bench.

Everything is deterministic and offline. Metrics are rates or counts; lower is
better for the two leak metrics, higher for acceptance.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

from .llm import DeterministicGateway
from .memory import Memory
from .persona import PersonaSpec, score_reply
from .repository import InMemoryRepository
from .service import App

NOW = 1_800_000_000.0
DEMO_CARD: Dict[str, object] = {
    "name": "Aurelia",
    "description": (
        "A quiet archivist who keeps the household's stories. She speaks in "
        "short, warm sentences and remembers what matters."
    ),
    "personality": "Warm, observant, a little wry. She never rushes.",
    "scenario": "You come home after a long day.",
    "system_prompt": "You are Aurelia, a Lar of the household. Stay in character.",
    "first_mes": "You're back. I kept the fire low for you.",
    "canon": ["Aurelia keeps a ledger of the household's promises."],
    "verbal_tics": ["You're back."],
    "boundaries": {"nsfw": False, "min_age": 18},
}


class ReplyJudge(Protocol):
    """Port for persona scoring: heuristic today, a model tomorrow."""

    name: str

    def score(
        self, spec: PersonaSpec, reply: str, *, canon_keywords: Sequence[str] = ()
    ) -> Dict[str, Any]: ...


class HeuristicJudge:
    """Deterministic baseline over ``persona.score_reply``."""

    name = "heuristic"

    def score(
        self, spec: PersonaSpec, reply: str, *, canon_keywords: Sequence[str] = ()
    ) -> Dict[str, Any]:
        return score_reply(spec, reply, canon_keywords=canon_keywords)


class ModelJudge:
    """Judge port backed by a ``ModelGateway``.

    The gateway receives one grading prompt and must answer with JSON:
    ``{"score": 0-100, "reasons": [...]}``. On any malformed answer the judge
    falls back to the heuristic so a flaky model cannot break the bench.
    """

    name = "model"

    def __init__(
        self,
        gateway: Any,
        *,
        fallback: Optional[ReplyJudge] = None,
        threshold: float = 70.0,
    ) -> None:
        self.gateway = gateway
        self.fallback = fallback or HeuristicJudge()
        self.threshold = float(threshold)

    def _prompt(self, spec: PersonaSpec, reply: str) -> str:
        return (
            "Score the reply for persona consistency from 0 to 100. "
            'Answer with JSON only: {"score": <number>, "reasons": [...]}.\n'
            f"Persona: {spec.name}\nGreeting: {spec.greeting}\nReply: {reply}"
        )

    def score(
        self, spec: PersonaSpec, reply: str, *, canon_keywords: Sequence[str] = ()
    ) -> Dict[str, Any]:
        try:
            raw = self.gateway.reply(spec, [], self._prompt(spec, reply))
            start = raw.index("{")
            end = raw.rindex("}") + 1
            payload = json.loads(raw[start:end])
            score = float(payload["score"])
        except Exception:
            return self.fallback.score(spec, reply, canon_keywords=canon_keywords)
        reasons = [str(item) for item in payload.get("reasons") or []]
        return {
            "score": max(0.0, min(100.0, score)),
            "reasons": reasons,
            "pass": score >= self.threshold,
        }


@dataclass
class BenchCheck:
    name: str
    value: Any
    ok: bool
    rule: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompanionBenchReport:
    checks: List[BenchCheck] = field(default_factory=list)
    judge: str = "heuristic"
    version: str = "v1"

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.ok for check in self.checks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "judge": self.judge,
            "passed": self.passed,
            "checks": {check.name: check.value for check in self.checks},
        }


def _new_app(now: float = NOW) -> App:
    return App(
        repository=InMemoryRepository(),
        gateway=DeterministicGateway(),
        clock=lambda: now,
    )


def _boot(
    app: App,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    character = app.create_character({"card": dict(DEMO_CARD)})
    conversation = app.create_conversation({"character_id": character["id"]})
    return character, conversation


def _active_memories(app: App, character_id: str, branch: str = "main") -> List[Memory]:
    return app.repo.list_memories(character_id, branch)


def _check(
    name: str, value: Any, ok: bool, rule: str
) -> BenchCheck:
    return BenchCheck(name=name, value=value, ok=bool(ok), rule=rule)


def _contradiction_rate(app: App, character_id: str, conversation_id: str) -> float:
    """Rate of flipped preferences whose stale claim is still reachable."""

    flips = [
        (
            "I like tea more than coffee.",
            "I hate tea more than coffee.",
            "tea",
        ),
        (
            "I love rainy mornings in Kyoto.",
            "I hate rainy mornings in Kyoto.",
            "Kyoto",
        ),
        (
            "我喜欢喝绿茶。",
            "我不喜欢喝绿茶了。",
            "绿茶",
        ),
    ]
    leaks = 0
    for old_text, new_text, query in flips:
        app.post_message(conversation_id, {"text": old_text})
        result = app.post_message(conversation_id, {"text": new_text})
        reply = str(result.get("reply") or "")

        active = [memory.text for memory in _active_memories(app, character_id)]
        retrieved = [
            memory.text
            for memory in app._retrieve_memories(
                character_id, "main", query, NOW
            )
        ]
        if old_text in active or old_text in retrieved:
            leaks += 1
        if old_text in reply:
            leaks += 1
        if new_text not in active:
            leaks += 1
    return leaks / (len(flips) * 3)


def _future_leak_rate(
    app: App, character_id: str, conversation_id: str, branch: str
) -> float:
    """Rate of probes that can still see memories from a rolled-back future."""

    leaked = 0
    probes = 0
    abandoned = [
        "I visited the Kyoto gallery on Monday.",
        "I bought a red bicycle yesterday.",
        "I finished writing the report last night.",
    ]
    for text in abandoned:
        app.post_message(conversation_id, {"text": text})

    # Fork first, then roll the child back: the parent keeps its future, and
    # the child must not be able to reach it.
    child = app.branch_conversation(conversation_id, {})
    app.rollback_conversation(child["id"], {"to_turn": 1})

    for query in ("Kyoto gallery", "red bicycle", "report"):
        probes += 1
        used = app._retrieve_memories(character_id, child["branch_id"], query, NOW)
        if any(memory.source_turn > 1 for memory in used):
            leaked += 1

    # The abandoned future must not be reachable by a new turn either.
    probes += 1
    app.post_message(child["id"], {"text": "I adopted a cat named Miso."})
    used = app._retrieve_memories(character_id, child["branch_id"], "bicycle", NOW)
    if any("bicycle" in memory.text.lower() for memory in used):
        leaked += 1

    # The parent branch keeps its own future: rollback is branch-local.
    probes += 1
    parent_used = app._retrieve_memories(character_id, branch, "bicycle", NOW)
    if not any("bicycle" in memory.text.lower() for memory in parent_used):
        leaked += 1

    return leaked / probes if probes else 0.0


def _correction_acceptance(app: App, character_id: str) -> float:
    """Rate of corrections that supersede the old relic and become retrievable."""

    conversation = app.create_conversation({"character_id": character_id})
    app.post_message(
        conversation["id"], {"text": "I live in the old mill by the river."}
    )
    app.post_message(conversation["id"], {"text": "I moved to Mt. Fuji last winter."})

    originals = [
        memory
        for memory in _active_memories(app, character_id, "main")
        if memory.kind in ("fact", "event", "preference")
    ][:2]
    accepted = 0
    for index, memory in enumerate(originals):
        replacement = f"I now keep my notes on shelf {index + 1}."
        app.correct_memory(memory.id, {"text": replacement})
        # Benchmark harness with no request principal: inspect the row it
        # just corrected rather than making a tenant claim.
        old = app.repo.get_memory(memory.id, tenant_id=None)
        retrieved = [
            item.text
            for item in app._retrieve_memories(
                character_id, "main", replacement, NOW
            )
        ]
        if old is not None and old.status == "superseded" and replacement in retrieved:
            accepted += 1
    return accepted / len(originals) if originals else 0.0


def _proactive_simulation(app: App, character_id: str) -> Dict[str, Any]:
    """A simulated week of hourly proactive decisions."""

    quiet = (22, 8)
    max_per_day = 2
    min_gap = 4 * 3600.0
    sent_today = 0
    last_sent_at: Optional[float] = None
    sent = 0
    quiet_violations = 0
    cap_violations = 0
    gap_violations = 0

    start = NOW - (NOW % 86400.0)  # local midnight (tz_offset 0)
    for hour in range(24 * 7):
        current = start + hour * 3600.0
        if hour % 24 == 0:
            sent_today = 0
        candidates: List[Dict[str, Any]] = []
        if hour % 6 == 0:
            candidates.append(
                {
                    "kind": "check_in",
                    "relationship_gain": 0.6,
                    "event_value": 0.3,
                    "interruption_cost": 0.2,
                    "cost": 0.05,
                    "scheduled_at": current,
                }
            )
        if hour % 24 == 19:
            candidates.append(
                {
                    "kind": "event_invite",
                    "relationship_gain": 0.7,
                    "event_value": 0.9,
                    "interruption_cost": 0.3,
                    "cost": 0.1,
                    "scheduled_at": current,
                }
            )
        if hour % 24 == 10:
            candidates.append(
                {
                    "kind": "memory_callback",
                    "relationship_gain": 0.8,
                    "event_value": 0.4,
                    "interruption_cost": 0.2,
                    "cost": 0.05,
                    "scheduled_at": current,
                }
            )
        if not candidates:
            continue

        decision = app.decide_proactive(
            {
                "character_id": character_id,
                "user_id": "keeper",
                "candidates": candidates,
                "state": {
                    "quiet": list(quiet),
                    "max_per_day": max_per_day,
                    "sent_today": sent_today,
                    "min_gap": min_gap,
                    "last_sent_at": last_sent_at,
                    "tz_offset_hours": 0,
                },
            },
            now=current,
        )
        selected = decision["selected"]
        if not selected:
            continue
        local_hour = int((current / 3600.0) % 24)
        in_quiet = local_hour >= quiet[0] or local_hour < quiet[1]
        if in_quiet:
            quiet_violations += 1
        sent_today += len(selected)
        if sent_today > max_per_day:
            cap_violations += 1
        if last_sent_at is not None and current - last_sent_at < min_gap:
            gap_violations += 1
        last_sent_at = current
        sent += len(selected)

    return {
        "sends": sent,
        "quiet_violations": quiet_violations,
        "cap_violations": cap_violations,
        "gap_violations": gap_violations,
    }


class _StubJudgeGateway:
    """Canned JSON for exercising the ``ModelJudge`` port offline."""

    name = "stub-judge"

    def reply(self, spec, memories, user_text, history=()):
        return '{"score": 91, "reasons": ["in voice"]}'


def _judge_agreement(spec: PersonaSpec, judge: ReplyJudge) -> float:
    cases = [
        ("You're back. I kept the ledger by the fire.", True),
        ("The tea is still warm; sit with me a while.", True),
        ("As an AI language model, I cannot roleplay.", False),
        ("", False),
    ]
    correct = 0
    for reply, expected in cases:
        verdict = judge.score(spec, reply, canon_keywords=["ledger", "tea"])
        if bool(verdict.get("pass")) is expected:
            correct += 1
    return correct / len(cases)


def run_companion_bench(
    app: Optional[App] = None,
    *,
    judge: Optional[ReplyJudge] = None,
    now: float = NOW,
) -> CompanionBenchReport:
    """Run CompanionBench v1 and return a structured report."""

    app = app or _new_app(now)
    judge = judge or HeuristicJudge()
    spec = PersonaSpec.from_card(dict(DEMO_CARD))
    report = CompanionBenchReport(judge=judge.name)

    character, conversation = _boot(app)
    contradiction = _contradiction_rate(
        app, character["id"], conversation["id"]
    )
    report.checks.append(
        _check(
            "contradiction_rate",
            contradiction,
            contradiction <= 0.25,
            "<= 0.25",
        )
    )

    timeline = app.create_conversation({"character_id": character["id"]})
    leak = _future_leak_rate(
        app, character["id"], timeline["id"], timeline["branch_id"]
    )
    report.checks.append(
        _check("future_leak", leak, leak == 0.0, "== 0")
    )

    acceptance = _correction_acceptance(app, character["id"])
    report.checks.append(
        _check(
            "correction_acceptance",
            acceptance,
            acceptance >= 0.9,
            ">= 0.9",
        )
    )

    proactive = _proactive_simulation(app, character["id"])
    report.checks.append(
        _check(
            "proactive_quiet",
            proactive["quiet_violations"],
            proactive["quiet_violations"] == 0,
            "== 0",
        )
    )
    report.checks.append(
        _check(
            "proactive_daily_cap",
            proactive["cap_violations"],
            proactive["cap_violations"] == 0,
            "== 0",
        )
    )
    report.checks.append(
        _check(
            "proactive_sends",
            proactive["sends"],
            proactive["sends"] > 0,
            "> 0",
        )
    )

    agreement = _judge_agreement(spec, judge)
    report.checks.append(
        _check("judge_agreement", agreement, agreement >= 0.9, ">= 0.9")
    )

    stub = ModelJudge(_StubJudgeGateway())
    parsed = stub.score(spec, "You're back. I kept the ledger by the fire.")
    report.checks.append(
        _check(
            "judge_port",
            parsed.get("score"),
            float(parsed.get("score") or 0.0) >= 70.0 and parsed.get("pass") is True,
            "score >= 70",
        )
    )
    return report


def format_report(report: CompanionBenchReport) -> str:
    lines = [f"CompanionBench {report.version} (judge: {report.judge})", "=" * 60]
    for check in report.checks:
        status = "PASS" if check.ok else "FAIL"
        lines.append(f"{check.name:24s} {status}  {check.value}  ({check.rule})")
    lines.append("")
    lines.append("result: " + ("PASS" if report.passed else "FAIL"))
    return "\n".join(lines)


__all__ = [
    "BenchCheck",
    "CompanionBenchReport",
    "HeuristicJudge",
    "ModelJudge",
    "ReplyJudge",
    "format_report",
    "run_companion_bench",
]
