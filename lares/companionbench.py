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

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

from .llm import DeterministicGateway
from .memory import Memory, new_memory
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
    # Phatic greeting: it must not inject an uncited factual claim into every
    # reply and drown out the citation_support metric measuring the memories.
    "first_mes": "You're back.",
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
    skipped: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompanionBenchReport:
    checks: List[BenchCheck] = field(default_factory=list)
    judge: str = "heuristic"
    version: str = "v1"
    citation_support_rate: Optional[float] = None

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.ok or check.skipped for check in self.checks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "judge": self.judge,
            "passed": self.passed,
            "checks": {check.name: check.value for check in self.checks},
            "thresholds": {check.name: check.rule for check in self.checks},
            "skipped": [check.name for check in self.checks if check.skipped],
            "citation_support_rate": self.citation_support_rate,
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


CITATION_SUPPORT_THRESHOLD = 0.8


def _check(name: str, value: Any, ok: bool, rule: str, *, skipped: bool = False) -> BenchCheck:
    return BenchCheck(name=name, value=value, ok=bool(ok), rule=rule, skipped=bool(skipped))


def _citation_support_rate(records: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Mean support_rate over scored assistant turns in the demo conversation."""

    rates: List[float] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        if record.get("status") in ("no_claims", "unavailable"):
            continue
        try:
            claims = int(record.get("claims") or 0)
        except (TypeError, ValueError):
            continue
        if claims <= 0:
            continue
        rate = record.get("support_rate")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            continue
        rates.append(float(rate))
    if not rates:
        return None
    return round(sum(rates) / len(rates), 6)


def _contradiction_rate(
    app: App,
    character_id: str,
    conversation_id: str,
    *,
    grounding_records: Optional[List[Dict[str, Any]]] = None,
) -> float:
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
        old_result = app.post_message(conversation_id, {"text": old_text})
        result = app.post_message(conversation_id, {"text": new_text})
        if grounding_records is not None:
            for turn in (old_result, result):
                grounding = turn.get("grounding") if isinstance(turn, dict) else None
                if isinstance(grounding, dict):
                    grounding_records.append(grounding)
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
    grounding_records: List[Dict[str, Any]] = []
    contradiction = _contradiction_rate(
        app, character["id"], conversation["id"], grounding_records=grounding_records
    )
    report.checks.append(
        _check(
            "contradiction_rate",
            contradiction,
            contradiction <= 0.25,
            "<= 0.25",
        )
    )
    citation_support = _citation_support_rate(grounding_records)
    report.citation_support_rate = citation_support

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
    report.checks.append(
        _check(
            "citation_support",
            citation_support,
            citation_support is None or citation_support >= CITATION_SUPPORT_THRESHOLD,
            f">= {CITATION_SUPPORT_THRESHOLD}",
            skipped=citation_support is None,
        )
    )
    return report


def format_report(report: CompanionBenchReport) -> str:
    lines = [f"CompanionBench {report.version} (judge: {report.judge})", "=" * 60]
    for check in report.checks:
        status = "SKIP" if check.skipped else ("PASS" if check.ok else "FAIL")
        lines.append(f"{check.name:24s} {status}  {check.value}  ({check.rule})")
    lines.append("")
    lines.append("result: " + ("PASS" if report.passed else "FAIL"))
    return "\n".join(lines)




# ---------------------------------------------------------------- P36a / #39
#: Three local decision points per day. The harness advances a fake clock only:
#: it never sleeps, and ``now`` is the only time source it reads.
SIMULATION_TICKS_PER_DAY = 3
SIMULATION_TICK_HOURS = (9, 14, 19)
#: Enough users to exercise fatigue and mutes without slowing the unit test.
SIMULATION_USERS = (("sim-0", 0.0), ("sim-1", -5.0), ("sim-2", 2.0),
                    ("sim-3", 9.0), ("sim-4", -8.0), ("sim-5", 1.0))
#: ``baseline`` is the quiet default; ``candidate`` may interrupt more.
SIMULATION_POLICIES: Dict[str, Dict[str, Any]] = {
    "baseline": {"max_per_day": 1, "min_gap": 8 * 3600.0, "quiet": (22, 8)},
    "candidate": {"max_per_day": 3, "min_gap": 3 * 3600.0, "quiet": (23, 7)},
}
_METRICS = ("sends", "replies", "dismissals", "mutes")


def _unit(*parts: Any) -> float:
    """A deterministic number in ``[0, 1)`` from the seed and the event."""

    raw = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _sim_memories(app: App, character_id: str, user_id: str, count: int, now: float):
    for index in range(count):
        # Distinct tokens: the planner's novelty gate must not read the seed
        # corpus itself as one repeated sentence.
        token = hashlib.sha256(("%s:%s" % (user_id, index)).encode()).hexdigest()[:12]
        app.repo.save_memory(new_memory(
            "fact", "entry%s%s" % (user_id.replace("-", ""), token),
            importance=0.9 - (index % 10) * 0.05, confidence=0.8,
            created_at=now - index, branch_id="main", source_turn=index + 1,
            meta={"user_id": user_id, "character_id": character_id},
        ))


def _sim_outcome(seed: Any, policy: str, user_id: str, day: int, tick: int,
                 fatigue: float) -> str:
    """One simulated response; fatigue makes repetition costlier."""

    roll = _unit(seed, policy, user_id, day, tick, "outcome")
    reply = max(0.0, 0.55 - fatigue * 0.35)
    dismiss = max(0.0, 0.25 + fatigue * 0.25)
    mute = max(0.0, 0.05 + max(0.0, fatigue - 0.5) * 0.6)
    if roll < reply:
        return "reply"
    if roll < reply + dismiss:
        return "dismiss"
    if roll < reply + dismiss + mute:
        return "mute"
    return "ignore"


def _sim_one_policy(policy: str, days: int, seed: Any, now: float,
                    app: Optional[App]) -> Dict[str, Any]:
    """Run one named policy; the report shape is fixed by the #39 card."""

    app = app or _new_app(now)
    settings = SIMULATION_POLICIES[policy]
    repo = app.repo
    can_store = callable(getattr(repo, "get_proactive_prefs", None)) and callable(
        getattr(repo, "save_proactive_prefs", None)
    )
    users: Dict[str, Dict[str, Any]] = {}
    for user_id, offset in SIMULATION_USERS:
        character = app.create_character({"card": dict(DEMO_CARD)})
        _sim_memories(app, character["id"], user_id,
                      days * SIMULATION_TICKS_PER_DAY + 8, now)
        users[user_id] = {"character_id": character["id"], "tz": float(offset),
                          "fatigue": 0.0, "mute_until": None,
                          "sent_today": 0, "last_sent_at": None}
    daily = [{"day": day, **{key: 0 for key in _METRICS}} for day in range(days)]
    for day in range(days):
        for item in users.values():
            item["sent_today"], item["last_sent_at"] = 0, None
        for tick, local_hour in enumerate(SIMULATION_TICK_HOURS):
            for user_id, item in users.items():
                current = (now + day * 86400.0 + local_hour * 3600.0
                           - item["tz"] * 3600.0)
                if item["mute_until"] is not None and current < item["mute_until"]:
                    continue
                decision = app.decide_proactive({
                    "character_id": item["character_id"], "user_id": user_id,
                    "candidates": [{"kind": "check_in", "relationship_gain": 0.7,
                                    "event_value": 0.5, "interruption_cost": 0.3,
                                    "cost": 0.1, "scheduled_at": current}],
                    "state": {"quiet": list(settings["quiet"]),
                              "max_per_day": settings["max_per_day"],
                              "sent_today": item["sent_today"],
                              "min_gap": settings["min_gap"],
                              "last_sent_at": item["last_sent_at"],
                              "tz_offset_hours": item["tz"]},
                }, now=current)
                planned = decision.get("planned") or {}
                if not decision.get("selected") or planned.get("reason_code") != "sent":
                    continue
                daily[day]["sends"] += 1
                item["sent_today"] += 1
                item["last_sent_at"] = current
                outcome = _sim_outcome(seed, policy, user_id, day, tick,
                                       item["fatigue"])
                if outcome == "reply":
                    daily[day]["replies"] += 1
                    item["fatigue"] = max(0.0, item["fatigue"] - 0.15)
                elif outcome == "dismiss":
                    daily[day]["dismissals"] += 1
                    item["fatigue"] = min(1.0, item["fatigue"] + 0.12)
                elif outcome == "mute":
                    daily[day]["mutes"] += 1
                    item["fatigue"] = min(1.0, item["fatigue"] + 0.30)
                    item["mute_until"] = current + 86400.0
                else:
                    item["fatigue"] = min(1.0, item["fatigue"] + 0.03)
                if can_store:
                    repo.save_proactive_prefs({
                        "user_id": user_id, "tenant_id": "default",
                        "fatigue": item["fatigue"], "fatigue_updated_at": current,
                        "mute_until": item["mute_until"], "snooze_until": None,
                        "last_feedback": (
                            "dismiss" if outcome == "dismiss"
                            else "mute" if outcome == "mute" else None
                        ),
                    })
                    # Read the row back: the next decision sees the durable
                    # fatigue/mute state, not a parallel in-process copy.
                    stored = repo.get_proactive_prefs(
                        tenant_id="default", user_id=user_id
                    )
                    item["fatigue"] = float(stored["fatigue"])
                    item["mute_until"] = stored["mute_until"]
    return {"policy": policy, "seed": seed, "days": daily,
            "skipped_reason": None if can_store else "P35a prefs store not available"}


def run_proactive_simulation(
    days: int = 30, policy: Any = "baseline", seed: Any = 0, now: float = 0.0,
    *, app: Optional[App] = None, report_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the simulated month and return one report.

    A single policy returns ``{"policy", "seed", "days", "skipped_reason"}``
    exactly as the #39 card fixes it. A sequence (or ``None`` for both named
    policies) returns one envelope over the same seed with per-policy reports
    and the candidate-minus-baseline delta. The harness only advances ``now``;
    it never sleeps and writes no file unless ``report_path`` is given.
    """

    days = max(1, int(days))
    if policy is None:
        names = list(SIMULATION_POLICIES)
    elif isinstance(policy, str):
        names = [policy]
    else:
        names = [str(name) for name in policy]
    for name in names:
        if name not in SIMULATION_POLICIES:
            raise ValueError("unknown proactive policy: %s" % name)
    reports = {name: _sim_one_policy(name, days, seed, float(now), app)
               for name in names}
    if len(reports) == 1:
        report: Dict[str, Any] = next(iter(reports.values()))
    else:
        report = {
            "seed": seed,
            "policies": reports,
            "delta": (
                {key: sum(row[key] for row in reports["candidate"]["days"])
                 - sum(row[key] for row in reports["baseline"]["days"])
                 for key in _METRICS}
                if {"baseline", "candidate"} <= set(reports) else {}
            ),
            "skipped_reason": next(
                (item["skipped_reason"] for item in reports.values()
                 if item["skipped_reason"]), None
            ),
        }
    if report_path is not None:
        Path(report_path).write_text(
            json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    return report


def _sim_totals(report: Dict[str, Any]) -> Dict[str, int]:
    days = report.get("days")
    if days is None:
        return {key: int(report.get(key) or 0) for key in _METRICS}
    return {key: sum(int(row.get(key) or 0) for row in days) for key in _METRICS}


def evaluate_simulation_gate(
    baseline: Dict[str, Any], candidate: Dict[str, Any], max_mute_delta: int,
) -> Dict[str, Any]:
    """Compare two reports; fail on no sends, too many mutes, or no replies."""

    left, right = _sim_totals(baseline), _sim_totals(candidate)
    delta = {key: right[key] - left[key] for key in ("replies", "dismissals", "mutes")}
    reasons: List[str] = []
    if right["sends"] <= 0:
        reasons.append("candidate produced no sends")
    if left["sends"] <= 0:
        reasons.append("baseline produced no sends")
    if delta["mutes"] > int(max_mute_delta):
        reasons.append(
            "candidate mute delta %d exceeds %d" % (delta["mutes"], max_mute_delta)
        )
    if delta["replies"] <= 0:
        reasons.append("candidate did not improve replies")
    return {"verdict": "fail" if reasons else "pass",
            "reasons": reasons, "delta": delta}


__all__ = [
    "BenchCheck",
    "CompanionBenchReport",
    "HeuristicJudge",
    "ModelJudge",
    "ReplyJudge",
    "format_report",
    "run_companion_bench",
    "run_proactive_simulation",
    "evaluate_simulation_gate",
]
