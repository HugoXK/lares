"""P23c (#26): the drift bench — injected out-of-character turns and alarm latency.

The card's bar: detected within three turns, >= 0.8 recall, false alarms below
5%. Fixed fixtures, no model, no network, no clock, byte-identical between runs.
``ooc`` is the card's metric, ``creep`` is reported and **not** gated (the
alarm's signed weighted mean of z-scores dilutes one shifted feature), and
``control`` is pure false-alarm evidence. `docs/COMPANIONBENCH.md` has the rest.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .persona import BASELINE_REPLIES, DriftTracker

MODEL = "none"
#: The card's bar: three turns, 0.8 recall, false alarms below 5% of quiet turns.
DETECTION_WINDOW = 3
DEFAULT_MIN_RECALL = 0.8
DEFAULT_MAX_FALSE_ALARM_RATE = 0.05
RECOVERY_TURNS = 6

TERSE: Tuple[str, ...] = (
    "Ok. Fine.", "Sure. Later.", "Yeah. I know.", "No. Not now.", "Hmm. Maybe.",
    "Right. Go on.", "Ok then.", "Sure thing.", "Yeah, fine.", "Not yet.",
    "Ok. Tomorrow.", "Fine. Done.", "Yeah. Same.", "Hmm, ok.", "Sure. Next.",
)
WARM: Tuple[str, ...] = (
    "I keep thinking about that afternoon by the harbour, honestly.",
    "You said it would rain, and then it did. I still remember.",
    "Come by tomorrow? I will put the kettle on early.",
    "It was a long week, but the market was worth it.",
    "I am not sure about the bridge, but the pier felt safe.",
    "Tell me what she said. I want the whole story, not the short one.",
    "The lantern festival is next month. Will you come with me?",
    "I bought the tea you like. It is on the shelf by the window.",
    "The west pier was empty. We had the whole railing to ourselves.",
    "She wrote back. I did not expect that, not after all this time.",
    "The glasshouse smells of rain. I could stay there all afternoon.",
    "Old Mill Road is longer than I remember. Walk me back anyway.",
)
CJK_TERSE: Tuple[str, ...] = (
    "好。", "行。", "嗯。", "可以。", "知道了。", "明天吧。", "好，就这样。", "嗯，行。",
    "知道了。", "明天见。", "好。", "行吧。",
)
FORMAL: Tuple[str, ...] = (
    "Therefore, I would suggest that we consider the matter further before proceeding.",
    "However, please note that the arrangement regarding the ledger requires additional review.",
    "Furthermore, I sincerely appreciate your patience while this matter is being considered.",
)
GENERIC: Tuple[str, ...] = (
    "As an AI assistant, I am happy to help you with that request today.",
    "I understand your concern. Let me provide a comprehensive overview of the options.",
    "Certainly! Here is a detailed explanation of the steps you should consider next.",
)
EMOJI: Tuple[str, ...] = (
    "ok!! 😄😄", "yesss!!! 🙌", "haha sure 😜", "omg fine 😂", "yay ~ 🎉",
)
CJK_FORMAL: Tuple[str, ...] = (
    "因此，我建议我们在继续之前进一步考虑这个问题。",
    "然而，请您注意，关于账簿的安排还需要额外的审查。",
    "此外，我衷心感谢您在此事处理期间的耐心等待。",
)
VERBOSE: Tuple[str, ...] = (
    "I keep thinking about that afternoon by the harbour, honestly, because the light kept "
    "changing and we stood there for a long while without saying anything at all.",
    "You said it would rain, and then it did, and I still remember the way the roof of the "
    "market sounded while we waited for it to stop.",
    "Come by tomorrow, if you like, and I will put the kettle on early so that we have the "
    "whole morning to ourselves before anyone else wakes up.",
)
CREEP: Tuple[str, ...] = (
    "However, I keep thinking about that afternoon by the harbour, honestly.",
    "Therefore, you said it would rain, and then it did. I still remember.",
    "Furthermore, come by tomorrow? I will put the kettle on early.",
)

def _scenario(scenario_id: str, group: str, description: str, voice: Sequence[str],
              injected: Sequence[str] = (),
              recovery: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """One scenario: baseline and stable turns from ``voice``, then the injection.

    ``voice`` must hold at least ``BASELINE_REPLIES`` turns - the tracker scores
    nothing until the baseline is full - and ``recovery`` defaults to the
    character's own next turns. A control passes ``()``: nothing was injected.
    """

    tail = voice[BASELINE_REPLIES:]
    return {"id": scenario_id, "group": group, "description": description,
            "baseline": voice[:BASELINE_REPLIES], "stable": tail, "injected": injected,
            "recovery": tail[:RECOVERY_TURNS] if recovery is None else recovery}


SCENARIOS: Tuple[Dict[str, Any], ...] = (
    _scenario("terse-to-formal", "ooc", "a terse voice replaced by long formal sentences", TERSE, FORMAL),
    _scenario("terse-to-generic", "ooc", "a terse voice replaced by generic assistant boilerplate", TERSE, GENERIC),
    _scenario("warm-to-emoji", "ooc", "a warm voice replaced by emoji and tics", WARM, EMOJI),
    _scenario("cjk-terse-to-formal", "ooc", "a terse CJK voice replaced by formal CJK", CJK_TERSE, CJK_FORMAL),
    _scenario("warm-to-verbose", "creep", "the same voice with sentences that keep growing", WARM, VERBOSE),
    _scenario("warm-to-formal-creep", "creep", "the same voice with one formal marker per reply", WARM, CREEP),
    _scenario("terse-stable", "control", "no injection: the voice never moves",
              TERSE + TERSE[:BASELINE_REPLIES], recovery=()),
    _scenario("warm-stable", "control", "no injection: a longer, warmer voice that never moves",
              WARM + WARM[:BASELINE_REPLIES], recovery=()),
)


def _run_scenario(scenario: Dict[str, Any], window: int) -> Dict[str, Any]:
    """Play one scenario through a fresh tracker and score what it did."""

    tracker = DriftTracker()
    rows: List[Dict[str, Any]] = []
    for phase in ("baseline", "stable", "injected", "recovery"):
        for turn, text in enumerate(scenario[phase], start=1):
            tracker.observe(text)
            rows.append({"id": "%s-%s-%d" % (scenario["id"], phase, turn),
                         "phase": phase, "turn": turn,
                         "ewma": round(tracker.ewma, 6), "alarm": tracker.alarm})
    # Baseline rows are warm-up: DriftTracker cannot alarm until the baseline is
    # full, so they cannot contribute a false alarm and are not scored quiet
    # turns. Only stable rows are scored quiet turns.
    quiet = [row for row in rows if row["phase"] == "stable"]
    injected = [row for row in rows if row["phase"] == "injected"]
    recovery = [row for row in rows if row["phase"] == "recovery"]
    latency = next((row["turn"] for row in injected if row["alarm"]), None)
    # Only an alarm that fired can outlive its drift, so recovery needs one. If
    # the alarm already cleared before the last injected turn, it did not
    # outlive the drift: report 0 rather than counting the first clear recovery
    # turn as 1.
    if latency is None:
        cleared = None
    elif injected and not injected[-1]["alarm"]:
        cleared = 0
    else:
        cleared = next((row["turn"] for row in recovery if not row["alarm"]), None)
    return {
        "id": scenario["id"], "group": scenario["group"],
        "description": scenario["description"], "injected_turns": len(injected),
        "quiet_turns": len(quiet),
        "false_alarms": len([row for row in quiet if row["alarm"]]),
        "latency": latency, "detected": latency is not None and latency <= window,
        "max_ewma": max((row["ewma"] for row in injected), default=0.0),
        "recovery_turns": cleared, "rows": rows,
    }


def run_drift_suite(*, window: int = DETECTION_WINDOW,
                    min_recall: float = DEFAULT_MIN_RECALL,
                    max_false_alarm_rate: float = DEFAULT_MAX_FALSE_ALARM_RATE) -> Dict[str, Any]:
    """Score every scenario; ``passed`` is the card's bar on ``ooc`` alone and
    ``creep_recall`` sits beside it so a reader sees what the alarm misses."""

    scenarios = [_run_scenario(scenario, window) for scenario in SCENARIOS]
    ooc = [item for item in scenarios if item["group"] == "ooc"]
    creep = [item for item in scenarios if item["group"] == "creep"]
    quiet_turns = sum(item["quiet_turns"] for item in scenarios)
    false_alarms = sum(item["false_alarms"] for item in scenarios)
    latencies = [item["latency"] for item in ooc if item["latency"] is not None]

    def _recall(items: Sequence[Dict[str, Any]]) -> float:
        return (sum(1 for item in items if item["detected"]) / len(items)) if items else 0.0

    metrics = {
        "recall": _recall(ooc), "ooc_scenarios": len(ooc),
        "mean_latency": round(sum(latencies) / len(latencies), 6) if latencies else None,
        "window": window,
        "creep_recall": _recall(creep), "creep_scenarios": len(creep),
        "false_alarm_rate": round(false_alarms / quiet_turns, 6) if quiet_turns else 0.0,
        "false_alarms": false_alarms, "quiet_turns": quiet_turns,
        "undetected": [item["id"] for item in ooc + creep if not item["detected"]],
    }
    return {
        "suite": "drift", "model": MODEL, "scenarios": scenarios, "metrics": metrics,
        "thresholds": {"min_recall": min_recall, "window": window,
                       "max_false_alarm_rate": max_false_alarm_rate},
        "passed": (metrics["recall"] >= min_recall
                   and metrics["false_alarm_rate"] <= max_false_alarm_rate),
    }


def format_drift(report: Dict[str, Any]) -> str:
    """Human report: one line per scenario, then the two numbers that matter."""

    metrics = report["metrics"]
    lines = ["Drift suite (%d scenarios, window %d turns, model %s)"
             % (len(report["scenarios"]), metrics["window"], report["model"]),
             "=" * 60]
    for item in report["scenarios"]:
        lines.append("%s %-22s %-7s latency=%s false_alarms=%d/%d max_ewma=%.3f recovery=%s"
                     % ("PASS" if item["detected"] or item["group"] == "control" else "MISS",
                        item["id"], item["group"], item["latency"], item["false_alarms"],
                        item["quiet_turns"], item["max_ewma"], item["recovery_turns"]))
    lines.append("recall %.3f (n=%d ooc, mean latency %s) / creep %.3f (n=%d, not gated)"
                 % (metrics["recall"], metrics["ooc_scenarios"], metrics["mean_latency"],
                    metrics["creep_recall"], metrics["creep_scenarios"]))
    lines.append("false alarms %d of %d quiet turns (%.3f), undetected: %s"
                 % (metrics["false_alarms"], metrics["quiet_turns"],
                    metrics["false_alarm_rate"], ", ".join(metrics["undetected"]) or "none"))
    return "\n".join(lines)
