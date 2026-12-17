"""#27 P24g: an A/B harness for exemplar-augmented voice.

The harness runs the same cases through a prompt-only baseline and an
exemplar-augmented arm and reports style similarity to the target voice, canon
violations, and cost. Nothing here fabricates a measurement: a turn with no
reply raises, a canon-blocked turn is a canon outcome with an unknown style
score, and a turn with no ledger rows reports ``usage_source="unavailable"``
with ``None`` token fields, not a zero. Every run appends one ``voice_ab``
decision record, so ``decision_id`` is ``None`` only when that append failed.
The augmented arm's marginal cost comes from the audited ``voice_exemplars``
decision, not the ledger, whose prompt estimate covers the user turn, memories
and history only.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence

from .auth import current_tenant
from .decision import DECISION_EVENT_TYPE, DecisionRecord, record_decision
from .errors import ApiError
from .observability import new_request_id
from .persona import compile_canon, validate_reply
from .repository import compute_style_vector, style_feature_gaps, style_similarity

ARM_BASELINE, ARM_EXEMPLARS = "baseline", "exemplars"
ARMS = (ARM_BASELINE, ARM_EXEMPLARS)
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "cost_micros")
#: The totals a run reports per arm, and therefore the deltas it reports too.
TOTAL_KEYS = ("style_similarity", "canon_violations", "exemplar_tokens") + USAGE_KEYS


def score_style(reply: str, target: Mapping[str, Any], top: int = 3) -> Dict[str, Any]:
    """Style similarity of one reply to ``target`` plus its worst features."""

    vector = compute_style_vector(reply)
    return {
        "similarity": style_similarity(vector, target),
        "vector": vector,
        "mismatches": style_feature_gaps(vector, target)[: max(0, int(top))],
    }


def canon_violations(reply: str, rules: Any) -> List[Dict[str, str]]:
    """Rule ids and severities ``reply`` violates; evidence text stays out.

    A report travels further than a turn does, so only the rule identity
    crosses this boundary, never the offending span of model output.
    """

    return [] if rules is None else _violation_ids(validate_reply(reply, {}, rules))


def run_voice_ab(
    *,
    character_id: str,
    cases: Sequence[Mapping[str, Any]],
    baseline: Any,
    augmented: Any,
    target_style: Mapping[str, Any],
    canon: Any = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Run every case through both arms; report style, canon and cost deltas.

    Two :class:`lares.app.App` instances over one repository, differing only in
    ``voice_exemplar_characters``; each case opens its own conversation per arm,
    so no arm can read the other's turns or inherit its exemplar selection.
    """

    rows = [dict(case) for case in cases or ()]
    if not rows:
        raise ValueError("an A/B run needs at least one case")
    target = dict(target_style)
    if not target:
        raise ValueError("target_style must be a non-empty style vector")
    rules = compile_canon(canon) if canon is not None else None
    results: List[Dict[str, Any]] = []
    for index, case in enumerate(rows):
        text = str(case.get("text") or "")
        if not text.strip():
            raise ValueError("every A/B case needs a non-empty text")
        entry: Dict[str, Any] = {
            "case_id": str(case.get("id") or f"case_{index:03d}"),
            "scene": str(case.get("scene") or ""),
        }
        for arm, app in ((ARM_BASELINE, baseline), (ARM_EXEMPLARS, augmented)):
            entry[arm] = _run_arm(app, character_id, entry["scene"], text, target, rules)
        results.append(entry)
    report: Dict[str, Any] = {
        "character_id": str(character_id),
        "case_count": len(results),
        "arms": {arm: _totals(results, arm) for arm in ARMS},
        "cases": results,
    }
    report["deltas"] = _deltas(report["arms"])
    report["decision_id"] = _record_run(baseline, character_id, report, now)
    return report


def _violation_ids(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    return [
        {"rule_id": str(item.get("rule_id") or ""), "severity": str(item.get("severity") or "")}
        for item in items
    ]


def _run_arm(
    app: Any, character_id: str, scene: str, text: str, target: Mapping[str, Any], rules: Any
) -> Dict[str, Any]:
    conversation_id = str(app.create_conversation({"character_id": character_id})["id"])
    blocked: List[Mapping[str, Any]] = []
    try:
        reply = str(app.post_message(conversation_id, {"text": text, "scene": scene}).get("reply") or "")
    except ApiError as error:
        # A card that enforces its own canon blocks the very reply the harness
        # came to measure; that block is a canon outcome, not a crash.
        if error.code != "canon_violation":
            raise
        reply, blocked = "", list((error.extra or {}).get("violations") or [])
    if not reply.strip() and not blocked:
        raise RuntimeError(f"no reply for conversation {conversation_id}")
    style = score_style(reply, target) if reply else None
    exemplars = _exemplar_decision(app.repo, conversation_id, character_id)
    opted_in = character_id in tuple(
        getattr(app, "voice_exemplar_characters", ()) or ()
    ) and int(getattr(app, "voice_exemplar_max_tokens", 0) or 0) > 0
    if exemplars is None:
        # The baseline arm is prompt-only by construction and honestly spent 0
        # tokens. An opted-in arm with no decision row is a missing measurement,
        # not a measured zero: report it unknown instead of fabricating 0.
        exemplar_tokens = 0 if not opted_in else None
    else:
        exemplar_tokens = int(exemplars.get("selected_tokens") or 0)
    return {
        "conversation_id": conversation_id,
        "reply": reply,
        "blocked": bool(blocked),
        "style_similarity": None if style is None else style["similarity"],
        "style_mismatches": [] if style is None else style["mismatches"],
        "canon_violations": _violation_ids(blocked) or canon_violations(reply, rules),
        "exemplar_tokens": exemplar_tokens,
        **_conversation_usage(app.repo, conversation_id),
    }


def _exemplar_decision(
    repository: Any, conversation_id: str, character_id: str
) -> Optional[Dict[str, Any]]:
    """Scores of this turn's audited ``voice_exemplars`` decision, if any.

    The scan is scoped by subject in the repository query so later decisions
    cannot push this turn's row out of the window; a missing row is ``None``.
    """

    for event in repository.list_events(
        session_id=conversation_id,
        event_type=DECISION_EVENT_TYPE,
        subject=character_id,
        limit=5000,
    ):
        payload = event.get("payload") or {}
        if payload.get("action") == "voice_exemplars":
            return dict(payload.get("scores") or {})
    return None


def _conversation_usage(repository: Any, conversation_id: str) -> Dict[str, Any]:
    rows = repository.list_usage_records(conversation_id=conversation_id, limit=200)
    if not rows:
        return {"usage_source": "unavailable", "estimated_usage": None, **dict.fromkeys(USAGE_KEYS, None)}
    return {
        "usage_source": "ledger",
        "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in rows),
        "completion_tokens": sum(int(row.get("completion_tokens") or 0) for row in rows),
        "cost_micros": sum(int(row.get("cost_micros") or 0) for row in rows),
        "estimated_usage": any(bool(row.get("estimated")) for row in rows),
    }


def _totals(results: Sequence[Mapping[str, Any]], arm: str) -> Dict[str, Any]:
    rows = [entry[arm] for entry in results]
    totals: Dict[str, Any] = {
        "canon_violations": sum(len(row["canon_violations"]) for row in rows),
    }
    for key in ("style_similarity", "exemplar_tokens") + USAGE_KEYS:
        values = [row[key] for row in rows]
        # One unknown makes the total unknown: a zero where the ledger had nothing would read as a measurement.
        totals[key] = (
            None if any(value is None for value in values)
            else round(sum(values) / len(values), 4) if key == "style_similarity"
            else sum(values)
        )
    return totals


def _deltas(arms: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    deltas: Dict[str, Any] = {}
    for key in TOTAL_KEYS:
        left, right = arms[ARM_BASELINE].get(key), arms[ARM_EXEMPLARS].get(key)
        deltas[key] = None if left is None or right is None else round(right - left, 4)
    return deltas


def _record_run(app: Any, character_id: str, report: Mapping[str, Any], now: Optional[float]) -> Optional[str]:
    deltas = report.get("deltas") or {}
    decision = DecisionRecord.build(
        tenant_id=str(current_tenant() or "default"), actor="system", action="voice_ab",
        subject=str(character_id),
        inputs={"script": "voice_ab", "character_id": str(character_id),
                "case_count": int(report.get("case_count") or 0)},
        policy_version=str(getattr(app, "policy_version", "") or "unknown"),
        model_version=str(getattr(app, "model_version", "") or "unknown"),
        scores={key: float(value) for key, value in deltas.items() if value is not None},
        outcome=_outcome(deltas), trace_id=new_request_id(), created_at=now,
    )
    return record_decision(app.repo, decision)


def _outcome(deltas: Mapping[str, Any]) -> str:
    canon, style = deltas.get("canon_violations"), deltas.get("style_similarity")
    if canon is not None and canon > 0:
        return "canon_regression"
    if canon is not None and canon < 0:
        return "canon_improved"
    if style is None:
        return "measured"
    return "style_improved" if style > 0 else "style_unchanged" if style == 0 else "style_regressed"
