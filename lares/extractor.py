"""The extraction port (P08a).

``Extractor`` is the seam between a chat turn and the write pipeline. The
heuristic adapter wraps the deterministic regex baseline and is the only
adapter in this slice; a model-backed adapter implements the same protocol
without touching the service or the repository.

Every candidate carries an evidence object: the source turn id plus the exact
character span in the user message the candidate was read from. Evidence is
what makes a stored relic traceable back to a turn, so the repository can
refuse a memory that claims to come from nowhere.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from .extract import extract_memories_with_spans

EVIDENCE_FIELDS = ("turn", "source_id", "start", "end", "text")


@runtime_checkable
class Extractor(Protocol):
    """Turn text in, evidence-bearing candidates out."""

    name: str

    def extract(
        self,
        text: str,
        *,
        turn: int = 0,
        source_id: Optional[str] = None,
        max_items: int = 5,
    ) -> List[Dict[str, Any]]: ...


class HeuristicExtractor:
    """The deterministic baseline behind the port."""

    name = "heuristic"
    version = "heuristic/1"

    def extract(
        self,
        text: str,
        *,
        turn: int = 0,
        source_id: Optional[str] = None,
        max_items: int = 5,
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        for candidate in extract_memories_with_spans(text, max_items=max_items):
            value = dict(candidate)
            span = value.pop("evidence_span")
            evidence_text = value.pop("evidence_text")
            value["evidence"] = {
                "turn": int(turn),
                "source_id": source_id,
                "start": int(span["start"]),
                "end": int(span["end"]),
                "text": evidence_text,
                "extractor": self.version,
            }
            candidates.append(value)
        return candidates


def evidence_error(evidence: Any) -> Optional[str]:
    """Return why ``evidence`` is unusable, or None when it is well-formed.

    The check is deliberately structural: the repository stores the span but
    cannot re-read the original message, so the invariant it can enforce is
    that the span exists, is ordered, and that its stored text is exactly as
    long as the span claims.
    """

    if not isinstance(evidence, dict):
        return "evidence_missing"
    try:
        turn = int(evidence.get("turn"))
        start = int(evidence.get("start"))
        end = int(evidence.get("end"))
    except (TypeError, ValueError):
        return "evidence_not_numeric"
    if turn < 0:
        return "evidence_bad_turn"
    if start < 0 or end <= start:
        return "evidence_bad_span"
    text = evidence.get("text")
    if not isinstance(text, str) or not text:
        return "evidence_missing_text"
    if end - start != len(text):
        return "evidence_span_mismatch"
    return None
