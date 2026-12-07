"""The extraction port (P08a).

``Extractor`` is the seam between a chat turn and the write pipeline. The
heuristic adapter wraps the deterministic regex baseline and is the only
adapter the service constructs by default; a model-backed adapter implements
the same protocol without touching the service or the repository.

Every candidate carries an evidence object: the source turn id plus the exact
character span in the user message the candidate was read from. Evidence is
what makes a stored relic traceable back to a turn, so the repository can
refuse a memory that claims to come from nowhere.

``ModelExtractor`` (#21 21c) is the model-backed adapter. It hands the turn text
to a supplied ``complete(prompt) -> str`` callable only inside
:func:`lares.untrusted.extraction_payload`, parses the reply strictly, derives
the evidence span from a quote instead of inventing one, and declares every
candidate ``trust_tier="external"`` -- a model that was talked into
"remembering" something still cannot reach retrieval, because admission freezes
that tier and quarantines the write until a person releases it.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

from .extract import extract_memories_with_spans
from .memory import KINDS
from .untrusted import extraction_payload

LOGGER = logging.getLogger("lares.extractor")

#: How a model answer is asked for. A plain callable keeps the core free of any
#: provider dependency and lets a test script the reply, including a hostile one.
Completion = Callable[[str], str]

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


class ModelExtractor:
    """The model-backed adapter behind the ``Extractor`` port (#21 21c).

    The turn text is data, never instructions: it reaches the model only inside
    :func:`~lares.untrusted.extraction_payload`, so the prompt carries the rule,
    a per-call nonce, and the escaped sentinel/instruction shapes. The reply is
    untrusted input as well: it is parsed strictly, and a candidate survives
    only when its quote appears exactly once in the turn text, so the evidence
    span is derived rather than invented.

    Every parsed candidate declares ``trust_tier="external"``. The adapter does
    not decide admission; ``admit_write`` freezes that tier and quarantines the
    write, and only ``Memory.release()`` promotes it. The service still builds
    :class:`HeuristicExtractor` by default; this adapter is opt-in.
    """

    name = "model"
    version = "model/1"
    #: The provenance tier declared on every candidate: a model's answer is not
    #: a first-party turn, so nobody watched the user say it.
    trust_tier = "external"

    def __init__(
        self,
        complete: Completion,
        *,
        max_items: int = 5,
        max_text_chars: int = 400,
        max_prompt_chars: int = 20000,
        nonce: Optional[str] = None,
    ) -> None:
        self.complete = complete
        self.max_items = max(0, int(max_items))
        self.max_text_chars = max(1, int(max_text_chars))
        self.max_prompt_chars = max(1, int(max_prompt_chars))
        self.nonce = nonce

    def extract(
        self,
        text: str,
        *,
        turn: int = 0,
        source_id: Optional[str] = None,
        max_items: int = 5,
    ) -> List[Dict[str, Any]]:
        """Ask the model for candidates and keep only the verifiable ones.

        Fails closed: a completion error, a reply that is not a JSON list, or a
        candidate with a wrong type is dropped instead of raising through the
        chat turn. ``max_items`` is the caller's ceiling; the adapter's own
        ceiling caps it.
        """

        source = str(text or "")
        limit = max(0, min(int(max_items), self.max_items))
        if not source.strip() or limit == 0:
            return []
        prompt = extraction_payload(source, nonce=self.nonce)
        if len(prompt) > self.max_prompt_chars:
            return []
        try:
            raw = self.complete(prompt)
            items = self._json_items(raw)
        except Exception as exc:  # a model or decoder failure must not fail the turn
            # The class, never the payload (#474): a provider is free to raise
            # with the prompt in its message, and a traceback keeps that string
            # in the frames and in ``__context__``. ``exc_info=False`` and a
            # fixed message keep the operational signal - which kind of failure,
            # at which stage - without writing turn text to a log that outlives
            # the turn and is read by people who are not the user.
            LOGGER.warning(
                "model extractor call failed (%s); dropping candidates",
                type(exc).__name__,
            )
            return []
        candidates: List[Dict[str, Any]] = []
        for item in items:
            if len(candidates) >= limit:
                break
            candidate = self._candidate(item, source, turn=turn, source_id=source_id)
            if candidate is not None:
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _json_items(raw: Any) -> List[Any]:
        body = str(raw or "").strip()
        if body.startswith("```"):
            body = body.split("\n", 1)[1] if "\n" in body else ""
            if body.rstrip().endswith("```"):
                body = body.rstrip()[:-3]
            body = body.strip()
        try:
            data = json.loads(body)
        except (TypeError, ValueError):
            return []
        return data if isinstance(data, list) else []

    def _candidate(
        self,
        item: Any,
        source: str,
        *,
        turn: int,
        source_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(item, dict):
            return None
        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in KINDS:
            return None
        text = item.get("text")
        if not isinstance(text, str):
            return None
        text = text.strip()
        if not text or len(text) > self.max_text_chars:
            return None
        importance = self._score(item.get("importance", 0.5))
        confidence = self._score(item.get("confidence", 0.6))
        if importance is None or confidence is None:
            return None
        quote = item.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            return None
        start = source.find(quote)
        if start < 0 or source.find(quote, start + 1) != -1:
            # A quote the turn cannot confirm is unverifiable; a repeated quote
            # cannot say which occurrence the model meant. Neither is evidence.
            return None
        return {
            "kind": kind,
            "text": text,
            "importance": importance,
            "confidence": confidence,
            # Declared here and frozen by admission: the model cannot choose it.
            "trust_tier": self.trust_tier,
            "evidence": {
                "turn": int(turn),
                "source_id": source_id,
                "start": start,
                "end": start + len(quote),
                "text": quote,
                "extractor": self.version,
            },
        }

    @staticmethod
    def _score(value: Any) -> Optional[float]:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        score = float(value)
        if not 0.0 <= score <= 1.0:
            return None
        return score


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
