"""Context budget planner (#23 P20a).

A turn assembles persona, canon, retrieved relics, history, summaries and the
user's message, each with its own character cap or none, so "how much of the
window did this turn use" was answerable only after the provider billed it. One
budget in tokens, spent by marginal utility per token, recorded as it is spent.

Three properties matter and each has a test: **deterministic** (same sections,
same allocation, byte for byte, so a prompt diff means a section changed);
**stable prefix** (most-stable-first ordering, so a provider's prompt cache can
match across turns); **necessities survive** (overflow takes the lowest-utility
relics, then the oldest history, then compresses summaries; canon and the user's
message are never candidates).

The estimator is crude on purpose: CJK one token per character, everything else
four characters per token, times a calibration factor. It is not the billing
estimator (``lares.usage.estimate_tokens``), which keeps its own convention.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Section names, most-stable first: a provider's prompt cache rewards an
# identical prefix, so the order is fixed rather than taken from dict order.
SECTION_ORDER = (
    "system", "persona", "canon", "summaries", "relics", "exemplars",
    "history", "user",
)

# Sections that may never be dropped, at any budget. Canon and safety live
# inside the persona/system text; naming them separately keeps a caller from
# passing a droppable "canon" by accident.
PROTECTED_SECTIONS = ("system", "persona", "canon", "user")

_CJK_RE = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")


def estimate_tokens(text: str, *, calibration: float = 1.0) -> int:
    """Conservative estimate: CJK one per character, other text four per token.

    ``calibration`` is the deployment's measured ratio between this estimate and
    the provider's count (``>1`` means the estimate undershoots). It applies
    after the per-script weighting so the two effects do not hide each other.
    """

    value = str(text or "")
    if not value:
        return 0
    cjk_chars = len(_CJK_RE.findall(value))
    latin_chars = len(value) - cjk_chars
    raw = cjk_chars + (latin_chars / 4.0)
    factor = float(calibration) if calibration else 1.0
    return max(0, int(math.ceil(raw * max(0.0, factor))))


@dataclass
class Section:
    """One candidate block of the prompt with its own floor and ceiling.

    ``utility`` is the value of the whole section, so relics rank by
    ``utility / tokens``. ``max_tokens`` caps a section that may be truncated
    (``compressible``) rather than dropped; ``min_tokens`` is kept for callers
    that admit a section but want only its head.
    """

    name: str
    text: str
    utility: float = 0.0
    min_tokens: int = 0
    max_tokens: Optional[int] = None
    droppable: bool = True
    compressible: bool = False
    item_id: Optional[str] = None

    def cost(self, *, calibration: float = 1.0) -> int:
        return estimate_tokens(self.text, calibration=calibration)


@dataclass
class Allocation:
    """What the planner decided, in the shape a trace can print."""

    budget: int
    tokens_used: int
    sections: List[Dict[str, Any]] = field(default_factory=list)
    dropped_ids: List[str] = field(default_factory=list)
    compressed: List[str] = field(default_factory=list)
    over_budget: bool = False
    calibration: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "budget": self.budget,
            "tokens_used": self.tokens_used,
            "calibration": self.calibration,
            "over_budget": self.over_budget,
            "dropped_ids": list(self.dropped_ids),
            "compressed": list(self.compressed),
            "sections": [dict(section) for section in self.sections],
        }

    def text(self) -> str:
        """The assembled text, kept sections joined in canonical order."""

        return "\n\n".join(
            section["text"]
            for section in self.sections
            if section["text"] and not section["dropped"]
        )


def _order_key(name: str) -> Tuple[int, str]:
    base = name.split(":", 1)[0]
    if base in SECTION_ORDER:
        return SECTION_ORDER.index(base), name
    # An unknown section sorts after the known ones but stays deterministic.
    return len(SECTION_ORDER), name


def _truncate_to_tokens(text: str, tokens: int, *, calibration: float) -> str:
    """Longest prefix of ``text`` that estimates at or below ``tokens``.

    A binary search over character length, not a tokenizer: the estimator is
    monotone in prefix length, and a code-point split cannot break a pair.
    """

    if tokens <= 0:
        return ""
    if estimate_tokens(text, calibration=calibration) <= tokens:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens(text[:middle], calibration=calibration) <= tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def plan(
    sections: Iterable[Section],
    budget: int,
    *,
    calibration: float = 1.0,
) -> Allocation:
    """Allocate ``budget`` tokens across ``sections`` by marginal utility.

    Protected sections are kept whole unless the caller capped them, even when
    they alone exceed the budget (``over_budget``): a turn with no canon is worse
    than an over-budget turn, but a capped system prompt is the caller's choice.
    The rest is ranked by ``utility / tokens charged`` with canonical order as
    the tie break. A compressible section that does not fit is truncated to the room
    left; a non-compressible one is dropped and its ``item_id`` recorded, which
    is how a trace answers "which relics did this turn leave out".
    """

    ordered = sorted(sections, key=lambda section: _order_key(section.name))
    allocation = Allocation(budget=max(0, int(budget)), tokens_used=0, calibration=calibration)
    used = 0
    remaining: List[Section] = []

    def record(
        section: Section,
        text: str,
        tokens: int,
        *,
        dropped: bool = False,
        protected: bool = False,
    ) -> None:
        allocation.sections.append(
            {
                "name": section.name,
                "text": text,
                "tokens": tokens,
                "dropped": dropped,
                # A dropped section is not "partially included": it is not
                # included at all, and a trace that says both is ambiguous.
                "truncated": (not dropped) and text != section.text,
                "protected": protected,
                "utility": section.utility,
                "item_id": section.item_id,
            }
        )

    def capped_cost(section: Section) -> int:
        cost = section.cost(calibration=calibration)
        if section.max_tokens is not None:
            cost = min(cost, max(0, int(section.max_tokens)))
        return cost

    for section in ordered:
        protected = not section.droppable or section.name.split(":", 1)[0] in PROTECTED_SECTIONS
        if not protected:
            remaining.append(section)
            continue
        text = section.text
        if section.max_tokens is not None:
            text = _truncate_to_tokens(text, int(section.max_tokens), calibration=calibration)
        tokens = estimate_tokens(text, calibration=calibration)
        record(section, text, tokens, protected=True)
        used += tokens

    # Marginal utility per token charged, deterministic on ties. The cost here
    # has to be ``capped_cost``, not ``section.cost``: a caller that caps a
    # section is charged the capped amount, so pricing the auction on the
    # uncapped text would make capping a section rank it *worse* than leaving it
    # uncapped, and the budget would be spent on a dearer, less useful section.
    def ratio(section: Section) -> Tuple[float, int, str]:
        cost = max(1, capped_cost(section))
        return (
            float(section.utility) / cost,
            -_order_key(section.name)[0],
            section.name,
        )

    for section in sorted(remaining, key=ratio, reverse=True):
        cost = capped_cost(section)
        left = allocation.budget - used
        if cost <= left:
            whole = section.cost(calibration=calibration)
            text = section.text
            if section.max_tokens is not None and cost < whole:
                text = _truncate_to_tokens(text, int(section.max_tokens), calibration=calibration)
                allocation.compressed.append(section.name)
            record(section, text, cost)
            used += cost
            continue
        # A section the caller capped is already sanctioned to be shortened, so
        # a cap that does not fit is truncated to the room left rather than
        # dropped: at budget 40 a 50-token capped relic loses to nothing - the
        # alternative is spending the room on a dearer section and leaving the
        # rest of the budget unused, which is the failure this loop exists to
        # avoid. A section nobody capped is only shortened when it says it is
        # compressible.
        if (section.compressible or section.max_tokens is not None) and left > 0:
            room = left if section.max_tokens is None else min(left, int(section.max_tokens))
            text = _truncate_to_tokens(section.text, room, calibration=calibration)
            tokens = estimate_tokens(text, calibration=calibration)
            allocation.compressed.append(section.name)
            record(section, text, tokens)
            used += tokens
            continue
        record(section, "", 0, dropped=True)
        if section.item_id:
            allocation.dropped_ids.append(section.item_id)

    # Restore canonical order for assembly and for the trace.
    allocation.sections.sort(key=lambda item: _order_key(str(item["name"])))
    allocation.tokens_used = used
    allocation.over_budget = used > allocation.budget
    return allocation


def sections_from_turn(
    *,
    system_text: str,
    canon_text: str = "",
    relics: Sequence[Tuple[str, str, float]] = (),
    summaries: Sequence[str] = (),
    history: Sequence[Tuple[str, str]] = (),
    user_text: str = "",
    summary_tokens: int = 0,
    history_tokens: int = 0,
    max_item_tokens: Optional[int] = None,
    collapse_duplicates: bool = True,
) -> List[Section]:
    """Build the canonical section list from a turn's parts.

    ``relics`` are ``(id, text, utility)``; ``history`` is ``(role, text)`` in
    oldest-first order, and each turn's utility rises with its recency, so among
    turns of comparable size the oldest is dropped first. The ranking is per
    token charged, so among the older turns a much longer one can lose to a short
    cheaper turn; the newest turn is pinned and never spent, because it is the
    immediate context a continuation has to see. The caller owns retrieval and
    formatting; this function only names what may be spent.

    ``max_item_tokens`` caps every relic at that many tokens (``Section.
    max_tokens``), so ``plan()`` truncates one oversized memory instead of
    spending the budget on text that cannot be used whole. A capped relic is not
    ``compressible``: it is shortened, not summarised. ``None`` leaves relics
    uncapped, which is today's shape.

    ``collapse_duplicates`` keeps one relic per ``text.strip()`` — the
    highest-utility copy, ties to the earliest position — so the same text is
    charged once. Collapsed copies never reach ``plan()``, which is what keeps
    ``Allocation.dropped_ids`` naming exactly the ids the allocator refused and
    not ids that were never candidates.
    """

    sections: List[Section] = [
        Section(name="system", text=system_text, utility=0.0, droppable=False)
    ]
    if canon_text:
        sections.append(Section(name="canon", text=canon_text, utility=0.0, droppable=False))
    if summaries:
        sections.append(
            Section(
                name="summaries",
                text="\n\n".join(summaries),
                utility=2.0,
                droppable=True,
                compressible=True,
                max_tokens=summary_tokens or None,
            )
        )
    indexed: List[Tuple[int, str, str, float]] = [
        (index, memory_id, text, float(utility))
        for index, (memory_id, text, utility) in enumerate(relics)
    ]
    if collapse_duplicates:
        best: Dict[str, Tuple[int, str, str, float]] = {}
        for entry in indexed:
            key = entry[2].strip()
            current = best.get(key)
            # Strictly greater, so a tie keeps the earlier copy.
            if current is None or entry[3] > current[3]:
                best[key] = entry
        indexed = sorted(best.values())
    for index, memory_id, text, utility in indexed:
        sections.append(
            Section(
                name=f"relics:{index:04d}:{memory_id}",
                text=text,
                utility=utility,
                droppable=True,
                item_id=memory_id,
                max_tokens=max_item_tokens,
            )
        )
    newest = len(history) - 1
    for index, (role, text) in enumerate(history):
        # Oldest first in the input, so utility rises with the index. The auction
        # ranks by utility per charged token, so among the older turns this is a
        # preference and not a guarantee: a much longer recent turn can lose to a
        # short older one, because keeping the long turn would spend the whole
        # band's budget on it. The range stays inside (0, 1], below a summary, so
        # history is still what overflow takes first among the compressible
        # sections.
        #
        # The newest turn is the immediate context and is never auctioned away:
        # ``fit_history`` has kept it since the legacy path, and a continuation
        # whose partial was dropped here would re-ask "continue from where you
        # stopped" without the text it is continuing, so the model restarts and
        # the caller gets ``partial + a whole new answer`` (CR at a82b17dd).
        sections.append(
            Section(
                name=f"history:{index:04d}",
                text=f"{role}: {text}" if role else text,
                utility=(index + 1) / len(history),
                droppable=index != newest,
            )
        )
    sections.append(Section(name="user", text=user_text, utility=0.0, droppable=False))
    if history_tokens:
        for section in sections:
            if section.name.startswith("history:"):
                section.max_tokens = max(1, int(history_tokens))
    return sections
