"""Context budget planner (#23 P20a).

One turn assembles several kinds of text: the persona and canon that must never
change, the relics retrieval selected, the conversation history, summaries of
older turns, and the user's own message. Before this module each of those had
its own character cap or none at all, so "how much of the window did this turn
use" was only answerable after the provider billed it.

The planner gives them one budget denominated in tokens, spends it by marginal
utility per token, and records what it spent it on. Three properties matter and
each has a test:

* **Deterministic.** The same sections and the same budget produce the same
  allocation, byte for byte, so a prompt diff means a section changed rather
  than a plan wobbling.
* **Stable prefix.** Sections are ordered most-stable-first and the persona and
  canon never move, so a provider's prompt cache can match the prefix across
  turns.
* **Necessities survive.** Overflow drops the lowest-utility relics first, then
  the oldest history, then compresses summaries. Canon and safety instructions
  are not candidates: a budget far below the assembled size still keeps them.

The estimator is deliberately crude and additive-dependency-free: CJK text is
counted at one token per character, everything else at four characters per
token, multiplied by a calibration factor. It is not the billing estimator
(``lares.usage.estimate_tokens``); billing must keep its own convention, and the
two are compared per turn so the planner can publish its error instead of
pretending to be exact.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Section names, most-stable first. A provider's prompt cache rewards an
# identical prefix, so the order is fixed here rather than derived from the
# caller's dict order.
SECTION_ORDER = (
    "system",
    "persona",
    "canon",
    "summaries",
    "relics",
    "history",
    "user",
)

# Sections that may never be dropped, in any budget. Canon and safety live
# inside the persona/system text; naming them separately keeps a caller from
# passing a droppable "canon" by accident.
PROTECTED_SECTIONS = ("system", "persona", "canon", "user")

_CJK_RE = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)


def estimate_tokens(text: str, *, calibration: float = 1.0) -> int:
    """Conservative token estimate: CJK one per character, else four per token.

    ``calibration`` is the deployment's measured ratio between this estimate and
    the provider's count (``>1`` means the estimate undershoots). It is applied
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

    ``utility`` is the marginal value of the whole section, so the planner can
    rank relics by ``utility / tokens``. ``min_tokens`` is text that must be
    kept when the section is admitted at all (a relic's floor is 0: a relic is
    in or out). ``max_tokens`` caps a section that may be truncated
    (``compressible``) rather than dropped.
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
        """The assembled text, sections joined in canonical order."""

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

    A binary search over the character length, not a tokenizer: the estimator is
    monotone in prefix length, which is all this needs, and a character split is
    never inside a surrogate pair because Python strings are code points.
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

    The algorithm is deliberately small and explainable:

    1. Every section that is not droppable, and every named protected section,
       is kept whole. If those alone exceed the budget the plan reports
       ``over_budget`` and keeps them anyway — a turn with no canon is worse
       than a turn that is over budget.
    2. Remaining budget goes to droppable sections in descending order of
       ``utility / tokens``, ties broken by canonical order, so the plan is
       deterministic.
    3. If a compressible section does not fit, it is truncated to fit rather
       than dropped (summaries lose detail before they lose existence).
    4. A droppable section that does not fit is dropped and its ``item_id`` is
       recorded, which is how the trace answers "which relics did this turn
       leave out".
    """

    ordered = sorted(sections, key=lambda section: _order_key(section.name))
    allocation = Allocation(
        budget=max(0, int(budget)), tokens_used=0, calibration=calibration
    )
    used = 0
    remaining: List[Section] = []

    for section in ordered:
        protected = (
            not section.droppable
            or section.name.split(":", 1)[0] in PROTECTED_SECTIONS
        )
        cost = section.cost(calibration=calibration)
        if section.max_tokens is not None:
            cost = min(cost, max(0, int(section.max_tokens)))
        if protected:
            text = section.text
            if section.max_tokens is not None:
                text = _truncate_to_tokens(
                    text, int(section.max_tokens), calibration=calibration
                )
            allocation.sections.append(
                {
                    "name": section.name,
                    "text": text,
                    "tokens": estimate_tokens(text, calibration=calibration),
                    "dropped": False,
                    "truncated": text != section.text,
                    "protected": True,
                    "utility": section.utility,
                    "item_id": section.item_id,
                }
            )
            used += estimate_tokens(text, calibration=calibration)
            continue
        remaining.append(section)

    # Marginal utility per token, deterministic on ties.
    def ratio(section: Section) -> Tuple[float, int, str]:
        cost = max(1, section.cost(calibration=calibration))
        return (
            float(section.utility) / cost,
            -_order_key(section.name)[0],
            section.name,
        )

    remaining.sort(key=ratio, reverse=True)
    for section in remaining:
        cost = section.cost(calibration=calibration)
        if section.max_tokens is not None:
            cost = min(cost, max(0, int(section.max_tokens)))
        left = allocation.budget - used
        if cost <= left:
            text = section.text
            if section.max_tokens is not None and cost < section.cost(
                calibration=calibration
            ):
                text = _truncate_to_tokens(
                    text, int(section.max_tokens), calibration=calibration
                )
                allocation.compressed.append(section.name)
            allocation.sections.append(
                {
                    "name": section.name,
                    "text": text,
                    "tokens": cost,
                    "dropped": False,
                    "truncated": text != section.text,
                    "protected": False,
                    "utility": section.utility,
                    "item_id": section.item_id,
                }
            )
            used += cost
            continue
        if section.compressible and left > 0:
            text = _truncate_to_tokens(
                section.text, left, calibration=calibration
            )
            allocation.compressed.append(section.name)
            allocation.sections.append(
                {
                    "name": section.name,
                    "text": text,
                    "tokens": estimate_tokens(text, calibration=calibration),
                    "dropped": False,
                    "truncated": True,
                    "protected": False,
                    "utility": section.utility,
                    "item_id": section.item_id,
                }
            )
            used += estimate_tokens(text, calibration=calibration)
            continue
        allocation.sections.append(
            {
                "name": section.name,
                "text": "",
                "tokens": 0,
                "dropped": True,
                "truncated": False,
                "protected": False,
                "utility": section.utility,
                "item_id": section.item_id,
            }
        )
        if section.item_id:
            allocation.dropped_ids.append(section.item_id)

    # Restore canonical order for assembly and for the trace.
    allocation.sections.sort(key=lambda item: _order_key(str(item["name"])))
    allocation.tokens_used = used
    allocation.over_budget = used > allocation.budget
    return allocation


def estimate_error(estimated: int, observed: Optional[int]) -> Optional[float]:
    """How far the estimate was from the provider's count, as a ratio.

    ``None`` when the provider reported nothing (a deterministic gateway), so a
    missing observation is recorded as missing rather than as a perfect match.
    """

    if observed is None:
        return None
    observed = int(observed)
    if observed <= 0:
        return None
    return round(float(estimated) / float(observed), 6)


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
) -> List[Section]:
    """Build the canonical section list from a turn's parts.

    ``relics`` are ``(id, text, utility)``; ``history`` is ``(role, text)`` in
    oldest-first order, so dropping from the end of the priority list drops the
    oldest turns first. The caller owns retrieval and formatting; this function
    only names what may be spent.
    """

    sections: List[Section] = [
        Section(
            name="system",
            text=system_text,
            utility=0.0,
            droppable=False,
        )
    ]
    if canon_text:
        sections.append(
            Section(name="canon", text=canon_text, utility=0.0, droppable=False)
        )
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
    for index, (memory_id, text, utility) in enumerate(relics):
        sections.append(
            Section(
                name=f"relics:{index:04d}:{memory_id}",
                text=text,
                utility=float(utility),
                droppable=True,
                item_id=memory_id,
            )
        )
    for index, (role, text) in enumerate(history):
        # Oldest first in the input, lowest utility in the plan: history is the
        # second thing overflow is allowed to take, after a useless relic.
        sections.append(
            Section(
                name=f"history:{index:04d}",
                text=f"{role}: {text}" if role else text,
                utility=1.0 / (index + 1),
                droppable=True,
                item_id=None,
            )
        )
    sections.append(
        Section(name="user", text=user_text, utility=0.0, droppable=False)
    )
    if history_tokens:
        for section in sections:
            if section.name.startswith("history:"):
                section.max_tokens = max(1, int(history_tokens))
    return sections
