"""Ranked read side of CompanionBench leaderboards (#187).

``bench verify`` decides admission; this module only ranks entries that already
pass it, and it passes the same optional signing key that ``bench verify`` uses,
so a keyed run cannot rank an unsigned or foreign-key entry. An entry's identity is its ``content_hash``. The order is total and
deterministic: ``overall`` descending, then the cross-entry worst category
descending (union of categories, a missing one scoring ``0.0``), then
``model.id`` ascending, then ``content_hash`` ascending. ``overall`` is the
arithmetic mean of ``lares.report.category_scores`` — scoring is never
re-implemented here.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from .report import category_scores, verify_report


class LeaderboardError(ValueError):
    """A leaderboard that cannot be read or ranked.

    ``lines`` are ready to print; ``to_stderr`` keeps admission failures on
    stdout, exactly where ``bench verify`` prints them, while duplicates and
    I/O errors go to stderr.
    """

    def __init__(self, lines: Sequence[str], to_stderr: bool = True) -> None:
        super().__init__("; ".join(lines))
        self.lines = list(lines)
        self.to_stderr = to_stderr


def read_entries(path: str) -> List[Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError) as error:
        raise LeaderboardError(["error: %s" % error])
    return loaded if isinstance(loaded, list) else [loaded]


def admission_failures(entries: Sequence[Any], key: Any = None) -> List[str]:
    """The same ``index: reason`` lines ``bench verify`` prints for a file.

    ``key`` is the admission key, exactly as the ``verify`` and ``gate`` paths
    take it: when it is set, an unsigned or foreign-key entry is a failure here
    too, so ``bench leaderboard`` cannot silently rank what ``bench verify``
    would reject.
    """

    failures: List[str] = []
    for index, entry in enumerate(entries):
        failures.extend(
            "%d: %s" % (index, error) for error in verify_report(entry, key)
        )
    return failures


def duplicate_content_hash(entries: Sequence[Dict[str, Any]]) -> Optional[str]:
    seen = set()
    for entry in entries:
        digest = entry["content_hash"]
        if digest in seen:
            return digest
        seen.add(digest)
    return None


def _worst_category(scores: Dict[str, float], categories: Sequence[str]) -> float:
    return min(scores.get(name, 0.0) for name in categories)


def rank_entries(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank admitted entries; every row carries the judged score it ranked on."""

    scored = []
    for entry in entries:
        scores = category_scores(entry)
        overall = sum(scores.values()) / len(scores) if scores else 0.0
        scored.append((entry, scores, overall))
    categories = sorted({name for _, scores, _ in scored for name in scores})
    keyed = [(entry, scores, overall, _worst_category(scores, categories))
             for entry, scores, overall in scored]
    keyed.sort(key=lambda row: (
        -row[2],
        -row[3],
        str(row[0]["model"]["id"]),
        str(row[0]["content_hash"]),
    ))
    ranked = []
    for position, (entry, scores, overall, worst) in enumerate(keyed, start=1):
        latency = entry.get("latency")
        ranked.append({
            "rank": position,
            "model": entry["model"]["id"],
            "overall": overall,
            "worst": worst,
            "categories": {name: scores[name] for name in sorted(scores)},
            "content_hash": entry["content_hash"],
            "cost_usd": entry["cost"]["usd"],
            "latency_ms": latency.get("wall_ms") if isinstance(latency, dict) else None,
        })
    return ranked


def read_ranked(path: str, key: Any = None) -> List[Dict[str, Any]]:
    """Admission first, then identity: ranking never sees an unadmitted entry."""

    entries = read_entries(path)
    failures = admission_failures(entries, key)
    if failures:
        raise LeaderboardError(failures, to_stderr=False)
    duplicate = duplicate_content_hash(entries)
    if duplicate is not None:
        digest = duplicate.split(":", 1)[-1][:16]
        raise LeaderboardError(["error: duplicate report content_hash %s" % digest])
    return rank_entries(entries)


def format_leaderboard(ranked: Sequence[Dict[str, Any]]) -> str:
    lines = ["CompanionBench leaderboard: %d entries" % len(ranked)]
    for row in ranked:
        lines.append(
            "%d. %s  overall=%.3f  worst=%.3f  cost_usd=%.4f  latency_ms=%s  "
            "content_hash=%s" % (
                row["rank"], row["model"], row["overall"], row["worst"],
                row["cost_usd"], row["latency_ms"], row["content_hash"],
            )
        )
    return "\n".join(lines)
