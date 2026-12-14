"""P14b-3a: score retrieval against human labels, not the clock.

The fixture is a small household world whose neighbours a person labelled. A
run reports ``recall@k``, p50/p95 latency for one query, and the scan cost, so a
missed neighbour is visible before a user finds it. The hash embedder and a
frozen ``created_at`` make a rerun identical on any machine; a label edit
changes the fixture digest and refuses the stale baseline.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .embeddings import DeterministicEmbedder
from .memory import Memory, retrieve_with_candidates

DEFAULT_LABELS = "tests/fixtures/recall_labels.json"
NOW = 1_800_000_000.0


def load_labels(path: str = DEFAULT_LABELS) -> Dict[str, Any]:
    with open(path, "rb") as handle:
        raw = handle.read()
    data = json.loads(raw.decode("utf-8"))
    _validate_labels(data, path)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    data["_digest"] = "sha256:" + hashlib.sha256(canonical).hexdigest()
    return data


def _validate_labels(data: Dict[str, Any], path: str) -> None:
    memories = data.get("memories")
    queries = data.get("queries")
    if not isinstance(memories, list) or not memories:
        raise ValueError(f"{path}: 'memories' must be a non-empty list")
    if not isinstance(queries, list) or not queries:
        raise ValueError(f"{path}: 'queries' must be a non-empty list")
    ids = set()
    for memory in memories:
        for field in ("id", "kind", "text"):
            if not str(memory.get(field) or "").strip():
                raise ValueError(f"{path}: a memory is missing '{field}'")
        if memory["id"] in ids:
            raise ValueError(f"{path}: duplicate memory id {memory['id']!r}")
        ids.add(memory["id"])
    if int(data.get("k") or 0) <= 0:
        raise ValueError(f"{path}: 'k' must be positive")
    seen = set()
    for query in queries:
        for field in ("id", "text"):
            if not str(query.get(field) or "").strip():
                raise ValueError(f"{path}: a query is missing '{field}'")
        if query["id"] in seen:
            raise ValueError(f"{path}: duplicate query id {query['id']!r}")
        seen.add(query["id"])
        expected = query.get("expected")
        if not isinstance(expected, list) or not expected:
            raise ValueError(
                f"{path}: query {query['id']!r} needs labelled neighbours"
            )
        unknown = [name for name in expected if name not in ids]
        if unknown:
            raise ValueError(
                f"{path}: query {query['id']!r} names unknown memories {unknown}"
            )


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def _retrieve(
    pool: List[Memory],
    query: str,
    embeddings: Dict[str, List[float]],
    k: int,
    counters: Optional[Dict[str, int]] = None,
    count_scans: bool = True,
) -> Tuple[List[str], int]:
    query_embedding = DeterministicEmbedder().embed([query])[0]
    if counters is not None:
        counters["embedding_calls"] += 1
        if count_scans:
            counters["candidates_scored"] += len(pool)
    used, _ = retrieve_with_candidates(
        pool,
        query,
        NOW,
        k=k,
        max_chars=10_000,
        branch="main",
        query_embedding=query_embedding,
        embeddings=embeddings,
        fusion=True,
    )
    return [memory.id for memory in used], len(pool)


def measure(
    labels: Dict[str, Any], *, repeats: int = 7
) -> Dict[str, Any]:
    """Run every labelled query and return recall, latency, and cost."""

    repeats = max(1, int(repeats))
    pool = [
        Memory(
            id=str(row["id"]),
            kind=str(row["kind"]),
            text=str(row["text"]),
            importance=float(row.get("importance", 0.5)),
            created_at=NOW,
        )
        for row in labels["memories"]
    ]
    embedder = DeterministicEmbedder()
    embeddings = {
        memory.id: vector
        for memory, vector in zip(pool, embedder.embed([m.text for m in pool]))
    }
    # The pool batch is one embedding call; every query adds one more below.
    counters = {"embedding_calls": 1, "candidates_scored": 0}
    k = int(labels["k"])
    # One untimed warm-up keeps import/JIT noise out of the first sample.
    for query in labels["queries"]:
        _retrieve(
            copy.deepcopy(pool),
            str(query["text"]),
            embeddings,
            k,
            counters,
            count_scans=False,
        )

    durations: List[float] = []
    first_run: Dict[str, Tuple[List[str], int]] = {}
    for repetition in range(repeats):
        for query in labels["queries"]:
            started = time.perf_counter()
            top, scanned = _retrieve(
                copy.deepcopy(pool), str(query["text"]), embeddings, k, counters
            )
            durations.append((time.perf_counter() - started) * 1000.0)
            if repetition == 0:
                first_run[str(query["id"])] = (top, scanned)

    results = []
    recall_total = 0.0
    for query in labels["queries"]:
        top, _ = first_run[str(query["id"])]
        expected = set(str(name) for name in query["expected"])
        recall = len(expected.intersection(top)) / len(expected)
        recall_total += recall
        results.append(
            {
                "id": str(query["id"]),
                "recall": round(recall, 6),
                "top": top,
                "expected": sorted(expected),
                "missing": sorted(expected - set(top)),
            }
        )

    query_count = len(labels["queries"])
    return {
        "ok": True,
        "fixture": labels.get("_path") or DEFAULT_LABELS,
        "fixture_sha256": labels["_digest"],
        "k": k,
        "queries": query_count,
        "memories": len(pool),
        "recall": round(recall_total / query_count, 6),
        "p50_ms": round(percentile(durations, 0.50), 3),
        "p95_ms": round(percentile(durations, 0.95), 3),
        "candidates_scored_total": counters["candidates_scored"],
        "candidates_scored_per_query": len(pool),
        "embedding_calls_total": counters["embedding_calls"],
        "repeats": repeats,
        "results": results,
    }


def compare(
    current: Dict[str, Any],
    baseline: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> List[str]:
    """Return the regressions; an empty list means the gate passes."""

    missing = [
        key
        for key in ("recall", "p95_ms", "candidates_scored_total")
        if key not in baseline
    ]
    if missing:
        return ["the baseline is missing %s; regenerate it" % ", ".join(missing)]
    if baseline.get("fixture_sha256") != current.get("fixture_sha256"):
        return ["the labelled fixture changed; regenerate the baseline explicitly"]
    if (
        "repeats" in baseline
        and "repeats" in current
        and int(baseline["repeats"]) != int(current["repeats"])
    ):
        return [
            "the baseline recorded %s repetitions, this run used %s; regenerate it"
            % (baseline["repeats"], current["repeats"])
        ]
    failures: List[str] = []
    allowed = float(thresholds.get("max_recall_drop", 0.0))
    drop = float(baseline.get("recall", 0.0)) - float(current.get("recall", 0.0))
    if drop > allowed + 1e-9:
        failures.append(
            "recall dropped by %.3f (baseline %.3f, current %.3f, allowed %.3f)"
            % (drop, baseline.get("recall", 0.0), current.get("recall", 0.0), allowed)
        )
    ceiling = float(thresholds.get("max_p95_ms", 250.0))
    if float(current.get("p95_ms", 0.0)) > ceiling:
        failures.append(
            "p95 latency %.1fms exceeds the %.1fms ceiling"
            % (current.get("p95_ms", 0.0), ceiling)
        )
    extra = int(thresholds.get("max_candidates_scored_increase", 0))
    before = int(baseline.get("candidates_scored_total", 0))
    after = int(current.get("candidates_scored_total", 0))
    if after > before + extra:
        failures.append("candidates scored rose from %d to %d" % (before, after))
    return failures


REQUIRED_BASELINE_KEYS = (
    "version",
    "k",
    "recall",
    "p95_ms",
    "candidates_scored_total",
    "fixture_sha256",
)


def read_baseline(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the baseline must be a JSON object")
    missing = [key for key in REQUIRED_BASELINE_KEYS if key not in data]
    if missing:
        raise ValueError(f"{path}: the baseline is missing {missing}")
    if data["version"] != 1:
        raise ValueError(
            f"{path}: unsupported baseline version {data['version']!r}; expected 1"
        )
    return data


def write_baseline(report: Dict[str, Any], path: str) -> None:
    payload = {
        "version": 1,
        "fixture": report["fixture"],
        "fixture_sha256": report["fixture_sha256"],
        "k": report["k"],
        "queries": report["queries"],
        "memories": report["memories"],
        "recall": report["recall"],
        "p50_ms": report["p50_ms"],
        "p95_ms": report["p95_ms"],
        "candidates_scored_total": report["candidates_scored_total"],
        "embedding_calls_total": report["embedding_calls_total"],
        "repeats": report["repeats"],
        "_provenance": (
            "generated by the recall gate itself; regenerate only for a "
            "deliberate retrieval change"
        ),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_recall(
    labels_path: str = DEFAULT_LABELS,
    baseline_path: Optional[str] = None,
    *,
    repeats: int = 7,
) -> Dict[str, Any]:
    labels = load_labels(labels_path)
    labels["_path"] = labels_path
    current = measure(labels, repeats=repeats)
    if baseline_path is None:
        return {**current, "baseline": None, "failures": [], "passed": True}
    baseline = read_baseline(baseline_path)
    failures = compare(current, baseline, labels.get("thresholds") or {})
    return {
        **current,
        "baseline": {
            key: baseline.get(key)
            for key in ("recall", "p50_ms", "p95_ms", "candidates_scored_total")
        },
        "failures": failures,
        "passed": not failures,
    }



def format_recall(report: Dict[str, Any]) -> str:
    lines = [
        "recall@%d  %.3f  %d queries  %d memories"
        % (report["k"], report["recall"], report["queries"], report["memories"]),
        "latency   p50 %.2fms  p95 %.2fms" % (report["p50_ms"], report["p95_ms"]),
        "cost      %d candidates, %d embedding calls"
        % (report["candidates_scored_total"], report["embedding_calls_total"]),
    ]
    baseline = report.get("baseline")
    if baseline:
        lines.append(
            "baseline  recall %.3f  p95 %.2fms  %d candidates"
            % (
                baseline.get("recall") or 0.0,
                baseline.get("p95_ms") or 0.0,
                baseline.get("candidates_scored_total") or 0,
            )
        )
    misses = [row["id"] for row in report["results"] if row["recall"] < 1.0]
    if baseline and misses:
        lines.append("misses    " + ", ".join(misses))
    for failure in report.get("failures") or []:
        lines.append("FAIL      " + failure)
    return "\n".join(lines)
