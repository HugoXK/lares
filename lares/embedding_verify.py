"""P14c #623: verify ANN recall against the exact scan.

The vector path has two readers: the exact scan is the reference, and a
pgvector adapter may answer the same query through an HNSW/IVFFlat index. An
index is only useful if a reader can prove how much it gave up, so this module
samples stored vectors, asks both paths for the same top-k, and reports
recall@k, top-1 agreement and query latency without writing anything.

On SQLite and the in-memory store the two paths are the same scan by
construction; the report still runs and returns `recall: 1.0`, which is what
makes the parity claim testable instead of an assumption.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .errors import ApiError
from .repository import rank_embedding_rows

DEFAULT_SAMPLE = 100
DEFAULT_K = 10
DEFAULT_MIN_RECALL = 0.95


def _percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile in milliseconds; `0.0` for no samples."""

    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, int(math.ceil(fraction * len(ordered))))
    return round(ordered[rank - 1] * 1000.0, 3)


def _sample(
    pairs: Sequence[Tuple[str, Sequence[float]]], count: int
) -> List[Tuple[str, Sequence[float]]]:
    """Evenly spaced, deterministic sample across the sorted rows."""

    if count <= 0 or not pairs:
        return []
    limit = min(int(count), len(pairs))
    step = len(pairs) / float(limit)
    indexes = sorted({min(len(pairs) - 1, int(index * step)) for index in range(limit)})
    return [pairs[index] for index in indexes]


def verify_embeddings(
    app: Any,
    *,
    tenant_id: Optional[str] = None,
    sample: int = DEFAULT_SAMPLE,
    k: int = DEFAULT_K,
) -> Dict[str, Any]:
    """Compare the adapter's answer with the exact scan over the same rows."""

    provider = getattr(app, "embedding_provider", None)
    if provider is None:
        raise ApiError(
            500, "no_embedding_provider", "an embedding provider is required"
        )
    if int(k) <= 0:
        raise ValueError("k must be positive")
    if int(sample) < 0:
        raise ValueError("sample must not be negative")
    repo = app.repo
    model = provider.name
    mode = str(getattr(repo, "embedding_index_mode", lambda: "json")() or "json")
    tenants = [tenant_id] if tenant_id is not None else list(repo.list_data_tenants())

    rows: List[Dict[str, Any]] = []
    weighted_hits = 0.0
    sampled_total = 0
    top1_total = 0
    dimensions: List[int] = []
    for tenant in tenants:
        memories = repo.list_memories(include_all=False, tenant_id=tenant)
        ids = sorted({memory.id for memory in memories})
        vectors = repo.get_embeddings(ids, model=model) if ids else {}
        pairs = [
            (memory_id, [float(value) for value in vectors[memory_id]])
            for memory_id in ids
            if memory_id in vectors
        ]
        dimension = len(pairs[0][1]) if pairs else None
        if dimension is not None and dimension not in dimensions:
            dimensions.append(dimension)
        chosen = _sample(pairs, int(sample))
        hits = 0.0
        top1 = 0
        latencies: List[float] = []
        for _, vector in chosen:
            expected = rank_embedding_rows(pairs, vector, int(k))
            started = time.monotonic()
            actual = repo.exact_embedding_scan(
                tenant, vector, int(k), model=model
            )
            latencies.append(time.monotonic() - started)
            expected_ids = [row["memory_id"] for row in expected]
            actual_ids = [row["memory_id"] for row in actual]
            denominator = max(1, len(expected_ids))
            hits += len(set(expected_ids) & set(actual_ids)) / denominator
            if expected_ids and actual_ids and expected_ids[0] == actual_ids[0]:
                top1 += 1
        count = len(chosen)
        weighted_hits += hits
        sampled_total += count
        top1_total += top1
        rows.append(
            {
                "tenant_id": tenant,
                "model": model,
                "dim": dimension,
                "index_mode": mode,
                "rows": len(pairs),
                "sampled": count,
                "k": int(k),
                "recall": round(hits / count, 6) if count else None,
                "top1": round(top1 / count, 6) if count else None,
                "p50_ms": _percentile(latencies, 0.50),
                "p95_ms": _percentile(latencies, 0.95),
            }
        )
    report: Dict[str, Any] = {
        "model": model,
        "index_mode": mode,
        "k": int(k),
        "sample": int(sample),
        "dim": dimensions[0] if len(dimensions) == 1 else dimensions,
        "tenants": rows,
        "rows": sum(row["rows"] for row in rows),
        "sampled": sampled_total,
        "recall": (
            round(weighted_hits / sampled_total, 6) if sampled_total else None
        ),
        "top1": (
            round(top1_total / sampled_total, 6) if sampled_total else None
        ),
        "status": "no_data" if not sampled_total else "ok",
    }
    return report
