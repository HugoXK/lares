"""P14c #623: verify ANN recall against the exact scan.

The vector path has two readers: the exact scan is the reference, and a
pgvector adapter may answer the same query through an HNSW/IVFFlat index. An
index is only useful if a reader can prove how much it gave up, so this module
samples stored vectors, asks both paths for the same top-k, and reports
recall@k, top-1 agreement and query latency without writing anything.

The reference is the exact scan, so the sampled universe is exactly what the
scan can return: `list_memories(include_all=True)`. A superseded or tombstoned
row keeps its vector until the store prunes it (#746); reading only `active`
rows on one side and every vector on the other made a healthy store look lossy
the moment a relic was superseded.

A stored vector is always its own best neighbour, so each query asks the scan
for `k + 1` rows, drops its own row, and compares the remaining `k`: recall and
top-1 are about neighbours, not about the trivial self-match.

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
DEFAULT_EF_SEARCH = 40
DEFAULT_EF_SEARCH_MAX = 200


def _configured_ef_search(repo: Any) -> int:
    """The adapter's configured pgvector query width, or the global default."""

    for attribute in ("embedding_hnsw_ef_search", "_embedding_hnsw_ef_search"):
        value = getattr(repo, attribute, None)
        if value is not None:
            return int(value)
    return DEFAULT_EF_SEARCH


def _score_attempt(
    actual: Sequence[Dict[str, Any]],
    expected_ids: Sequence[str],
    memory_id: str,
    k: int,
) -> Tuple[float, bool]:
    """Recall and top-1 agreement of one ANN attempt, self row dropped."""

    actual_ids = [
        row["memory_id"] for row in actual if row["memory_id"] != memory_id
    ][:k]
    recall = len(set(expected_ids) & set(actual_ids)) / len(expected_ids)
    return recall, bool(actual_ids and expected_ids[0] == actual_ids[0])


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
    adaptive: bool = False,
    ef_search: Optional[int] = None,
    ef_search_max: Optional[int] = None,
    min_recall: float = DEFAULT_MIN_RECALL,
) -> Dict[str, Any]:
    """Compare the adapter's answer with the exact scan over the same rows.

    With ``adaptive`` and a pgvector adapter, a sampled query that misses the
    recall target retries at double the query width, up to ``ef_search_max``,
    and keeps the best attempt. Other adapters always answer once.
    """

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
    adaptive = bool(adaptive)
    if not adaptive and mode == "pgvector":
        # The non-adaptive scan carries no per-call width, so pgvector keeps
        # its configured value. Report only the width the scan used.
        ef_search = None
    ef_search_base = (
        _configured_ef_search(repo) if ef_search is None else int(ef_search)
    )
    if ef_search_base < 1:
        raise ValueError("ef_search must be an integer >= 1")
    ef_search_ceiling: Optional[int] = None
    if adaptive:
        ef_search_ceiling = (
            DEFAULT_EF_SEARCH_MAX if ef_search_max is None else int(ef_search_max)
        )
        if ef_search_ceiling < 1:
            raise ValueError("ef_search_max must be an integer >= 1")
        if ef_search_ceiling < ef_search_base:
            raise ValueError("ef_search_max must be >= ef_search")
    tenants = [tenant_id] if tenant_id is not None else list(repo.list_data_tenants())

    rows: List[Dict[str, Any]] = []
    weighted_hits = 0.0
    sampled_total = 0
    top1_total = 0
    dimensions: List[int] = []
    for tenant in tenants:
        # The exact scan has no status predicate: every stored vector is a
        # candidate, including a soft-deleted row that was not pruned yet. The
        # reference half must be that same universe, or a healthy store reports
        # a loss the moment a relic is superseded (#746).
        memories = repo.list_memories(include_all=True, tenant_id=tenant)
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
        scored = 0
        escalations = 0
        ef_search_used = ef_search_base
        latencies: List[float] = []
        for memory_id, vector in chosen:
            # The query vector is itself a stored row; leaving it in on both
            # sides would report the trivial self-match as a perfect top-1.
            neighbours = [
                (other_id, other_vector)
                for other_id, other_vector in pairs
                if other_id != memory_id
            ]
            if not neighbours:
                # One stored vector has no neighbour to recall; counting it as
                # a hit or a miss would both be a fiction.
                continue
            expected = rank_embedding_rows(neighbours, vector, int(k))
            expected_ids = [row["memory_id"] for row in expected]
            started = time.monotonic()
            if adaptive and mode == "pgvector":
                current = ef_search_base
                best: Tuple[float, bool] = (0.0, False)
                while True:
                    actual = repo.exact_embedding_scan(
                        tenant,
                        vector,
                        int(k) + 1,
                        model=model,
                        ef_search=current,
                    )
                    candidate = _score_attempt(
                        actual, expected_ids, memory_id, int(k)
                    )
                    if candidate > best:
                        best = candidate
                    if candidate[0] >= min_recall or current >= ef_search_ceiling:
                        break
                    current = min(current * 2, ef_search_ceiling)
                latencies.append(time.monotonic() - started)
                hits += best[0]
                if best[1]:
                    top1 += 1
                if current != ef_search_base:
                    escalations += 1
                ef_search_used = max(ef_search_used, current)
            else:
                actual = repo.exact_embedding_scan(
                    tenant, vector, int(k) + 1, model=model
                )
                latencies.append(time.monotonic() - started)
                recall, top1_hit = _score_attempt(
                    actual, expected_ids, memory_id, int(k)
                )
                hits += recall
                if top1_hit:
                    top1 += 1
            scored += 1
        count = scored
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
                "ef_search_base": ef_search_base,
                "ef_search_used": ef_search_used,
                "escalations": escalations,
            }
        )
    report: Dict[str, Any] = {
        "model": model,
        "index_mode": mode,
        "k": int(k),
        "sample": int(sample),
        "adaptive": adaptive,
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


class _TenantScopedRepository:
    """Narrow ``list_memories`` to the tenant an audit asked about (#861).

    ``list_memories(tenant_id=...)`` only binds share visibility on the local
    adapters: with no ``character_id`` the argument does not restrict rows, so
    a per-tenant audit (or a ``--tenant`` that names a tenant with no data)
    would otherwise read every tenant's relics. ``get_memories`` verifies the
    owner on every adapter, so this is where the audit's tenant restriction
    lives. It stays in ``audit_embeddings`` and leaves ``verify_embeddings``
    output and gate semantics untouched (out of scope for #861).
    """

    def __init__(self, repository: Any) -> None:
        self._repository = repository

    def __getattr__(self, name: str) -> Any:
        return getattr(self._repository, name)

    def list_memories(self, *args: Any, **kwargs: Any) -> List[Any]:
        rows = self._repository.list_memories(*args, **kwargs)
        tenant_id = kwargs.get("tenant_id")
        if tenant_id is None or not rows:
            return rows
        ids = [row.id for row in rows]
        owned = self._repository.get_memories(ids, tenant_id=tenant_id)
        return [row for row in rows if row.id in owned]


class _TenantScopedApp:
    def __init__(self, app: Any) -> None:
        self._app = app
        self.repo = _TenantScopedRepository(app.repo)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._app, name)


def audit_embeddings(
    app: Any,
    *,
    tenant_id: Optional[str] = None,
    sample: int = DEFAULT_SAMPLE,
    k: int = DEFAULT_K,
) -> Dict[str, Any]:
    """P14g #861: one report for the vector index an operator actually has.

    ``verify_embeddings`` proves recall; it deliberately reads every stored
    vector, including a superseded row that was not pruned yet (#746).  That
    makes it the wrong universe for coverage: an operator asking "how much of
    the active corpus is embedded for the configured model" means the active
    set, so coverage is counted over ``list_memories(include_all=False)`` while
    recall/scoring keeps the verify universe.  The two counts are reported
    side by side (``relics``/``embedded`` versus ``rows``) instead of silently
    disagreeing.
    """

    scoped_app = _TenantScopedApp(app)
    report = verify_embeddings(scoped_app, tenant_id=tenant_id, sample=sample, k=k)
    repo = scoped_app.repo
    model = report["model"]
    tenants: List[Dict[str, Any]] = []
    total_relics = 0
    total_embedded = 0
    for row in report["tenants"]:
        active = repo.list_memories(include_all=False, tenant_id=row["tenant_id"])
        active_ids = sorted({memory.id for memory in active})
        embedded_ids = (
            repo.get_embeddings(active_ids, model=model) if active_ids else {}
        )
        relics = len(active_ids)
        embedded = sum(1 for memory_id in active_ids if memory_id in embedded_ids)
        total_relics += relics
        total_embedded += embedded
        tenants.append(
            {
                "tenant_id": row["tenant_id"],
                "model": model,
                "index_mode": row["index_mode"],
                "dim": row["dim"],
                "relics": relics,
                "embedded": embedded,
                "coverage": round(embedded / relics, 6) if relics else None,
                "rows": row["rows"],
                "sampled": row["sampled"],
                "recall": row["recall"],
                "top1": row["top1"],
                "p50_ms": row["p50_ms"],
                "p95_ms": row["p95_ms"],
            }
        )
    # Status tracks the active corpus, not the sample: a store whose relics
    # have no vectors yet is still a store with something to report (coverage
    # 0.0), while an empty corpus has nothing to audit at all.
    status = "ok" if total_relics else "no_data"
    return {
        "model": model,
        "index_mode": report["index_mode"],
        "dim": report["dim"] or None,
        "k": int(k),
        "sample": int(sample),
        "relics": total_relics,
        "embedded": total_embedded,
        "coverage": (
            round(total_embedded / total_relics, 6) if total_relics else None
        ),
        "recall": report["recall"],
        "sampled": report["sampled"],
        "tenants": tenants,
        "status": status,
    }
