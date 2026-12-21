"""Idle-time maintenance: decay and consolidation.

The agent path keeps memory honest over time:

- **Decay** applies the time-based importance fade to every active relic.
  Pinned relics are skipped (``meta.pinned``).
- **Consolidation** clusters old episodic relics that talk about the same thing
  into one summary relic. The sources remain active and are linked through
  ``meta.consolidated_into``/``consolidated_from``; the summary carries the
  strongest importance so retrieval prefers the recap over fragments.
  Clustering never crosses a branch or a memory scope: a summary is a fact
  about one timeline and lives in the scope of the relics it summarizes.

Both steps are deterministic and dependency-free so they can run in the worker,
in the CLI, and in tests without a model.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from .controls import UNDO_WINDOW_SECONDS
from .errors import ApiError
from .memory import (
    DEFAULT_HALF_LIFE,
    Memory,
    memory_scope,
    memory_scope_id,
    new_memory,
    tokens,
)
from .memory import (
    decay as decay_memory,
)

CONSOLIDATION_OVERLAP = 0.34
MAX_CONSOLIDATION_CLUSTER = 5
SUMMARY_PREFIX = "Recap:"


@dataclass
class MaintenanceReport:
    scanned: int = 0
    decayed: int = 0
    pinned_skipped: int = 0
    summaries_created: int = 0
    consolidation_sources: int = 0
    embeddings_backfilled: int = 0
    events_pruned: int = 0
    jobs_pruned: int = 0
    traces_pruned: int = 0
    records_pruned: int = 0
    idempotency_pruned: int = 0
    retrievals_pruned: int = 0
    approvals_expired: int = 0
    tombstones_purged: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


EMBEDDING_BATCH = 32
EMBEDDING_INDEX_JOB = "embedding.index_build"
RETAINED_EVENT_TYPES = ("dsar.erased",)


def _overlap(left: Memory, right: Memory) -> float:
    left_tokens = set(left.keywords) | set(tokens(left.text))
    right_tokens = set(right.keywords) | set(tokens(right.text))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _eligible_for_consolidation(memory: Memory, now: float, min_age_days: float) -> bool:
    if memory.kind != "event" or memory.status != "active":
        return False
    if memory.meta.get("consolidated_into") or memory.meta.get("consolidated_from"):
        return False
    return (now - memory.created_at) >= min_age_days * 86400.0


def _cluster(
    memories: List[Memory], now: float, min_age_days: float
) -> List[List[Memory]]:
    """Greedy, deterministic clustering by token overlap."""

    clusters: List[List[Memory]] = []
    for memory in sorted(memories, key=lambda item: (item.created_at, item.id)):
        if not _eligible_for_consolidation(memory, now, min_age_days):
            continue
        placed = False
        for cluster in clusters:
            if len(cluster) >= MAX_CONSOLIDATION_CLUSTER:
                continue
            if any(_overlap(memory, other) >= CONSOLIDATION_OVERLAP for other in cluster):
                cluster.append(memory)
                placed = True
                break
        if not placed:
            clusters.append([memory])
    return [cluster for cluster in clusters if len(cluster) >= 2]


def _summary_text(cluster: List[Memory]) -> str:
    parts: List[str] = []
    for memory in cluster:
        text = " ".join(memory.text.split())
        parts.append(text if len(text) <= 60 else text[:57] + "...")
    return f"{SUMMARY_PREFIX} " + "; ".join(parts)


def _purge_expired_tombstones(app: Any, now: float) -> int:
    """Hard-delete soft deletes whose 24-hour undo window has elapsed.

    Only rows carrying ``deleted_at`` are eligible: older tombstones written
    before undo existed are historical status changes, not pending deletes.
    DSAR erase removes the row outright, so its undo token disappears with it.
    """

    delete = getattr(app.repo, "delete_memory", None)
    if delete is None:
        return 0
    # The event is the only surviving record of a row that was just destroyed,
    # so it is written with the delete, not after a batch of them: a crash that
    # loses the loop must not leave the audit trail behind the data.
    append = getattr(app.repo, "append_event", None)
    purged = 0
    for memory in app.repo.list_memories(include_all=True):
        if memory.status != "tombstoned":
            continue
        deleted_at = memory.meta.get("deleted_at")
        if deleted_at is None:
            continue
        try:
            age = now - float(deleted_at)
        except (TypeError, ValueError):
            continue
        if age < UNDO_WINDOW_SECONDS:
            continue
        if not delete(memory.id):
            continue
        purged += 1
        if append is None:
            continue
        append(
            {
                "type": "memory.tombstone_purged",
                "payload": {
                    "memory_id": memory.id,
                    # The owner whose data this was: `list_events(owner_id=...)`,
                    # the activity feed and DSAR erase all key on it.
                    "user_id": memory.meta.get("user_id"),
                    "character_id": memory.meta.get("character_id"),
                    "deleted_at": deleted_at,
                    "purged_at": now,
                },
                "session_id": None,
                "created_at": now,
            }
        )
    return purged


def _backfill_embeddings(app: Any, memories: List[Memory], report: MaintenanceReport) -> None:
    """Embed relics that have no stored vector yet (provider failures ignored)."""

    embed = getattr(app, "_embed_texts", None)
    provider = getattr(app, "embedding_provider", None)
    save = getattr(app.repo, "save_embedding", None)
    if embed is None or provider is None or save is None or not memories:
        return

    # #623 F1: ask for the missing ``(relic, model)`` pairs, not the missing
    # relic ids. A relic embedded under another provider still needs a vector
    # in the active model's space, so keying by id alone would skip it forever.
    existing = set(
        app.repo.get_embeddings(
            [memory.id for memory in memories], model=provider.name
        )
    )
    missing = [memory for memory in memories if memory.id not in existing]
    for start in range(0, len(missing), EMBEDDING_BATCH):
        batch = missing[start : start + EMBEDDING_BATCH]
        vectors = embed([memory.text for memory in batch])
        if len(vectors) != len(batch):
            return
        for memory, vector in zip(batch, vectors):
            save(memory.id, provider.name, vector)
            report.embeddings_backfilled += 1


def reindex_embeddings(
    app: Any,
    *,
    tenant_id: Optional[str] = None,
    batch: int = EMBEDDING_BATCH,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Embed every active relic for the provider's current model, in batches.

    A model swap leaves the old rows in place for rollback, but a reader must
    never compare them against a query from the new model. This is the explicit
    rebuild (``lares db reindex``): it re-embeds only the relics that have no
    vector for ``app.embedding_provider.name`` and commits one batch at a time,
    so scans keep being served while it runs. The old model's rows are kept.
    """

    provider = getattr(app, "embedding_provider", None)
    if provider is None:
        raise ApiError(
            500, "no_embedding_provider", "an embedding provider is required"
        )
    repo = app.repo
    memories = repo.list_memories(include_all=False, tenant_id=tenant_id)
    ids = [memory.id for memory in memories]
    existing = set(repo.get_embeddings(ids, model=provider.name))
    missing = [memory for memory in memories if memory.id not in existing]
    report: Dict[str, Any] = {
        "model": provider.name,
        "tenant_id": tenant_id,
        "total": len(memories),
        "already": len(memories) - len(missing),
        "reindexed": 0,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        return report
    limit = max(1, int(batch))
    for start in range(0, len(missing), limit):
        chunk = missing[start : start + limit]
        vectors = provider.embed([memory.text for memory in chunk])
        if len(vectors) != len(chunk):
            raise ApiError(
                502,
                "embedding_response_mismatch",
                "provider returned the wrong number of vectors",
            )
        for memory, vector in zip(chunk, vectors):
            repo.save_embedding(memory.id, provider.name, vector)
            report["reindexed"] += 1
    return report


def ensure_embedding_index(
    app: Any,
    dimension: int,
    *,
    tenant_id: Optional[str] = None,
    kind: str = "hnsw",
    lists: int = 100,
    concurrent: bool = True,
    m: int = 16,
    ef_construction: int = 64,
    ef_search: int = 40,
) -> Dict[str, Any]:
    """Create the ANN index for ``dimension`` through the adapter's port.

    The adapter owns the plan: SQLite and the in-memory store scan exactly and
    report that, while Postgres creates a pgvector HNSW/IVFFlat partial index
    when the extension is installed. With ``tenant_id`` the target is that
    tenant's partial index, for a large tenant whose vectors should not share
    the global index; the adapter rejects an empty id. ``m`` and
    ``ef_construction`` are the HNSW build knobs; ``ef_search`` is the query
    knob, forwarded so the adapter's read path applies the same configured
    value. The report always names the mode, the dimension and the tenant, so
    an operator can tell "created" from "this server has no ANN".
    """

    if tenant_id is not None and not str(tenant_id).strip():
        raise ValueError("embedding index tenant_id must not be empty")
    repo = app.repo
    ensure = getattr(repo, "ensure_embedding_index", None)
    if ensure is None:
        result: Dict[str, Any] = {
            "mode": "unknown",
            "kind": str(kind).lower(),
            "dimension": int(dimension),
            "tenant_id": None if tenant_id is None else str(tenant_id),
            "index": None,
            "created": False,
            "rebuilt": False,
            "reason": "adapter has no ANN index",
        }
    else:
        result = ensure(
            dimension,
            tenant_id=tenant_id,
            kind=kind,
            lists=lists,
            concurrent=concurrent,
            m=m,
            ef_construction=ef_construction,
            ef_search=ef_search,
        )
    provider = getattr(app, "embedding_provider", None)
    result["model"] = getattr(provider, "name", None)
    return result


def enqueue_embedding_index_build(
    app: Any, dimension: int, *, tenant_id: Optional[str] = None,
    kind: str = "hnsw", lists: int = 100, concurrent: bool = True,
    m: int = 16, ef_construction: int = 64, ef_search: int = 40,
) -> Dict[str, Any]:
    """Queue one ANN index build; the build key is the enqueue lock."""
    from .jobs import JobQueue
    from .postgres import embedding_index_ddl

    dim = int(dimension)
    tenant = None if tenant_id is None else str(tenant_id)
    normalized_kind = str(kind or "").strip().lower()
    index_name, _ = embedding_index_ddl(
        dim, tenant_id=tenant, kind=normalized_kind, lists=lists,
        concurrent=concurrent, m=m, ef_construction=ef_construction,
    )
    repo = app.repo
    lock = f"embedding-index:{dim}:{tenant or ''}:{normalized_kind}"
    owner = "enqueue-" + uuid.uuid4().hex
    # The lease makes the pending/running check and the enqueue one critical
    # section across processes, not just within one interpreter (#871).
    while not repo.acquire_lease(lock, owner, 30.0):
        time.sleep(0.01)
    try:
        for status in ("pending", "running"):
            for job in repo.list_jobs(limit=1000, status=status):
                p = job.get("payload") or {}
                if (job.get("type") == EMBEDDING_INDEX_JOB
                        and p.get("dimension") == dim
                        and p.get("tenant_id") == tenant
                        and str(p.get("kind") or "").lower() == normalized_kind):
                    return job
        return JobQueue(repo).enqueue(
            EMBEDDING_INDEX_JOB,
            {"dimension": dim, "tenant_id": tenant, "kind": normalized_kind, "lists": int(lists),
             "concurrent": bool(concurrent), "m": int(m), "ef_construction": int(ef_construction),
             "ef_search": int(ef_search), "index": index_name, "stage": "queued", "progress": 0,
             "abort_requested": False},
            tenant_id=tenant or "default", max_attempts=1)
    finally:
        repo.release_lease(lock, owner)


def request_embedding_index_abort(app: Any, job_id: str) -> Optional[Dict[str, Any]]:
    """Ask an index build to stop at its next stage boundary."""
    repo = getattr(app, "repo", app)
    job = repo.get_job(str(job_id))
    if job is None:
        return None
    if job.get("type") != EMBEDDING_INDEX_JOB:
        raise ValueError(f"job {job_id} is not an embedding index build")
    return repo.patch_job_payload(str(job_id), {"abort_requested": True})


def run_embedding_index_build(
    app: Any, job: Dict[str, Any], *, lease: float = 300.0
) -> Dict[str, Any]:
    """Run an index build; abort is checked before and after the DDL call."""
    repo, job_id = app.repo, str(job["id"])
    fresh = repo.get_job(job_id) or job
    payload = dict(fresh.get("payload") or {})
    if payload.get("abort_requested"):
        done = {"stage": "aborted", "progress": 100}
        updated = repo.patch_job_payload(job_id, done)
        return (updated or {}).get("payload") or {**payload, **done}
    updated = repo.patch_job_payload(
        job_id, {"stage": "building", "progress": 10, "started_at": time.time()})
    payload = dict((updated or fresh).get("payload") or payload)
    stop, interval = threading.Event(), max(0.05, float(lease) / 3.0)

    def heartbeat() -> None:
        while not stop.wait(interval):
            try:
                repo.renew_job_lease(job_id)
            except Exception:
                pass

    beat = threading.Thread(target=heartbeat, daemon=True, name=f"lease-{job_id}")
    beat.start()
    try:
        try:
            result = ensure_embedding_index(
                app, int(payload["dimension"]), tenant_id=payload.get("tenant_id"),
                kind=payload.get("kind", "hnsw"), lists=payload.get("lists", 100),
                concurrent=payload.get("concurrent", True), m=payload.get("m", 16),
                ef_construction=payload.get("ef_construction", 64), ef_search=payload.get("ef_search", 40),
            )
        except Exception as error:
            repo.patch_job_payload(job_id, {"stage": "failed", "error": str(error)})
            raise
        current = dict((repo.get_job(job_id) or fresh).get("payload") or payload)
        if current.get("abort_requested") and result.get("created"):
            # The heartbeat must outlive the drop: DROP INDEX CONCURRENTLY can
            # outlast the lease, and a recovered job would be double-claimed.
            dropped = bool(repo.drop_embedding_index(
                result.get("index") or payload.get("index"),
                concurrent=bool(payload.get("concurrent", True)),
            ))
            updated = repo.patch_job_payload(job_id, {
                "stage": "aborted", "progress": 100, "dropped": dropped,
                "finished_at": time.time()})
            return (updated or {}).get("payload") or current
        repo.patch_job_payload(job_id, {
            "stage": "done", "progress": 100, "finished_at": time.time(),
            "index_report": result})
        return result
    finally:
        stop.set()
        beat.join(timeout=1.0)


def _prune(
    app: Any,
    now: float,
    retention_days: float,
    report: MaintenanceReport,
    idempotency_ttl: float,
) -> None:
    """Drop old events, finished jobs, expired idempotency rows and approvals."""

    # #55: an approval window is the promise the person saw, so it lapses on
    # time rather than waiting for a request to notice it is late.
    expire_approvals = getattr(app.repo, "expire_memory_approvals", None)
    if expire_approvals is not None:
        report.approvals_expired = int(expire_approvals(now) or 0)
    # #235: the idempotency window is its own TTL, so it is pruned even when
    # the event-retention window is switched off.
    prune_idempotency = getattr(app.repo, "prune_idempotency", None)
    if prune_idempotency is not None:
        report.idempotency_pruned = int(
            prune_idempotency(now - float(idempotency_ttl or 0.0)) or 0
        )
    if retention_days <= 0:
        return
    cutoff = now - retention_days * 86400.0
    prune_events = getattr(app.repo, "prune_events", None)
    prune_jobs = getattr(app.repo, "prune_jobs", None)
    prune_traces = getattr(app.repo, "prune_turn_traces", None)
    prune_records = getattr(app.repo, "prune_turn_records", None)
    prune_retrievals = getattr(app.repo, "prune_turn_retrievals", None)
    if prune_events is not None:
        report.events_pruned = int(
            prune_events(cutoff, keep_types=RETAINED_EVENT_TYPES) or 0
        )
    if prune_jobs is not None:
        report.jobs_pruned = int(prune_jobs(cutoff) or 0)
    if prune_traces is not None:
        report.traces_pruned = int(prune_traces(cutoff) or 0)
    if prune_records is not None:
        report.records_pruned = int(prune_records(cutoff) or 0)
    if prune_retrievals is not None:
        report.retrievals_pruned = int(prune_retrievals(cutoff) or 0)


def run_maintenance(
    app: Any,
    *,
    now: Optional[float] = None,
    half_life: float = DEFAULT_HALF_LIFE,
    min_age_days: float = 14.0,
    consolidate: bool = True,
    retention_days: Optional[float] = None,
    idempotency_ttl: Optional[float] = None,
) -> MaintenanceReport:
    """Run one maintenance pass over every active relic."""

    now = app.now() if now is None else now
    report = MaintenanceReport()
    memories = app.repo.list_memories(include_all=False)
    if retention_days is None:
        retention_days = getattr(app, "retention_days", 90.0)
    if idempotency_ttl is None:
        # #235 review F5: honour a config the caller attached to the app
        # before falling back to the environment.
        attached = getattr(getattr(app, "config", None), "idempotency_ttl", None)
        if attached is not None:
            idempotency_ttl = attached
        else:
            from .config import Config

            idempotency_ttl = Config.from_env().idempotency_ttl

    report.scanned = len(memories)
    groups: Dict[Tuple[str, str], List[Memory]] = {}
    for memory in memories:
        if memory.meta.get("pinned"):
            report.pinned_skipped += 1
            continue

        before = memory.importance
        decay_memory(memory, now, half_life)
        if memory.importance != before:
            report.decayed += 1
            app.repo.save_memory(memory)

        if consolidate:
            # Scope is part of the cluster key: a recap is visible exactly
            # where its sources were, and merging across scopes would file the
            # summary somewhere its content never belonged. Without the
            # explicit ``scope`` the derivation defaults a summary to
            # ``character``, which is how a maintenance pass after a scoped
            # erase used to repopulate the erased scope (#466).
            key = (
                str(memory.meta.get("character_id") or ""),
                memory.branch_id,
                memory_scope(memory),
                str(memory_scope_id(memory) or ""),
            )
            groups.setdefault(key, []).append(memory)

    if consolidate:
        for (character_id, branch_id, scope, scope_id), group in sorted(
            groups.items()
        ):
            for cluster in _cluster(group, now, min_age_days):
                summary = new_memory(
                    "event",
                    _summary_text(cluster),
                    importance=min(
                        0.95, max(memory.importance for memory in cluster) + 0.05
                    ),
                    confidence=0.9,
                    created_at=now,
                    branch_id=branch_id,
                    source_turn=max(memory.source_turn for memory in cluster),
                    source_id=None,
                    meta={
                        "character_id": character_id,
                        "user_id": cluster[0].meta.get("user_id"),
                        "scope": scope,
                        "scope_id": scope_id or None,
                        "consolidated_from": [memory.id for memory in cluster],
                    },
                )
                app.repo.save_memory(summary)
                for memory in cluster:
                    memory.meta["consolidated_into"] = summary.id
                    app.repo.save_memory(memory)

                report.summaries_created += 1
                report.consolidation_sources += len(cluster)
                app.repo.append_event(
                    {
                        "type": "memory.consolidated",
                        "payload": {
                            "summary_id": summary.id,
                            "source_ids": [memory.id for memory in cluster],
                            "branch_id": branch_id,
                        },
                        "session_id": None,
                        "created_at": now,
                    }
                )

    _backfill_embeddings(app, app.repo.list_memories(include_all=False), report)
    report.tombstones_purged = _purge_expired_tombstones(app, now)
    _prune(
        app, now, float(retention_days or 0.0), report, float(idempotency_ttl or 0.0)
    )

    if (
        report.decayed
        or report.summaries_created
        or report.embeddings_backfilled
        or report.events_pruned
        or report.jobs_pruned
        or report.tombstones_purged
        or report.idempotency_pruned
        or report.approvals_expired
    ):
        app.repo.append_event(
            {
                "type": "maintenance.applied",
                "payload": report.to_dict(),
                "session_id": None,
                "created_at": now,
            }
        )
    return report


def enqueue_maintenance(
    app: Any,
    *,
    delay: float = 0.0,
    recurring_interval: Optional[float] = None,
    tenant_id: str = "default",
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Seed a maintenance job on the durable queue."""

    current = time.time() if now is None else now
    try:
        from .jobs import JobQueue
    except ImportError as error:  # pragma: no cover - packaging guard
        raise ApiError(500, "internal_error", f"job queue unavailable: {error}")

    payload: Dict[str, Any] = {}
    if recurring_interval is not None:
        payload["recurring_interval"] = max(60.0, float(recurring_interval))
    return JobQueue(app.repo).enqueue(
        "maintenance.tick",
        payload,
        tenant_id=tenant_id,
        delay=max(0.0, delay),
        now=current,
    )
