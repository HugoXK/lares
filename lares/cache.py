"""In-process caches for embeddings and retrieval results (#59 / P56).

Two layers, one key type. A :class:`CacheKey` cannot be built without a tenant,
so the cheapest mistake this module could make — a key that crosses tenants —
is unrepresentable rather than a test that has to catch it.

Both layers are process-local and bounded: the size cap and TTL come from the
environment, eviction is LRU, and concurrent misses for the same key collapse
into one provider call (a stampede would otherwise cost exactly what the cache
is meant to save). Invalidation is a per-tenant revision counter bumped by
every memory write this process performs; a retrieval key includes the revision
for its tenant, so the next read after a write is a miss and another tenant's
entries are untouched. Cross-process invalidation is explicitly out of scope:
it arrives with the shared tier, not before.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Optional, Tuple

#: Where the layers are named in metrics and in ``lares audit cache``.
EMBEDDINGS = "embeddings"
RETRIEVAL = "retrieval"

DEFAULT_ENTRIES = 512
DEFAULT_TTL_SECONDS = 300.0


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    return max(0, int(_env_float(name, float(default))))


@dataclass(frozen=True)
class CacheKey:
    """A tenant-scoped key: ``(tenant, kind, digest)``.

    ``digest`` is the layer's own hash of whatever identifies the entry. The
    tenant is a separate field, not mixed into the digest, so a key built for
    the wrong layer cannot collide by accident.
    """

    tenant: str
    kind: str
    digest: str

    def __post_init__(self) -> None:
        if not str(self.tenant or "").strip():
            raise ValueError("cache keys must be tenant-scoped")
        if not str(self.kind or "").strip():
            raise ValueError("cache keys must name a layer")
        if not str(self.digest or "").strip():
            raise ValueError("cache keys need a digest")

    @property
    def series(self) -> str:
        """The metrics label for this key's layer."""

        return self.kind


def embedding_digest(model_version: str, text: str) -> str:
    """``sha256(model_version || normalized_text)`` — never the raw text."""

    material = f"{model_version}\x00{(text or '').strip()}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def retrieval_digest(
    *,
    character_id: str,
    branch: str,
    query: str,
    k: int,
    max_chars: int,
    revision: int,
    as_of: float = 0.0,
) -> str:
    """Hash everything that changes a ranking, plus the tenant's revision.

    ``revision`` is what makes a write visible: the next read after a write
    hashes differently, so it cannot be served a stale ranking. ``as_of`` is
    bucketed to the minute because a relic scheduled for the future must not be
    recalled from a cache filled before its window opened; a finer key would
    make every turn a miss, and no bucket at all would serve a future relic.
    """

    material = "\x00".join(
        [
            str(character_id),
            str(branch),
            (query or "").strip(),
            str(int(k)),
            str(int(max_chars)),
            str(int(revision)),
            str(int(float(as_of) // 60)),
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CacheConfig:
    entries: int = DEFAULT_ENTRIES
    ttl: float = DEFAULT_TTL_SECONDS
    embeddings: bool = True
    retrieval: bool = True

    @classmethod
    def from_env(cls) -> "CacheConfig":
        return cls(
            entries=_env_int("LARES_CACHE_ENTRIES", DEFAULT_ENTRIES),
            ttl=max(0.0, _env_float("LARES_CACHE_TTL", DEFAULT_TTL_SECONDS)),
            embeddings=_env_flag("LARES_CACHE_EMBEDDINGS", True),
            retrieval=_env_flag("LARES_CACHE_RETRIEVAL", True),
        )


@dataclass
class CacheStats:
    layer: str
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    size: int = 0
    oldest_age: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total else 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "layer": self.layer,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "evictions": self.evictions,
            "size": self.size,
            "oldest_age": round(self.oldest_age, 3),
        }


class LruCache:
    """A bounded, TTL'd LRU. Thread-safe; no external dependency.

    ``clock`` defaults to ``time.monotonic`` so a wall-clock jump cannot retire
    a fresh entry, and lets tests drive expiry without sleeping.
    """

    def __init__(
        self,
        max_entries: int,
        ttl: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max(0, int(max_entries))
        self.ttl = max(0.0, float(ttl))
        self._clock = clock
        self._lock = threading.Lock()
        self._values: "OrderedDict[Hashable, Tuple[float, Any]]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _expired(self, stored_at: float, now: float) -> bool:
        return self.ttl > 0 and (now - stored_at) >= self.ttl

    def get(self, key: Hashable) -> Optional[Any]:
        now = self._clock()
        with self._lock:
            entry = self._values.get(key)
            if entry is None:
                self.misses += 1
                return None
            stored_at, value = entry
            if self._expired(stored_at, now):
                del self._values[key]
                self.evictions += 1
                self.misses += 1
                return None
            self._values.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: Hashable, value: Any) -> None:
        if self.max_entries == 0:
            return
        now = self._clock()
        with self._lock:
            self._values[key] = (now, value)
            self._values.move_to_end(key)
            while len(self._values) > self.max_entries:
                self._values.popitem(last=False)
                self.evictions += 1

    def invalidate(self) -> None:
        with self._lock:
            self._values.clear()

    def stats(self, layer: str) -> CacheStats:
        now = self._clock()
        with self._lock:
            oldest = 0.0
            if self._values:
                oldest = max(0.0, now - next(iter(self._values.values()))[0])
            size = len(self._values)
            return CacheStats(
                layer=layer,
                hits=self.hits,
                misses=self.misses,
                evictions=self.evictions,
                size=size,
                oldest_age=oldest,
            )


class SingleFlight:
    """Collapse concurrent misses for one key into a single computation."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._waiting: Dict[Hashable, threading.Event] = {}
        self._results: Dict[Hashable, Tuple[bool, Any]] = {}

    def run(self, key: Hashable, factory: Callable[[], Any]) -> Any:
        with self._guard:
            event = self._waiting.get(key)
            if event is None:
                event = threading.Event()
                self._waiting[key] = event
                leader = True
            else:
                leader = False
        if not leader:
            event.wait()
            with self._guard:
                ok, value = self._results.pop(key, (False, None))
            if ok:
                return value
            raise RuntimeError("single-flight leader failed")
        try:
            value = factory()
        except BaseException:
            with self._guard:
                self._waiting.pop(key, None)
                self._results[key] = (False, None)
            event.set()
            raise
        with self._guard:
            self._waiting.pop(key, None)
            self._results[key] = (True, value)
        event.set()
        return value


class CacheLayer:
    """One named layer: storage, single-flight, metrics and counters."""

    def __init__(
        self,
        layer: str,
        config: CacheConfig,
        *,
        enabled: bool = True,
        metrics: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.layer = layer
        self.config = config
        self.enabled = bool(enabled)
        self.metrics = metrics
        self.store = LruCache(config.entries, config.ttl, clock=clock)
        self._flight = SingleFlight()

    # ------------------------------------------------------------- internals
    def _count(self, name: str) -> None:
        if self.metrics is not None:
            self.metrics.inc(f"lares_cache_{name}_total", labels={"layer": self.layer})

    def get(self, key: CacheKey) -> Optional[Any]:
        if not self.enabled:
            return None
        value = self.store.get(str(key))
        if value is None:
            self._count("misses")
            return None
        self._count("hits")
        return value

    def put(self, key: CacheKey, value: Any) -> None:
        if not self.enabled:
            return
        before = self.store.evictions
        self.store.put(str(key), value)
        if self.store.evictions > before:
            self._count("evictions")

    def flight(self, key: Hashable, factory: Callable[[], Any]) -> Any:
        """Run ``factory`` once for every concurrent caller naming ``key``.

        Used by a layer whose miss has to be filled with one call rather than
        one per key (a batched embedding request, for instance).
        """

        return self._flight.run(key, factory)

    def get_or_compute(self, key: CacheKey, factory: Callable[[], Any]) -> Any:
        """Return the cached value, or compute it once even under contention."""

        if not self.enabled:
            return factory()
        cached = self.get(key)
        if cached is not None:
            return cached

        def compute() -> Any:
            # A second look inside the flight: another leader may have stored
            # the value between our miss and our turn.
            again = self.get(key)
            if again is not None:
                return again
            value = factory()
            self.put(key, value)
            return value

        return self._flight.run(str(key), compute)

    def invalidate(self) -> None:
        self.store.invalidate()

    def stats(self) -> CacheStats:
        return self.store.stats(self.layer)


class Cache:
    """The two layers plus the per-tenant revision counters."""

    def __init__(
        self,
        config: Optional[CacheConfig] = None,
        *,
        metrics: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or CacheConfig.from_env()
        self.embeddings = CacheLayer(
            EMBEDDINGS,
            self.config,
            enabled=self.config.embeddings,
            metrics=metrics,
            clock=clock,
        )
        self.retrieval = CacheLayer(
            RETRIEVAL,
            self.config,
            enabled=self.config.retrieval,
            metrics=metrics,
            clock=clock,
        )
        self._revision_lock = threading.Lock()
        self._revisions: Dict[str, int] = {}

    def layer(self, name: str) -> CacheLayer:
        if name == EMBEDDINGS:
            return self.embeddings
        if name == RETRIEVAL:
            return self.retrieval
        raise ValueError(f"unknown cache layer '{name}'")

    def revision(self, tenant: str) -> int:
        with self._revision_lock:
            return self._revisions.get(str(tenant), 0)

    def invalidate_tenant(self, tenant: str) -> int:
        """Bump a tenant's revision: its retrieval keys stop matching.

        Only that tenant's revision moves, so another tenant's warm entries are
        untouched — the cache is shared but the invalidation is not.
        """

        with self._revision_lock:
            value = self._revisions.get(str(tenant), 0) + 1
            self._revisions[str(tenant)] = value
            return value

    def stats(self) -> Dict[str, Any]:
        return {
            layer.layer: layer.stats().as_dict()
            for layer in (self.embeddings, self.retrieval)
        }

    def reset(self) -> None:
        self.embeddings.invalidate()
        self.retrieval.invalidate()
        with self._revision_lock:
            self._revisions.clear()
