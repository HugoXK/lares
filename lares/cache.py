"""An in-process cache for embedding vectors and retrieval results (#59 / P56).

Two layers, one key type. A :class:`CacheKey` cannot be built without a tenant,
so a key that crosses tenants cannot be *constructed*. The retrieval layer adds
a per-tenant epoch: a content write bumps that tenant's epoch and every retrieval
entry keyed with the old epoch becomes unreachable, while another tenant's
entries stay warm. Invalidation is in-process only; the shared tier and
cross-process invalidation are the next card.

The layer is process-local and bounded: ``LARES_CACHE_ENTRIES`` caps the entry
count, ``LARES_CACHE_TTL`` the lifetime in seconds, and ``LARES_CACHE_EMBEDDINGS``
switches the layer off without a code change. The two knobs are asymmetric on
purpose: ``ENTRIES=0`` caches nothing while ``TTL=0`` never expires an entry.
Eviction is LRU, and concurrent misses for the same texts collapse into one
provider call (a stampede would otherwise cost exactly what the cache is meant
to save) that every waiter receives.

Known limit of this slice: the tenant comes from the request context, so paths
that run off-context — async extraction and the worker's embedding backfill —
fall back to the ``default`` tenant. That still cannot serve one tenant's entry
to another (the key is not the request's), but their entries are shared between
off-context callers. Propagating the owning tenant is the next slice's job.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Optional, Tuple

#: Where the layers are named in metrics.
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
    tenant: str,
    character_id: str,
    branch: str,
    query: str,
    *,
    index_version: int = 0,
    k: int = 4,
    max_chars: int = 800,
    reader: str = "",
) -> str:
    """``sha256`` of everything that changes a retrieval result.

    The tenant is the first field for the same reason it is a separate field on
    :class:`CacheKey`; ``index_version`` is the tenant epoch from
    :meth:`Cache.index_version`, so a write retires the entries it invalidates.

    ``reader`` names who is asking: the scope set plus the conversation and user
    ids a read was narrowed to (#457). Two readers asking the same words get
    different entries, so a pool cached for one cannot answer for another; the
    empty string is the readerless read, which sees the character, profile and
    world only.

    The digest deliberately carries no clock reading: an entry's staleness is
    bounded by its TTL (``CacheConfig.ttl`` / ``LARES_CACHE_TTL``), so a hit can
    serve an order at most one TTL old and never longer. A time-bucketed key
    would bound drift by the bucket instead and make the TTL unobservable.
    """

    material = "\x00".join(
        [
            str(tenant),
            str(character_id),
            str(branch),
            (query or "").strip(),
            str(int(index_version)),
            str(int(k)),
            str(int(max_chars)),
            str(reader),
        ]
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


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


class SingleFlightFailure(RuntimeError):
    """A leader's failure, re-raised in a waiter without counting as a miss."""

    def __init__(self, cause: Any) -> None:
        super().__init__(str(cause) or cause.__class__.__name__)
        self.cause = cause


class SingleFlight:
    """Collapse concurrent misses for one key into a single computation.

    The leader's outcome (value or exception) is published in one slot that
    every waiter reads; the slot is removed as soon as the leader is done and
    the last waiter has read it, so a flight that nobody waits on leaves
    nothing behind. Waiters never re-run the factory and never pop the result
    out from under each other.

    A waiter holds the slot *object* it registered against, not the key: while
    it sleeps the key may be taken over by a newer flight for the same key, and
    reading the key again would hand the waiter the newer flight's outcome — or
    nothing at all, which used to look like a provider failure and could open
    the embedding breaker. Cleanup is identity-checked for the same reason, so
    an older waiter cannot delete a newer flight's slot. ``lock_factory`` exists
    so a test can hold a thread between waking and reading; production never
    passes it.
    """

    def __init__(
        self,
        *,
        lock_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._guard = (lock_factory or threading.Lock)()
        self._waiting: Dict[Hashable, threading.Event] = {}
        self._slots: Dict[Hashable, Dict[str, Any]] = {}

    def _clear(self, key: Hashable, slot: Dict[str, Any]) -> None:
        """Drop ``key`` only when it still names ``slot`` (never a newer flight)."""

        if self._slots.get(key) is slot:
            self._slots.pop(key, None)

    def _publish(
        self, key: Hashable, slot: Dict[str, Any], *, ok: bool, value: Any, error: Any
    ) -> None:
        self._waiting.pop(key, None)
        slot.update({"done": True, "ok": ok, "value": value, "error": error})
        if slot["waiters"] == 0:
            self._clear(key, slot)

    def run(self, key: Hashable, factory: Callable[[], Any]) -> Any:
        with self._guard:
            event = self._waiting.get(key)
            if event is None:
                event = threading.Event()
                slot: Dict[str, Any] = {
                    "waiters": 0,
                    "done": False,
                    "ok": False,
                    "value": None,
                    "error": None,
                }
                self._waiting[key] = event
                self._slots[key] = slot
                leader = True
            else:
                leader = False
                # Capture the slot this waiter belongs to while the guard is
                # held: a newer flight for the same key may replace the mapping
                # before this thread wakes up.
                slot = self._slots[key]
                slot["waiters"] += 1
        if not leader:
            event.wait()
            with self._guard:
                ok, value, error = slot["ok"], slot["value"], slot["error"]
                slot["waiters"] -= 1
                if slot["done"] and slot["waiters"] == 0:
                    self._clear(key, slot)
            if ok:
                return value
            raise SingleFlightFailure(error)
        try:
            value = factory()
        except BaseException as error:
            # Publish *and* wake inside the guard: the window between dropping
            # ``_waiting[key]`` and ``event.set()`` is the window in which a
            # caller could start a second factory call while the result of this
            # one was already computed. One critical section closes it.
            with self._guard:
                self._publish(key, slot, ok=False, value=None, error=error)
                event.set()
            raise
        with self._guard:
            self._publish(key, slot, ok=True, value=value, error=None)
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
    """The layers, constructed once per :class:`~lares.service.App`."""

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
        # A tenant's epoch is part of every retrieval key, so bumping one
        # number retires that tenant's entries without walking the LRU and
        # without touching any other tenant's warm entries.
        self._epochs: Dict[str, int] = {}
        self._epoch_lock = threading.Lock()

    def layer(self, name: str) -> CacheLayer:
        if name == EMBEDDINGS:
            return self.embeddings
        if name == RETRIEVAL:
            return self.retrieval
        raise ValueError(f"unknown cache layer '{name}'")

    def index_version(self, tenant: str) -> int:
        """The current epoch for ``tenant``; part of every retrieval digest."""

        with self._epoch_lock:
            return self._epochs.get(str(tenant), 0)

    def invalidate_tenant(self, tenant: str) -> int:
        """Retire ``tenant``'s retrieval entries; return the new epoch."""

        with self._epoch_lock:
            epoch = self._epochs.get(str(tenant), 0) + 1
            self._epochs[str(tenant)] = epoch
            return epoch

    def stats(self) -> Dict[str, Any]:
        return {
            self.embeddings.layer: self.embeddings.stats().as_dict(),
            self.retrieval.layer: self.retrieval.stats().as_dict(),
        }

    def reset(self) -> None:
        self.embeddings.invalidate()
        self.retrieval.invalidate()
        with self._epoch_lock:
            self._epochs.clear()


def cache_report(cache: Cache, tenant: str) -> Dict[str, Any]:
    """A text-free view of both layers for one tenant (#620).

    ``Cache.stats()`` is already text-free; this adds the tenant, its current
    epoch and the configured TTL, so an operator can answer "is the cache
    working, how big is it, and how old may a hit be" without the Prometheus
    endpoint. Counters are process-local: a fresh CLI process honestly reports
    zeros rather than scraping another process's memory.
    """

    name = str(tenant or "default")
    layers: Dict[str, Any] = {}
    for layer, values in cache.stats().items():
        layers[layer] = dict(values, ttl=cache.config.ttl)
    return {
        "tenant": name,
        "index_version": cache.index_version(name),
        "layers": layers,
    }
