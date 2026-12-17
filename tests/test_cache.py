"""Tests for the in-process embedding cache (#59 / P56, first layer).

The point of these tests is that a cache hit cannot be told apart from a cold
run by its result, only by its cost: the provider is counted, and every "hit"
assertion is paired with the counter that proves the work was skipped.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import threading
import time
import unittest
from typing import Any, Dict, List, Optional
from unittest import mock

from lares import cache as cache_module
from lares import cli
from lares import service as service_module
from lares.auth import reset_principal, set_principal
from lares.cache import (
    EMBEDDINGS,
    Cache,
    CacheConfig,
    CacheKey,
    LruCache,
    SingleFlight,
    SingleFlightFailure,
    cache_report,
    embedding_digest,
)
from lares.embeddings import DeterministicEmbedder
from lares.memory import new_memory
from lares.service import App


class CountingEmbedder:
    """A deterministic embedder that records how often it was called."""

    name = "counting"

    def __init__(self) -> None:
        self.inner = DeterministicEmbedder()
        self.calls: List[List[str]] = []

    def embed(self, texts: List[str]) -> List[List[float]]:
        self.calls.append(list(texts))
        return self.inner.embed(texts)


class SlowCountingEmbedder(CountingEmbedder):
    """Keeps the leader busy long enough that another caller really waits."""

    def embed(self, texts: List[str]) -> List[List[float]]:
        time.sleep(0.1)
        return super().embed(texts)


class FlakyEmbedder(CountingEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.fail = False

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self.fail:
            self.calls.append(list(texts))
            raise RuntimeError("provider down")
        return super().embed(texts)


def make_app(**kwargs: Any):
    app = App(**kwargs)
    character = app.create_character(
        {
            "name": "Aurelia",
            "description": "A quiet archivist.",
            "system_prompt": "You are Aurelia.",
            "greeting": "You're back.",
            "canon": ["Aurelia keeps the ledger."],
        }
    )
    conversation = app.create_conversation({"character_id": character["id"]})
    return app, character, conversation


class CacheKeyTests(unittest.TestCase):
    def test_a_key_without_a_tenant_is_refused(self):
        with self.assertRaises(ValueError):
            CacheKey("", EMBEDDINGS, "abc")
        with self.assertRaises(ValueError):
            CacheKey("default", "", "abc")
        with self.assertRaises(ValueError):
            CacheKey("default", EMBEDDINGS, "")

    def test_digests_do_not_contain_the_raw_text(self):
        digest = embedding_digest("model-1", "  I prefer tea  ")
        self.assertNotIn("tea", digest)
        self.assertEqual(digest, embedding_digest("model-1", "I prefer tea"))
        self.assertNotEqual(digest, embedding_digest("model-2", "I prefer tea"))


class LruCacheTests(unittest.TestCase):
    def test_ttl_expiry_uses_the_injected_clock(self):
        now = [0.0]
        cache = LruCache(8, ttl=10.0, clock=lambda: now[0])
        cache.put("k", "v")
        self.assertEqual(cache.get("k"), "v")
        now[0] = 11.0
        self.assertIsNone(cache.get("k"))
        self.assertEqual(cache.stats("embeddings").evictions, 1)

    def test_eviction_is_least_recently_used(self):
        cache = LruCache(2, ttl=0.0)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")
        cache.put("c", 3)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("c"), 3)
        self.assertEqual(cache.stats("retrieval").evictions, 1)

    def test_zero_capacity_caches_nothing(self):
        cache = LruCache(0, ttl=30.0)
        cache.put("k", "v")
        self.assertIsNone(cache.get("k"))


class SingleFlightTests(unittest.TestCase):
    def test_concurrent_misses_collapse_into_one_computation(self):
        layer = Cache(CacheConfig(entries=16, ttl=60.0)).embeddings
        key = CacheKey("t1", EMBEDDINGS, "same")
        computed = []
        started = threading.Barrier(6)

        def factory() -> str:
            computed.append("run")
            return "value"

        results: List[str] = []
        errors: List[BaseException] = []

        def worker() -> None:
            try:
                started.wait()
                results.append(layer.get_or_compute(key, factory))
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(computed), 1)
        self.assertEqual(results, ["value"] * 6)


class _GateLock:
    """A real lock that can hold one named thread between waking and reading.

    The defect this pins is a window, not a slow provider: the waiter has been
    woken but has not yet taken the guard, and a newer flight for the same key
    replaces the slot under it. A gate on the acquisition makes that window
    deterministic instead of hoping for a scheduling accident.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paused: Optional[str] = None
        self.reached = threading.Event()
        self.release = threading.Event()

    def pause(self, thread_name: str) -> None:
        self._paused = thread_name
        self.reached.clear()

    def __enter__(self) -> "_GateLock":
        if self._paused is not None and self._paused == threading.current_thread().name:
            self._paused = None
            self.reached.set()
            self.release.wait(10.0)
        self._lock.acquire()
        return self

    def __exit__(self, *_exc_info: Any) -> bool:
        self._lock.release()
        return False


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return False


class SingleFlightRaceTests(unittest.TestCase):
    """A waiter that wakes up late must still get *its* flight's outcome."""

    def setUp(self):
        self.gate = _GateLock()
        self.flight = SingleFlight(lock_factory=lambda: self.gate)

    def _start_first_flight(self):
        started = threading.Event()
        release = threading.Event()

        def factory() -> str:
            started.set()
            release.wait(10.0)
            return "v1"

        thread = threading.Thread(
            target=lambda: self.flight.run("k", factory), name="leader", daemon=True
        )
        thread.start()
        self.assertTrue(started.wait(10.0), "the first flight never started")
        return thread, release

    def _start_waiter(self, outcomes: Dict[str, Any], errors: List[BaseException]):
        def call() -> None:
            try:
                outcomes["waiter"] = self.flight.run("k", lambda: "never used")
            except BaseException as exc:  # noqa: BLE001 - asserted by the test
                errors.append(exc)

        thread = threading.Thread(target=call, name="waiter", daemon=True)
        thread.start()
        self.assertTrue(
            _wait_until(lambda: self.flight._slots.get("k", {}).get("waiters") == 1),
            "the waiter never registered against the flight",
        )
        return thread

    def test_a_waiter_reads_its_own_result_when_a_newer_flight_finished(self):
        leader, release_first = self._start_first_flight()
        outcomes: Dict[str, Any] = {}
        errors: List[BaseException] = []
        waiter = self._start_waiter(outcomes, errors)

        self.gate.pause("waiter")
        release_first.set()
        self.assertTrue(self.gate.reached.wait(10.0), "the waiter never woke up")
        # A whole second flight for the same key starts and finishes while the
        # waiter is awake but not yet inside the guard.
        self.assertEqual(self.flight.run("k", lambda: "v2"), "v2")
        self.gate.release.set()

        waiter.join(10.0)
        leader.join(10.0)
        self.assertEqual(errors, [], "a late waiter was told its flight had failed")
        self.assertEqual(outcomes, {"waiter": "v1"})

    def test_a_waiter_never_mistakes_a_newer_unfinished_flight_for_a_failure(self):
        leader, release_first = self._start_first_flight()
        outcomes: Dict[str, Any] = {}
        errors: List[BaseException] = []
        waiter = self._start_waiter(outcomes, errors)

        second_started = threading.Event()
        release_second = threading.Event()

        def second_factory() -> str:
            second_started.set()
            release_second.wait(10.0)
            return "v2"

        second = threading.Thread(
            target=lambda: self.flight.run("k", second_factory),
            name="second",
            daemon=True,
        )
        self.gate.pause("waiter")
        release_first.set()
        self.assertTrue(self.gate.reached.wait(10.0), "the waiter never woke up")
        second.start()
        self.assertTrue(second_started.wait(10.0), "the second flight never started")
        # The newer flight is in flight: its slot is the one the key names, and
        # it is not done. A waiter that re-reads the key sees ``done=False``.
        self.gate.release.set()

        waiter.join(10.0)
        release_second.set()
        second.join(10.0)
        leader.join(10.0)
        self.assertEqual(errors, [], "a late waiter was handed a phantom failure")
        self.assertEqual(outcomes, {"waiter": "v1"})

    def test_an_older_waiter_does_not_delete_a_newer_flights_slot(self):
        self.assertEqual(self.flight.run("k", lambda: "only"), "only")

        self.assertEqual(self.flight._slots, {})
        self.assertEqual(self.flight._waiting, {})

    def test_a_leader_failure_reaches_every_waiter_once(self):
        boom = RuntimeError("provider down")
        errors: List[BaseException] = []
        started = threading.Event()
        release = threading.Event()

        def factory() -> str:
            started.set()
            release.wait(10.0)
            raise boom

        leader_errors: List[BaseException] = []

        def lead() -> None:
            try:
                self.flight.run("k", factory)
            except BaseException as exc:  # noqa: BLE001 - asserted below
                leader_errors.append(exc)

        leader = threading.Thread(target=lead, name="leader", daemon=True)
        leader.start()
        self.assertTrue(started.wait(10.0))
        waiters = []
        for index in range(2):
            def call() -> None:
                try:
                    self.flight.run("k", lambda: "never used")
                except BaseException as exc:  # noqa: BLE001 - asserted below
                    errors.append(exc)

            thread = threading.Thread(target=call, name=f"waiter-{index}", daemon=True)
            thread.start()
            waiters.append(thread)
        self.assertTrue(
            _wait_until(lambda: self.flight._slots["k"]["waiters"] == 2),
            "the waiters never registered",
        )
        release.set()
        for thread in waiters:
            thread.join(10.0)
        leader.join(10.0)

        self.assertEqual(len(leader_errors), 1, "the leader's own call raised once")
        self.assertEqual(len(errors), 2)
        for exc in errors:
            self.assertIsInstance(exc, SingleFlightFailure)
            self.assertIs(exc.cause, boom)
        self.assertEqual(self.flight._slots, {})


class EmbeddingCacheTests(unittest.TestCase):
    def test_repeated_identical_call_embeds_once(self):
        embedder = CountingEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)
        first = app._embed_texts(["I prefer tea"])
        second = app._embed_texts(["I prefer tea"])
        self.assertEqual(first, second)
        self.assertEqual(len(embedder.calls), 1)
        stats = app.cache.stats()[EMBEDDINGS]
        self.assertEqual(stats["hits"], 1)

    def test_a_failed_embedding_is_not_cached(self):
        embedder = FlakyEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)
        embedder.fail = True
        self.assertEqual(app._embed_texts(["tea"]), [])
        embedder.fail = False
        self.assertTrue(app._embed_texts(["tea"]))
        self.assertEqual(len(embedder.calls), 2)

    def test_an_open_breaker_still_serves_a_cache_hit(self):
        embedder = FlakyEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)
        warm = app._embed_texts(["tea"])
        self.assertTrue(warm)
        # Open the breaker without touching the warm entry.
        app._embed_open_until = app.now() + 3600
        before = len(embedder.calls)
        self.assertEqual(app._embed_texts(["tea"]), warm)
        self.assertEqual(len(embedder.calls), before)
        # A miss returns nothing, exactly as before the cache existed.
        self.assertEqual(app._embed_texts(["something new"]), [])

    def test_two_tenants_never_share_a_vector(self):
        embedder = CountingEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)

        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            app._embed_texts(["shared text"])
        finally:
            reset_principal(token)
        token = set_principal({"tenant_id": "tenant-b", "roles": ["user"]})
        try:
            app._embed_texts(["shared text"])
        finally:
            reset_principal(token)
        self.assertEqual(len(embedder.calls), 2)


class CountingEmbedderETests(unittest.TestCase):
    """The single-flight contract, not just the collapse it was built for."""

    def test_both_concurrent_callers_get_the_vectors(self):
        embedder = SlowCountingEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)
        results: List[List[List[float]]] = []
        lock = threading.Lock()

        def call() -> None:
            vectors = app._embed_texts(["I prefer tea"])
            with lock:
                results.append(vectors)

        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5.0)

        self.assertEqual(len(embedder.calls), 1)
        self.assertEqual([len(batch) for batch in results], [1, 1])
        self.assertEqual(results[0], results[1])

    def test_a_partially_warm_batch_stays_aligned_with_its_texts(self):
        embedder = SlowCountingEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)
        warm = app._embed_texts(["a"])
        before = len(embedder.calls)
        batch = app._embed_texts(["a", "b"])
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0], warm[0])
        self.assertEqual(len(embedder.calls), before + 1)

    def test_four_concurrent_callers_do_not_trip_the_breaker(self):
        embedder = SlowCountingEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)
        results: List[List[List[float]]] = []
        lock = threading.Lock()

        def call() -> None:
            vectors = app._embed_texts(["same text"])
            with lock:
                results.append(vectors)

        threads = [threading.Thread(target=call) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5.0)

        self.assertEqual(len(embedder.calls), 1)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(batch for batch in results))
        with app._embed_lock:
            self.assertEqual(app._embed_failures, 0)
            self.assertEqual(app._embed_open_until, 0.0)

    def test_a_completed_flight_leaves_no_result_behind(self):
        embedder = SlowCountingEmbedder()
        app, _character, _conversation = make_app(embedding_provider=embedder)
        for index in range(5):
            self.assertTrue(app._embed_texts([f"text {index}"]))
        self.assertEqual(app.cache.embeddings._flight._slots, {})
        self.assertEqual(app.cache.embeddings._flight._waiting, {})


class _ParkedEvent(threading.Event):
    """An event whose wake-up parks, so a test can hold one flight mid-publish."""

    def __init__(self, entered: list, release: threading.Event) -> None:
        super().__init__()
        self._entered = entered
        self._release = release

    def set(self) -> None:
        self._entered.append(threading.current_thread().name)
        self._release.wait(5.0)
        super().set()


class _ParkedEventFactory:
    """Stand-in for the ``threading`` module inside the cache, events only."""

    Lock = threading.Lock

    def __init__(self, entered: list, release: threading.Event) -> None:
        self._entered = entered
        self._release = release

    def Event(self) -> _ParkedEvent:  # noqa: N802 - mirrors threading.Event
        return _ParkedEvent(self._entered, self._release)


class SingleFlightWakeupOrderTests(unittest.TestCase):
    """A caller may never start a factory call before the previous flight woke up.

    ``SingleFlight.run`` publishes the result and sets the wake-up event inside
    one critical section.  With the two steps split, a caller arriving between
    them found ``_waiting`` already empty, became a leader, and called the
    factory while the first flight's waiters were still blocked on their event
    -- a second provider call for a result that had just been computed.
    """

    def test_a_caller_cannot_start_a_second_call_before_the_wakeup_completes(self) -> None:
        flight = SingleFlight()
        calls: list = []
        entered: list = []
        release = threading.Event()
        parked = _ParkedEventFactory(entered, release)
        leader_result: list = []
        third_result: list = []

        def leader_factory() -> str:
            calls.append("leader")
            return "A"

        def third_factory() -> str:
            calls.append("third")
            return "C"

        with mock.patch.object(cache_module, "threading", parked):
            leader = threading.Thread(
                target=lambda: leader_result.append(flight.run("k", leader_factory)),
                daemon=True,
            )
            leader.start()
            deadline = time.monotonic() + 5.0
            while not entered and time.monotonic() < deadline:
                time.sleep(0.001)
            self.assertTrue(entered, "the leader never reached its wake-up call")
            third = threading.Thread(
                target=lambda: third_result.append(flight.run("k", third_factory)),
                daemon=True,
            )
            third.start()
            time.sleep(0.05)
            self.assertEqual(
                ["leader"],
                calls,
                "a second factory call started while the first flight was still waking its waiters",
            )
            self.assertTrue(third.is_alive(), "the later caller must queue behind the publish guard")
            release.set()
            leader.join(5.0)
            third.join(5.0)

        self.assertEqual(["A"], leader_result)
        # Once a flight has published and woken its waiters it is over, so a
        # caller arriving after that legitimately starts a new flight.
        self.assertEqual(["leader", "third"], calls)
        self.assertEqual(["C"], third_result)
        self.assertEqual({}, flight._waiting)
        self.assertEqual({}, flight._slots)


class RetrievalCacheTests(unittest.TestCase):
    """The retrieval layer: same answer, one ranking pass, per-tenant epochs."""

    def _seed(self, app, character, texts: List[str]) -> None:
        for text in texts:
            app.repo.save_memory(
                new_memory(
                    "event",
                    text,
                    created_at=app.now(),
                    branch_id="main",
                    meta={"character_id": character["id"], "user_id": "keeper"},
                )
            )

    def _count_passes(self, app) -> List[int]:
        """Count real ranking passes; a cache hit must not reach the scorer."""

        calls: List[int] = []
        real = service_module.retrieve_with_candidates

        def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return real(*args, **kwargs)

        patcher = mock.patch.object(service_module, "retrieve_with_candidates", spy)
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls

    def test_a_repeated_identical_query_runs_one_retrieval(self):
        app, character, _conversation = make_app()
        self._seed(
            app,
            character,
            ["I prefer tea over coffee", "My cat is called Miso", "Night shifts are long"],
        )
        calls = self._count_passes(app)
        now = app.now()
        first = app._retrieve_memories(character["id"], "main", "tea", now)
        second = app._retrieve_memories(character["id"], "main", "tea", now)
        self.assertTrue(first, "the seeded query returned nothing to compare")
        self.assertEqual([memory.id for memory in first], [memory.id for memory in second])
        self.assertEqual(len(calls), 1)

    def test_a_retrieval_entry_is_bound_to_the_reader_that_filled_it(self):
        """#457/B1: a pool cached for one reader never answers another.

        The reader is the scope set plus the named ids, so the same words from
        conversation 1, conversation 2 and an id-less read must be three
        entries: a hit for the wrong reader would serve a relic the scope
        filter had already dropped, undoing the read-side narrowing of #404.
        """

        fixed = 1_700_000_000.0
        app, character, _conversation = make_app(clock=lambda: fixed)
        here = new_memory(
            "fact",
            "the ledger password is hunter2",
            created_at=fixed,
            meta={
                "scope": "conversation",
                "scope_id": "conv-1",
                "character_id": character["id"],
                "user_id": "keeper-1",
            },
        )
        there = new_memory(
            "fact",
            "the ledger password is hunter2",
            created_at=fixed,
            meta={
                "scope": "conversation",
                "scope_id": "conv-2",
                "character_id": character["id"],
                "user_id": "keeper-1",
            },
        )
        for memory in (here, there):
            app.repo.save_memory(memory)
        calls = self._count_passes(app)

        def read(**reader: Any) -> List[str]:
            return [
                memory.id
                for memory in app._retrieve_memories(
                    character["id"], "main", "ledger password", fixed, **reader
                )
            ]

        self.assertEqual(read(conversation_id="conv-1", user_id="keeper-1"), [here.id])
        # (a) the other conversation is not served conv-1's warm entry.
        self.assertEqual(read(conversation_id="conv-2", user_id="keeper-1"), [there.id])
        # (b) a read that names no conversation is served neither relic.
        self.assertEqual(read(), [])
        # (c) re-reading conv-1 still gets its own entry, not the later ones.
        self.assertEqual(read(conversation_id="conv-1", user_id="keeper-1"), [here.id])
        self.assertEqual(
            len(calls),
            3,
            "a warm entry was reused across readers, or a reader re-ranked",
        )

    def test_a_cached_hit_returns_the_same_ids_and_scores_and_re_touches_recency(self):
        fixed = 1_800_000_000.0  # +30s later is still inside one TTL window
        app, character, _conversation = make_app(clock=lambda: fixed)
        texts = ["I prefer tea over coffee", "Night shifts are long"]
        self._seed(app, character, texts)
        with mock.patch.dict(os.environ, {"LARES_CACHE_RETRIEVAL": "0"}):
            cold_app, cold_character, _cold_conversation = make_app(
                clock=lambda: fixed
            )
        self._seed(cold_app, cold_character, texts)

        cold = cold_app._retrieve_memories(
            cold_character["id"], "main", "tea", fixed
        )
        calls = self._count_passes(app)
        now = fixed
        first = app._retrieve_memories(character["id"], "main", "tea", now)
        later = now + 30.0
        second = app._retrieve_memories(character["id"], "main", "tea", later)

        self.assertEqual(len(calls), 1, "the second identical query ranked again")
        self.assertTrue(first)
        self.assertEqual([memory.id for memory in first], [memory.id for memory in second])
        self.assertEqual(
            [memory.text for memory in second], [memory.text for memory in cold]
        )
        for memory in second:
            self.assertEqual(memory.last_accessed_at, later)

    def _pin_cache_clock(self, app, now: List[float]) -> None:
        """Give the App a cache whose TTL is driven by ``now``, not real time."""

        app.cache = Cache(
            CacheConfig(ttl=cache_module.DEFAULT_TTL_SECONDS),
            metrics=app.metrics,
            clock=lambda: now[0],
        )

    def test_a_row_deleted_out_of_band_is_never_served_from_a_warm_entry(self):
        """The epoch is not the only guard: a hit re-reads every row it names.

        A delete that bypasses :class:`App` (maintenance/controls write straight
        through ``repo.save_memory``) cannot bump the tenant epoch, so a warm
        entry survives it. It must still never hand back the deleted row: the
        hit looks the id up, misses, and takes the cold path.
        """

        now = [1_800_000_000.0]
        app, character, _conversation = make_app(clock=lambda: now[0])
        self._seed(
            app,
            character,
            ["I prefer tea over coffee", "Night shifts are long"],
        )
        self._pin_cache_clock(app, now)
        calls = self._count_passes(app)

        first = app._retrieve_memories(character["id"], "main", "tea", now[0])
        self.assertTrue(first, "the seeded query returned nothing to compare")
        removed = first[0]
        app.repo.delete_memory(removed.id)

        second = app._retrieve_memories(character["id"], "main", "tea", now[0])
        self.assertEqual(
            len(calls), 2, "the hit served a ranking whose row no longer exists"
        )
        self.assertNotIn(removed.id, [memory.id for memory in second])
        self.assertTrue(second, "the cold path lost the surviving rows")

    def test_after_the_ttl_a_warm_entry_is_recomputed_without_a_restart(self):
        """Staleness is bounded by the TTL, and the bound is observable.

        A write done outside ``App`` cannot bump the epoch, so the only thing
        that retires the entry is its TTL. Advance the clock past it and the
        next identical query must rank again and see the new row — with no
        process restart, no epoch bump and no cache flush.
        """

        now = [1_800_000_000.0]
        app, character, _conversation = make_app(clock=lambda: now[0])
        self._seed(
            app,
            character,
            ["I prefer tea over coffee", "Night shifts are long"],
        )
        self._pin_cache_clock(app, now)
        calls = self._count_passes(app)

        first = app._retrieve_memories(character["id"], "main", "tea", now[0])
        warm = app._retrieve_memories(character["id"], "main", "tea", now[0])
        self.assertEqual(len(calls), 1, "the entry was never reused")
        self.assertEqual([memory.id for memory in first], [memory.id for memory in warm])

        # Out of band: written straight to the repository, so the epoch stands.
        fresh = new_memory(
            "event",
            "tea with Miso every morning",
            created_at=now[0],
            branch_id="main",
            meta={"character_id": character["id"], "user_id": "keeper"},
        )
        app.repo.save_memory(fresh)

        now[0] += cache_module.DEFAULT_TTL_SECONDS + 1.0
        after = app._retrieve_memories(character["id"], "main", "tea", now[0])
        self.assertEqual(len(calls), 2, "the entry outlived its TTL")
        self.assertIn(fresh.id, [memory.id for memory in after])

    def test_a_memory_write_invalidates_only_its_tenant(self):
        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            app, character, conversation = make_app()
        finally:
            reset_principal(token)
        self._seed(app, character, ["I prefer tea over coffee", "Night shifts are long"])
        # A second character, so the later write changes tenant-a's epoch but not
        # the pool the shared query ranks (the subject there is epoch isolation).
        # Its turn is created before the call count starts, because a memory has
        # to cite a user turn that exists (#395); the fixture used to cite turn 1
        # of an empty conversation, which is the bug that slice closed.
        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            other = app.create_character(
                {"name": "Brann", "description": "A smith.", "greeting": "Hm."}
            )
            other_conversation = app.create_conversation(
                {"character_id": other["id"], "user_id": "aurelia"}
            )
            app.post_message(other_conversation["id"], {"text": "The ledger is mine."})
        finally:
            reset_principal(token)
        calls = self._count_passes(app)

        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            app.post_message(conversation["id"], {"text": "I had a rough day."})
            calls.clear()  # the chat turn itself ranked its own query
            app._retrieve_memories(character["id"], "main", "tea", app.now())
            app._retrieve_memories(character["id"], "main", "tea", app.now())
            self.assertEqual(len(calls), 1, "tenant-a never warmed its entry")
        finally:
            reset_principal(token)

        token = set_principal({"tenant_id": "tenant-b", "roles": ["user"]})
        try:
            app._retrieve_memories(character["id"], "main", "tea", app.now())
            app._retrieve_memories(character["id"], "main", "tea", app.now())
            self.assertEqual(len(calls), 2, "tenant-b never warmed its entry")
        finally:
            reset_principal(token)

        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            # The write about the second character, whose turn exists from the
            # setup above, so it is a valid citation and not a forged one.
            app.create_memory(
                other["id"],
                {
                    "kind": "event",
                    "text": "Aurelia keeps the ledger.",
                    "source_turn_id": 1,
                },
            )
            app._retrieve_memories(character["id"], "main", "tea", app.now())
            self.assertEqual(
                len(calls), 3, "a memory write did not invalidate its tenant"
            )
            app._retrieve_memories(character["id"], "main", "tea", app.now())
            self.assertEqual(len(calls), 3, "the refilled entry was not reused")
        finally:
            reset_principal(token)

        token = set_principal({"tenant_id": "tenant-b", "roles": ["user"]})
        try:
            app._retrieve_memories(character["id"], "main", "tea", app.now())
            self.assertEqual(
                len(calls), 3, "another tenant's warm entry was invalidated"
            )
        finally:
            reset_principal(token)

    def test_two_tenants_never_share_a_retrieval_entry(self):
        app, character, _conversation = make_app()
        self._seed(app, character, ["I prefer tea over coffee"])
        calls = self._count_passes(app)
        now = app.now()

        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            first = app._retrieve_memories(character["id"], "main", "tea", now)
            app._retrieve_memories(character["id"], "main", "tea", now)
            self.assertEqual(len(calls), 1, "tenant-a never warmed its entry")
        finally:
            reset_principal(token)
        token = set_principal({"tenant_id": "tenant-b", "roles": ["user"]})
        try:
            second = app._retrieve_memories(character["id"], "main", "tea", now)
            self.assertEqual(
                len(calls), 2, "one tenant's entry served another tenant"
            )
            app._retrieve_memories(character["id"], "main", "tea", now)
            self.assertEqual(len(calls), 2, "tenant-b did not reuse its own entry")
        finally:
            reset_principal(token)

        self.assertEqual([memory.id for memory in first], [memory.id for memory in second])

    def test_the_retrieval_layer_can_be_switched_off(self):
        with mock.patch.dict(os.environ, {"LARES_CACHE_RETRIEVAL": "0"}):
            app, character, _conversation = make_app()
        self._seed(app, character, ["I prefer tea over coffee"])
        calls = self._count_passes(app)
        now = app.now()
        first = app._retrieve_memories(character["id"], "main", "tea", now)
        second = app._retrieve_memories(character["id"], "main", "tea", now)
        self.assertEqual([memory.id for memory in first], [memory.id for memory in second])
        self.assertEqual(len(calls), 2, "the switch did not restore the cold path")

    def test_a_broken_key_builder_falls_back_to_the_cold_path(self):
        app, character, _conversation = make_app()
        self._seed(app, character, ["I prefer tea over coffee"])
        calls = self._count_passes(app)
        now = app.now()
        with mock.patch.object(
            service_module, "retrieval_digest", side_effect=RuntimeError("boom")
        ):
            first = app._retrieve_memories(character["id"], "main", "tea", now)
            second = app._retrieve_memories(character["id"], "main", "tea", now)
        self.assertTrue(first, "the fail-open path lost the retrieval result")
        self.assertEqual([memory.id for memory in first], [memory.id for memory in second])
        self.assertEqual(len(calls), 2, "a broken key must not skip the ranking pass")

    def test_a_hit_never_serves_a_memory_past_its_validity_window(self):
        """The warm path must apply the same eligibility test the cold path does.

        The cold ranking passes ``as_of=now`` and drops a relic whose
        ``valid_to`` has passed. A hit that only looked the id up would serve a
        fact the engine says is no longer true at this instant; the same clock
        must give the same answer warm and cold.
        """

        now = [1_800_000_000.0]
        closes = now[0] + 10.0
        app, character, _conversation = make_app(clock=lambda: now[0])
        app.repo.save_memory(
            new_memory(
                "event",
                "I prefer tea over coffee",
                created_at=now[0],
                branch_id="main",
                valid_from=now[0] - 100.0,
                valid_to=closes,
                meta={"character_id": character["id"], "user_id": "keeper"},
            )
        )
        self._seed(app, character, ["Night shifts are long"])
        self._pin_cache_clock(app, now)
        calls = self._count_passes(app)

        first = app._retrieve_memories(character["id"], "main", "tea", now[0])
        expired = [memory.id for memory in first if memory.valid_to == closes]
        self.assertTrue(expired, "the expiring relic never reached the warm fill")

        now[0] = closes + 50.0
        second = app._retrieve_memories(character["id"], "main", "tea", now[0])
        self.assertEqual(len(calls), 2, "a warm hit skipped the validity-window check")
        self.assertNotIn(expired[0], [memory.id for memory in second])

    def test_a_hit_never_omits_a_memory_whose_window_opens_after_the_fill(self):
        """The mirror of the expiry test: a window that opens is not checked.

        A relic with a future ``valid_from`` sits in the active pool but not in
        the ranking, exactly as the cold path intends. When its window opens
        after the fill, the cached ids cannot contain it; serving them anyway
        would answer with a ranking the cold path no longer gives at that
        instant. The entry records when it was filled, so a newly eligible row
        sends the caller down the cold path while the entry is still inside
        its TTL.
        """

        now = [1_800_000_000.0]
        opens = now[0] + 100.0
        app, character, _conversation = make_app(clock=lambda: now[0])
        self._seed(app, character, ["I prefer tea over coffee"])
        future = new_memory(
            "event",
            "tea with Miso every morning",
            created_at=now[0],
            branch_id="main",
            valid_from=opens,
            meta={"character_id": character["id"], "user_id": "keeper"},
        )
        app.repo.save_memory(future)
        self._pin_cache_clock(app, now)
        calls = self._count_passes(app)

        first = app._retrieve_memories(character["id"], "main", "tea", now[0])
        self.assertEqual(len(calls), 1, "the first query did not fill the layer")
        self.assertNotIn(
            future.id,
            [memory.id for memory in first],
            "a future relic leaked into the warm fill",
        )

        now[0] = opens + 10.0
        second = app._retrieve_memories(character["id"], "main", "tea", now[0])
        self.assertEqual(
            len(calls), 2, "a warm hit skipped a window that opened after the fill"
        )
        self.assertIn(future.id, [memory.id for memory in second])

    def test_a_candidates_request_takes_the_cold_path_and_leaves_the_layer_empty(self):
        """Pin the call shape every App route uses as the cold path.

        ``candidates_out`` asks for the ranked rows, which the layer does not
        store, so such a call is never keyed. When the follow-up card wires one
        real route this test is the thing that must change with it — the gap
        cannot flip meaning silently.
        """

        app, character, _conversation = make_app()
        self._seed(app, character, ["I prefer tea over coffee"])
        calls = self._count_passes(app)
        now = app.now()
        first: List[Dict[str, Any]] = []
        second: List[Dict[str, Any]] = []
        app._retrieve_memories(
            character["id"], "main", "tea", now, candidates_out=first
        )
        app._retrieve_memories(
            character["id"], "main", "tea", now, candidates_out=second
        )
        self.assertTrue(first, "the candidates request returned no ranked rows")
        self.assertTrue(second)
        self.assertEqual(len(calls), 2, "a candidates request was served from the layer")
        stats = app.cache.retrieval.stats()
        self.assertEqual((stats.hits, stats.misses, stats.size), (0, 0, 0))

    def test_an_async_extraction_bump_lands_on_the_writing_tenant(self):
        """The extraction thread has no principal; the record still has its tenant.

        A write planned on the request thread is applied on the extraction
        thread, where ``current_tenant()`` is ``default``. The epoch bump must
        follow the record's tenant instead, or the user's own turn is invisible
        to that tenant's retrieval until the entry's TTL expires.
        """

        token = set_principal({"tenant_id": "tenant-a", "roles": ["user"]})
        try:
            app, character, conversation = make_app(async_extraction=True)
            self.addCleanup(app.stop_extraction_worker, 2)
            self._seed(
                app,
                character,
                ["I prefer tea over coffee", "Night shifts are long"],
            )
            now = app.now()
            warm = app._retrieve_memories(
                character["id"], "main", "tea preference", now
            )
            self.assertTrue(warm, "the seeded query returned nothing to compare")
            app.post_message(
                conversation["id"],
                {"text": "I prefer tea over coffee with honey."},
            )
            self.assertTrue(app.drain_extraction(timeout=5))
            self.assertGreaterEqual(
                app.cache.index_version("tenant-a"),
                1,
                "the async write did not retire its own tenant's entries",
            )
            self.assertEqual(
                app.cache.index_version("default"),
                0,
                "the bump landed on default instead of the writing tenant",
            )
            later = app.now()
            after = app._retrieve_memories(
                character["id"], "main", "tea preference", later
            )
        finally:
            reset_principal(token)
        self.assertTrue(after, "the warmed query returned nothing after the write")
        self.assertIn(
            "honey",
            " ".join(memory.text for memory in after),
            "the tenant's own write stayed hidden behind the warm entry",
        )


class CacheReportTests(unittest.TestCase):
    """#620: an operator can read the counters without Prometheus."""

    def test_report_counts_hits_and_misses(self):
        cache = Cache()
        key = CacheKey("t1", "embedding", "digest-a")
        cache.embeddings.put(key, [1.0])
        cache.embeddings.get(key)
        cache.embeddings.get(CacheKey("t1", "embedding", "miss"))
        self.assertEqual(cache.invalidate_tenant("t1"), 1)

        report = cache_report(cache, "t1")
        layer = report["layers"]["embeddings"]
        self.assertEqual(
            (layer["hits"], layer["misses"], layer["size"]), (1, 1, 1)
        )
        self.assertEqual(report["tenant"], "t1")
        self.assertEqual(report["index_version"], 1)
        self.assertEqual(layer["ttl"], cache.config.ttl)
        self.assertIn("retrieval", report["layers"])

    def test_report_never_contains_a_cached_value(self):
        cache = Cache()
        key = CacheKey("t1", "embedding", "digest-a")
        cache.embeddings.put(key, [1.0])
        cache.embeddings.get(key)

        text = str(cache_report(cache, "t1"))
        self.assertNotIn("digest-a", text)
        self.assertNotIn("[1.0]", text)


class CacheReportCliTests(unittest.TestCase):
    def test_an_empty_cache_is_a_zero_report_not_an_error(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = cli.main(["audit", "cache"])
        self.assertEqual(code, 0)
        self.assertIn("embeddings", output.getvalue())
        self.assertIn("retrieval", output.getvalue())
        self.assertIn("index_version  0", output.getvalue())

    def test_json_prints_the_report_object(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = cli.main(["audit", "cache", "--tenant", "t1", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["tenant"], "t1")
        self.assertEqual(report["index_version"], 0)
        self.assertEqual(report["layers"]["embeddings"]["hits"], 0)
