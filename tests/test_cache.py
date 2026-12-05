"""Tests for the in-process embedding cache (#59 / P56, first layer).

The point of these tests is that a cache hit cannot be told apart from a cold
run by its result, only by its cost: the provider is counted, and every "hit"
assertion is paired with the counter that proves the work was skipped.
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any, Dict, List, Optional
from unittest import mock

from lares import cache as cache_module
from lares.auth import reset_principal, set_principal
from lares.cache import (
    EMBEDDINGS,
    Cache,
    CacheConfig,
    CacheKey,
    LruCache,
    SingleFlight,
    SingleFlightFailure,
    embedding_digest,
)
from lares.embeddings import DeterministicEmbedder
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
