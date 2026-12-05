"""Tests for the in-process embedding cache (#59 / P56, first layer).

The point of these tests is that a cache hit cannot be told apart from a cold
run by its result, only by its cost: the provider is counted, and every "hit"
assertion is paired with the counter that proves the work was skipped.
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any, List

from lares.auth import reset_principal, set_principal
from lares.cache import (
    EMBEDDINGS,
    Cache,
    CacheConfig,
    CacheKey,
    LruCache,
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
