"""Tests for the in-process caches (#59 / P56).

The point of these tests is that a cache hit cannot be told apart from a cold
run by its result, only by its cost: the ranking and the provider are counted,
and every "hit" assertion is paired with the counter that proves the work was
skipped.
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any, Dict, List

from lares import service as service_module
from lares.auth import reset_principal, set_principal
from lares.cache import (
    EMBEDDINGS,
    RETRIEVAL,
    Cache,
    CacheConfig,
    CacheKey,
    LruCache,
    embedding_digest,
    retrieval_digest,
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

    def test_retrieval_digest_moves_with_the_revision(self):
        base = dict(
            character_id="c1",
            branch="main",
            query="tea",
            k=4,
            max_chars=800,
            as_of=1000.0,
        )
        self.assertEqual(
            retrieval_digest(revision=1, **base), retrieval_digest(revision=1, **base)
        )
        self.assertNotEqual(
            retrieval_digest(revision=1, **base), retrieval_digest(revision=2, **base)
        )
        later = dict(base, as_of=base["as_of"] + 120.0)
        self.assertNotEqual(
            retrieval_digest(revision=1, **base), retrieval_digest(revision=1, **later)
        )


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


class RetrievalCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app, self.character, self.conversation = make_app()
        self.app.post_message(
            self.conversation["id"], {"text": "I prefer tea over coffee"}
        )
        self.app.post_message(
            self.conversation["id"], {"text": "The cat sleeps on the ledger"}
        )
        self.rankings = []
        original = service_module.retrieve_with_candidates
        self.original = original

        def counting(*args: Any, **kwargs: Any):
            self.rankings.append(1)
            return original(*args, **kwargs)

        service_module.retrieve_with_candidates = counting

    def tearDown(self) -> None:
        service_module.retrieve_with_candidates = self.original

    def _retrieve(self, query: str = "tea") -> Dict[str, Any]:
        return self.app.retrieve(
            {"character_id": self.character["id"], "query": query}
        )

    def test_a_repeated_query_is_ranked_once_and_returns_the_same_ids(self):
        cold = self._retrieve()
        warm = self._retrieve()
        self.assertEqual(len(self.rankings), 1)
        self.assertEqual(
            [item["id"] for item in cold["items"]],
            [item["id"] for item in warm["items"]],
        )
        self.assertEqual(
            [item["score"] for item in cold["items"]],
            [item["score"] for item in warm["items"]],
        )
        self.assertEqual(self.app.cache.stats()[RETRIEVAL]["hits"], 1)

    def test_a_hit_still_refreshes_recency(self):
        # Pin the clock to the middle of a one-minute as_of bucket so the two
        # reads collide in the cache by construction, not by wall-clock luck.
        # Next minute's 20th second: after every relic setUp wrote (so nothing
        # is "future"), and +30s still lands in the same bucket.
        pinned = (int(time.time()) // 60 + 1) * 60 + 20
        self.app._clock = lambda: pinned
        cold = self._retrieve()
        memory_id = cold["items"][0]["id"]
        before = self.app.repo.get_memory(memory_id).last_accessed_at
        self.app._clock = lambda: pinned + 30
        warm = self._retrieve()
        self.assertEqual(len(self.rankings), 1)
        after = self.app.repo.get_memory(warm["items"][0]["id"]).last_accessed_at
        self.assertGreater(after, before)

    def test_a_memory_write_invalidates_that_tenant_only(self):
        self._retrieve()
        token = set_principal({"tenant_id": "default", "roles": ["user"]})
        try:
            turn = self.app.repo.list_messages(self.conversation["id"])[0]
            self.app.create_memory(
                self.character["id"],
                {
                    "text": "Tea is brewed at 80 degrees",
                    "kind": "preference",
                    "source_turn_id": 1,
                    "source_id": turn["id"],
                },
            )
            self._retrieve()
            self.assertEqual(len(self.rankings), 2)
        finally:
            reset_principal(token)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
