import unittest

from lares.config import Config
from lares.embeddings import (
    DEFAULT_DIM,
    DeterministicEmbedder,
    OpenAICompatibleEmbedder,
    build_provider,
    cosine,
)
from lares.memory import DEFAULT_WEIGHTS, new_memory, score
from lares.repository import SCHEMA_VERSION, InMemoryRepository, SqliteRepository
from lares.service import App


def make_app(**kwargs):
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


class CosineTests(unittest.TestCase):
    def test_edge_cases(self):
        self.assertEqual(cosine([], [1.0]), 0.0)
        self.assertEqual(cosine([1.0], [1.0, 0.0]), 0.0)
        self.assertEqual(cosine([0.0, 0.0], [1.0, 0.0]), 0.0)
        self.assertAlmostEqual(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertAlmostEqual(cosine([1.0, 0.0], [-1.0, 0.0]), -1.0)


class DeterministicEmbedderTests(unittest.TestCase):
    def test_deterministic_and_normalised(self):
        embedder = DeterministicEmbedder()
        first = embedder.embed(["I prefer tea over coffee"])[0]
        second = embedder.embed(["I prefer tea over coffee"])[0]
        self.assertEqual(first, second)
        self.assertEqual(len(first), DEFAULT_DIM)
        self.assertAlmostEqual(
            sum(value * value for value in first) ** 0.5, 1.0, places=6
        )

    def test_name_carries_the_dimension(self):
        self.assertEqual(
            DeterministicEmbedder(256).name, "deterministic-hash-256"
        )
        self.assertEqual(
            DeterministicEmbedder(512).name, "deterministic-hash-512"
        )
        self.assertNotEqual(
            DeterministicEmbedder().name, DeterministicEmbedder(512).name
        )

    def test_similar_texts_score_higher(self):
        embedder = DeterministicEmbedder()
        tea_a, tea_b, cat = embedder.embed(
            [
                "I prefer tea over coffee",
                "I prefer tea to coffee",
                "The cat sleeps on the ledger",
            ]
        )
        self.assertGreater(cosine(tea_a, tea_b), 0.8)
        self.assertGreater(cosine(tea_a, tea_b), cosine(tea_a, cat) + 0.3)

    def test_cjk_is_supported(self):
        embedder = DeterministicEmbedder(dim=64)
        same, other = embedder.embed(["我喜欢喝绿茶", "今天天气很好"])
        self.assertAlmostEqual(cosine(same, same), 1.0)
        self.assertLess(cosine(same, other), 0.5)


class ProviderTests(unittest.TestCase):
    def test_build_provider_defaults_to_deterministic(self):
        provider = build_provider(Config())
        self.assertIsInstance(provider, DeterministicEmbedder)

    def test_remote_name_carries_the_model(self):
        small = OpenAICompatibleEmbedder(
            "https://api.test/v1", "key", "text-embedding-3-small"
        )
        large = OpenAICompatibleEmbedder(
            "https://api.test/v1", "key", "text-embedding-3-large"
        )
        self.assertEqual(
            (small.name, large.name),
            (
                "openai-compatible-embeddings:text-embedding-3-small",
                "openai-compatible-embeddings:text-embedding-3-large",
            ),
        )
        self.assertNotEqual(small.name, large.name)

    def test_build_provider_uses_remote_when_configured(self):
        config = Config(
            embedding_base_url="https://api.test/v1",
            embedding_api_key="key",
            embedding_model="embed-1",
            embedding_timeout=2.0,
        )
        provider = build_provider(config)
        self.assertIsInstance(provider, OpenAICompatibleEmbedder)
        self.assertEqual(provider.model, "embed-1")
        self.assertEqual(provider.timeout, 2.0)
        self.assertTrue(provider.base_url.endswith("/v1"))

    def test_remote_embedder_batches_requests(self):
        provider = OpenAICompatibleEmbedder(
            "https://api.test/v1", "key", "embed-1", max_batch=4
        )
        calls = []

        def fake_request(chunk):
            calls.append(list(chunk))
            return [[float(len(text))] for text in chunk]

        provider._request = fake_request
        vectors = provider.embed([f"text-{index}" for index in range(6)])
        self.assertEqual(len(vectors), 6)
        self.assertEqual([len(chunk) for chunk in calls], [4, 2])
        self.assertEqual(vectors[0], [6.0])


class RepositoryEmbeddingTests(unittest.TestCase):
    def _roundtrip(self, repo):
        repo.save_embedding("mem_1", "test-model", [0.5, 0.25, 0.0])
        repo.save_embedding("mem_2", "test-model", [0.0, 1.0])
        stored = repo.get_embeddings(["mem_1", "mem_2", "missing"])
        self.assertEqual(stored["mem_1"], [0.5, 0.25, 0.0])
        self.assertEqual(stored["mem_2"], [0.0, 1.0])
        self.assertNotIn("missing", stored)

        repo.save_embedding("mem_1", "test-model", [1.0])
        self.assertEqual(repo.get_embeddings(["mem_1"])["mem_1"], [1.0])

        repo.delete_embeddings(["mem_1"])
        self.assertNotIn("mem_1", repo.get_embeddings(["mem_1", "mem_2"]))

    def test_in_memory(self):
        self._roundtrip(InMemoryRepository())

    def test_sqlite(self):
        repo = SqliteRepository(":memory:")
        try:
            self._roundtrip(repo)
            self.assertEqual(repo.schema_version(), SCHEMA_VERSION)
        finally:
            repo.close()


class RetrievalBlendTests(unittest.TestCase):
    def _memory(self, text, importance=0.0, created_at=1000.0):
        return new_memory(
            "fact", text, importance=importance, created_at=created_at
        )

    def test_vector_similarity_breaks_keyword_ties(self):
        query = "zzz"
        left = self._memory("The cat sleeps on the ledger")
        right = self._memory("A quiet room with warm light")
        embeddings = {left.id: [0.0, 1.0], right.id: [1.0, 0.0]}
        weights = (1.0, 0.0, 0.0)

        plain = score(left, query, 2000.0, weights=weights)
        boosted = score(
            right,
            query,
            2000.0,
            weights=weights,
            query_embedding=[1.0, 0.0],
            embeddings=embeddings,
        )
        self.assertEqual(plain, 0.0)
        self.assertGreater(boosted, 0.0)

    def test_missing_vectors_keep_keyword_behaviour(self):
        memory = self._memory("The keeper prefers tea")
        base = score(memory, "tea", 2000.0)
        blended = score(
            memory,
            "tea",
            2000.0,
            query_embedding=[1.0, 0.0],
            embeddings={},
        )
        self.assertEqual(base, blended)
        self.assertEqual(len(DEFAULT_WEIGHTS), 3)


class ServiceEmbeddingTests(unittest.TestCase):
    def test_write_path_stores_embeddings(self):
        app, character, conversation = make_app()
        app.post_message(conversation["id"], {"text": "I prefer tea over coffee."})
        memories = app.repo.list_memories(character["id"], "main")
        self.assertTrue(memories)
        stored = app.repo.get_embeddings([memory.id for memory in memories])
        self.assertEqual(len(stored), len(memories))
        self.assertTrue(all(len(vector) == DEFAULT_DIM for vector in stored.values()))

    def test_provider_failure_does_not_break_chat(self):
        class Broken:
            name = "broken"

            def embed(self, texts):
                raise RuntimeError("provider down")

        app, character, conversation = make_app(embedding_provider=Broken())
        result = app.post_message(
            conversation["id"], {"text": "I prefer tea over coffee."}
        )
        self.assertTrue(result["reply"])
        self.assertEqual(
            app.repo.get_embeddings(
                [memory.id for memory in app.repo.list_memories(character["id"])]
            ),
            {},
        )

    def test_embedding_circuit_opens_after_repeated_failures(self):
        class CountingBroken:
            name = "counting-broken"

            def __init__(self):
                self.calls = 0

            def embed(self, texts):
                self.calls += 1
                raise RuntimeError("provider down")

        provider = CountingBroken()
        now = [1000.0]
        app = App(embedding_provider=provider, clock=lambda: now[0])

        for _ in range(3):
            self.assertEqual(app._embed_texts(["hello"]), [])
        self.assertEqual(provider.calls, 3)
        self.assertIn("lares_embedding_failures_total 3", app.metrics.render())

        # The circuit is open: no provider call until the cooldown elapses.
        self.assertEqual(app._embed_texts(["hello"]), [])
        self.assertEqual(provider.calls, 3)

        now[0] += 61
        self.assertEqual(app._embed_texts(["hello"]), [])
        self.assertEqual(provider.calls, 4)

    def test_embedding_circuit_closes_after_success(self):
        state = {"fail": True}
        now = [1000.0]

        class Flaky:
            name = "flaky"

            def embed(self, texts):
                if state["fail"]:
                    raise RuntimeError("provider down")
                return [[1.0, 0.0] for _ in texts]

        app = App(embedding_provider=Flaky(), clock=lambda: now[0])
        for _ in range(3):
            app._embed_texts(["a"])
        self.assertGreater(app._embed_open_until, now[0])

        now[0] += 61
        state["fail"] = False
        self.assertEqual(app._embed_texts(["a"]), [[1.0, 0.0]])
        self.assertEqual(app._embed_failures, 0)
        self.assertEqual(app._embed_open_until, 0.0)


if __name__ == "__main__":
    unittest.main()
