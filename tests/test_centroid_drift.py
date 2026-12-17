import math
import unittest

from lares.centroid_drift import (
    CENTROID_VERSION,
    ApprovedReplyCentroid,
    CentroidError,
)
from lares.embeddings import DeterministicEmbedder


class FixedEmbedder:
    name = "fixed"

    def __init__(self, vectors):
        self.vectors, self.calls = list(vectors), []

    def embed(self, texts):
        self.calls.append(list(texts))
        if isinstance(self.vectors[0], Exception):
            raise self.vectors.pop(0)
        return [self.vectors.pop(0) for _ in texts]


class ApprovedCentroidTests(unittest.TestCase):
    def test_build_normalises_centroid_and_scores_distance(self):
        embedder = FixedEmbedder([[3, 0], [0, 1]])
        centroid = ApprovedReplyCentroid.build(
            "chr_a", ["hello", "hi"], embedder, min_samples=2, threshold=0.2)
        self.assertEqual(len(embedder.calls), 1)
        self.assertEqual((centroid.sample_count, centroid.dimension), (2, 2))
        self.assertAlmostEqual(centroid.centroid[0], math.sqrt(0.5))
        result = centroid.score("again", FixedEmbedder([[10, 0]]))
        self.assertEqual(result["version"], CENTROID_VERSION)
        self.assertAlmostEqual(result["distance"], 1 - math.sqrt(0.5), places=4)
        self.assertTrue(result["drift"])
        self.assertEqual((result["samples"], result["model"]), (2, "fixed"))
        self.assertAlmostEqual(
            centroid.distance("again", FixedEmbedder([[0, 9]])),
            1 - math.sqrt(0.5), places=4)
        self.assertFalse(centroid.score("plain", FixedEmbedder([[1, 1]]))["drift"])

    def test_build_rejects_bad_vectors_and_provider_failure_without_leaks(self):
        with self.assertRaises(CentroidError) as caught:
            ApprovedReplyCentroid.build(
                "chr_a", ["hello"], FixedEmbedder([RuntimeError("SECRET_KEY_123")]))
        self.assertNotIn("SECRET_KEY_123", str(caught.exception))
        bad_batches = (
            [[1, 0]], [[1, math.nan]], [[1, True]], [[1, 0], [1]],
            [[0, 0]], [[1, 0], [-1, 0]], [[[1, 0]]], ["not vectors"],
        )
        for vectors in bad_batches:
            with self.subTest(vectors=vectors), self.assertRaises(CentroidError):
                items = [vectors] if len(vectors) == 1 else [vectors, vectors]
                ApprovedReplyCentroid.build(
                    "chr_a", ["a", "b"], FixedEmbedder(items), min_samples=1)
        for bad in (0, -1, True, 1.5):
            with self.subTest(min_samples=bad), self.assertRaises(CentroidError):
                ApprovedReplyCentroid.build(
                    "chr_a", ["a"], FixedEmbedder([[1, 0]]), min_samples=bad)
        for bad in (-0.1, 2.1, math.nan, True, "0.5"):
            with self.subTest(threshold=bad), self.assertRaises(CentroidError):
                ApprovedReplyCentroid.build(
                    "chr_a", ["a"], FixedEmbedder([[1, 0]]),
                    min_samples=1, threshold=bad)
        for texts in ([], [" "], ["ok", ""]):
            with self.subTest(texts=texts), self.assertRaises(CentroidError):
                ApprovedReplyCentroid.build(
                    "chr_a", texts, FixedEmbedder([[1, 0], [1, 0]]), min_samples=1)

    def test_exemplars_select_consented_approved_deduped_in_id_order(self):
        rows = [
            {"id": "e3", "character_id": "chr_a", "source": "approved",
             "consent": True, "text": "third"},
            {"id": "e1", "character_id": "chr_a", "source": "approved",
             "consent": True, "text": "first"},
            {"id": "e1", "character_id": "chr_a", "source": "approved",
             "consent": 1, "text": "duplicate ignored"},
            {"id": "e2", "character_id": "chr_a", "source": "card",
             "consent": True, "text": "card skipped"},
            {"id": "e4", "character_id": "chr_a", "source": "approved",
             "consent": False, "text": "withdrawn"},
        ]
        embedder = FixedEmbedder([[1, 0], [0, 3]])
        centroid = ApprovedReplyCentroid.from_exemplars(
            "chr_a", rows, embedder, min_samples=2)
        self.assertEqual(embedder.calls, [["first", "third"]])
        self.assertEqual(centroid.sample_count, 2)
        with self.assertRaises(CentroidError):
            ApprovedReplyCentroid.from_exemplars(
                "chr_a", rows, FixedEmbedder([[1, 0]]), min_samples=3)
        foreign = [{"id": "x", "character_id": "chr_b", "source": "approved",
                    "consent": True, "text": "theirs"}]
        malformed = (
            ["row"], foreign,
            [{"id": "e", "character_id": "chr_a", "source": "approved", "consent": True}],
            [{"character_id": "chr_a", "source": "approved", "consent": True, "text": "x"}],
            [{"id": "e", "character_id": "chr_a", "source": "approved",
              "consent": True, "text": " "}],
        )
        for rows_bad in malformed:
            with self.subTest(rows=rows_bad), self.assertRaises(CentroidError):
                ApprovedReplyCentroid.from_exemplars(
                    "chr_a", rows_bad, FixedEmbedder([[1, 0]]), min_samples=1)

    def test_repository_and_deterministic_embedder_roundtrip(self):
        class Repo:
            def list_exemplars(self, character_id):
                return [
                    {"id": "b", "character_id": character_id, "source": "approved",
                     "consent": True, "text": "You are home. I kept the ledger by the fire."},
                    {"id": "a", "character_id": character_id, "source": "approved",
                     "consent": True, "text": "You're back. The fire is low and the tea is warm."},
                ]

        embedder = DeterministicEmbedder(64)
        centroid = ApprovedReplyCentroid.from_repository(
            Repo(), "chr_a", embedder, min_samples=2)
        self.assertEqual(ApprovedReplyCentroid.from_dict(centroid.to_dict()), centroid)
        result = centroid.score("You're back. I kept the tea warm.", embedder)
        self.assertLess(result["distance"], 1.0)
        with self.assertRaises(CentroidError):
            ApprovedReplyCentroid.from_repository(object(), "chr_a", embedder)

    def test_distance_rejects_model_dimension_and_empty_inputs(self):
        centroid = ApprovedReplyCentroid.build(
            "chr_a", ["a", "b"], FixedEmbedder([[1, 0], [0, 1]]), min_samples=2)
        for reply in ("", "   ", None):
            with self.assertRaises(CentroidError):
                centroid.distance(reply, FixedEmbedder([[1, 0]]))
        for embedder in (FixedEmbedder([[1, 0, 0]]), DeterministicEmbedder(64)):
            with self.assertRaises(CentroidError):
                centroid.distance("x", embedder)
        with self.assertRaises(CentroidError):
            centroid.distance_vector([0, 0], dimension=2)
        with self.assertRaises(CentroidError):
            centroid.distance_vector([1, 0], dimension=3)
        with self.assertRaises(CentroidError):
            centroid.distance_vector([1, 0, 0], dimension=2)

    def test_anonymous_embedders_are_identified_by_class(self):
        class First:
            def embed(self, texts):
                return [[1.0, 0.0] for _ in texts]

        class Second:
            def embed(self, texts):
                return [[1.0, 0.0] for _ in texts]

        centroid = ApprovedReplyCentroid.build(
            "chr_a", ["a"], First(), min_samples=1)
        self.assertEqual(centroid.model, "First")
        with self.assertRaises(CentroidError):
            centroid.distance("a", Second())

    def test_serialization_rejects_tampered_payloads(self):
        centroid = ApprovedReplyCentroid.build(
            "chr_a", ["a"], FixedEmbedder([[1, 0]]), min_samples=1)
        payload = centroid.to_dict()
        self.assertEqual(ApprovedReplyCentroid.from_dict(payload), centroid)
        broken = (
            "not a mapping", {**payload, "version": "v0"},
            {**payload, "dimension": True}, {**payload, "dimension": 3},
            {**payload, "centroid": [1, 0, 0]}, {**payload, "centroid": [0, 0]},
            {**payload, "centroid": [3, 0]},
            {**payload, "centroid": [1, math.nan]}, {**payload, "sample_count": 0},
            {**payload, "threshold": 5}, {**payload, "character_id": ""},
            {**payload, "model": ""},
        )
        for item in broken:
            with self.subTest(payload=item), self.assertRaises(CentroidError):
                ApprovedReplyCentroid.from_dict(item)
        direct_bad = (
            dict(character_id="", model="m", dimension=2, centroid=(1.0, 0.0), sample_count=1),
            dict(character_id="c", model="m", dimension=3, centroid=(1.0, 0.0), sample_count=1),
            dict(character_id="c", model="m", dimension=2, centroid=(1.0, 0.0),
                 sample_count=1, threshold=9.0),
            dict(character_id="c", model="m", dimension=2, centroid=(3.0, 0.0),
                 sample_count=1),
        )
        for kwargs in direct_bad:
            with self.assertRaises(CentroidError):
                ApprovedReplyCentroid(**kwargs)


if __name__ == "__main__":
    unittest.main()
