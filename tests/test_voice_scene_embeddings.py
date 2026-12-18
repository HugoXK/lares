"""``lares voice exemplars --embeddings`` (#27): scene similarity in the picks."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lares import cli
from lares.repository import SqliteRepository, compute_style_vector

CARD = {"name": "Aurelia", "description": "dry", "personality": "Warm.",
        "system_prompt": "You are Aurelia."}


class VoiceSceneEmbeddingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "lares.db")
        self.env = {"LARES_DATABASE_URL": "sqlite:///" + self.path}
        repo = SqliteRepository(self.path)
        try:
            repo.save_character({"id": "chr_voice", "name": "Aurelia",
                                 "created_at": 1.0, "tenant_id": "t1",
                                 "card": dict(CARD)})
            # No row carries the scene tag the operator asks for, and both rows
            # share one style vector, so the plain ranking is recency only.
            for ident, text, tags, created in (
                ("ex_night", "A night market sample.", ["night market"], 1.0),
                ("ex_gate", "A gate sample.", ["gate"], 2.0),
            ):
                repo.save_exemplar({
                    "id": ident, "character_id": "chr_voice", "scene_tags": tags,
                    "text": text, "source": "approved", "consent": True,
                    "style_json": compute_style_vector(text), "created_at": created,
                })
        finally:
            repo.close()

    def run_cli(self, *argv, env_extra=None):
        env = dict(self.env, **(env_extra or {}))
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env, clear=False), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = cli.main(["voice", "exemplars", "--character", "chr_voice",
                             "--scene", "market", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_embeddings_rank_the_related_tag_and_name_the_provider(self):
        code, out, err = self.run_cli("--embeddings", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["embeddings"], "deterministic-hash-256")
        picks = payload["exemplars"]
        self.assertEqual([pick["id"] for pick in picks], ["ex_night", "ex_gate"])
        self.assertGreater(picks[0]["scene_similarity"], 0.0)
        self.assertEqual(picks[1]["scene_similarity"], 0.0)
        self.assertIn("scene similarity", picks[0]["reason"])

    def test_without_embeddings_the_order_and_report_are_unchanged(self):
        code, out, err = self.run_cli("--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIsNone(payload["embeddings"])
        self.assertEqual([pick["id"] for pick in payload["exemplars"]],
                         ["ex_gate", "ex_night"])
        code, out, err = self.run_cli("--no-embeddings", "--json",
                                      env_extra={"LARES_VOICE_SCENE_EMBEDDINGS": "1"})
        self.assertEqual(code, 0, err)
        self.assertIsNone(json.loads(out)["embeddings"])

    def test_the_environment_flag_turns_the_tier_on(self):
        code, out, err = self.run_cli(
            "--json", env_extra={"LARES_VOICE_SCENE_EMBEDDINGS": "true"})
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["embeddings"], "deterministic-hash-256")
        self.assertEqual(payload["exemplars"][0]["id"], "ex_night")

    def test_human_output_shows_the_provider_and_the_similarity(self):
        code, out, err = self.run_cli("--embeddings")
        self.assertEqual(code, 0, err)
        self.assertIn("scene embeddings: deterministic-hash-256", out)
        self.assertIn("scene=", out)
        self.assertIn("scene similarity", out)
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        self.assertNotIn("scene embeddings:", out)
        self.assertIn("scene=-", out)

    def test_a_failing_or_misshaped_provider_is_a_refusal_not_a_fallback(self):
        class Boom:
            name = "boom"

            def embed(self, texts):
                raise ValueError("embedding call failed: connection refused")

        class Short:
            name = "short"

            def embed(self, texts):
                return [[0.0, 1.0]]

        class EmptyVectors:
            name = "empty-vectors"

            def embed(self, texts):
                return [[], [], []]

        class MixedDimensions:
            name = "mixed-dimensions"

            def embed(self, texts):
                return [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0, 0.0]]

        class NonFinite:
            name = "non-finite"

            def embed(self, texts):
                return [[0.0, 1.0], [float("nan"), 0.0], [0.0, 1.0]]

        for provider in (Boom(), Short(), EmptyVectors(), MixedDimensions(),
                         NonFinite()):
            with patch("lares.embeddings.build_provider", return_value=provider):
                code, out, err = self.run_cli("--embeddings", "--json")
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(out)["error"]["code"], "embedding_failed")
            with patch("lares.embeddings.build_provider", return_value=provider):
                code, out, err = self.run_cli("--embeddings")
            self.assertEqual((code, out.strip()), (2, ""))
            self.assertIn("scene embedding failed", err)


if __name__ == "__main__":
    unittest.main()
