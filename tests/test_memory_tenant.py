"""Tenancy is recomputed from a memory row's stored path (#382).

``get_memory`` must not label a row with whichever tenant asks. A row's tenant
is not a caller-declared value: it is the tenant on the character path the
writer stored (``meta["character_id"]`` -> ``characters.tenant_id``), with
``default`` as the fallback the write side uses when no principal is present.
A declared tenant is only a claim; it can narrow a read, never widen it.
"""

from __future__ import annotations

import unittest
from typing import Optional

from lares.auth import current_tenant, reset_principal, set_principal
from lares.memory import Memory, new_memory
from lares.repository import SqliteRepository, memory_tenant
from lares.service import App


class MemoryTenantTest(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = SqliteRepository(":memory:")
        self.addCleanup(self.repo.close)
        self._character("chr_alpha", "alpha")
        self._character("chr_beta", "beta")
        self.alpha = self._memory("alpha fact", "chr_alpha")
        self.beta = self._memory("beta fact", "chr_beta")

    def _character(self, character_id: str, tenant_id: str) -> None:
        self.repo.save_character(
            {
                "id": character_id,
                "name": character_id,
                "card": {},
                "created_at": 1.0,
                "tenant_id": tenant_id,
            }
        )

    def _memory(self, text: str, character_id: Optional[str] = None) -> Memory:
        meta = {"character_id": character_id} if character_id else {}
        memory = new_memory("fact", text, created_at=2.0, meta=meta)
        self.repo.save_memory(memory)
        return memory

    def _tenant_of(self, memory: Memory) -> str:
        return memory_tenant(
            memory,
            lambda character_id: (
                self.repo.get_character(character_id) or {}
            ).get("tenant_id"),
        )

    def test_cross_tenant_read_returns_none(self):
        # A declared tenant is a claim, not the row's label.
        self.assertIsNone(self.repo.get_memory(self.alpha.id, tenant_id="beta"))
        self.assertIsNone(self.repo.get_memory(self.beta.id, tenant_id="alpha"))
        # An empty claim matches no owner: fail closed, never fall open.
        self.assertIsNone(self.repo.get_memory(self.alpha.id, tenant_id=""))

    def test_same_tenant_read_works(self):
        shown = self.repo.get_memory(self.alpha.id, tenant_id="alpha")
        self.assertIsNotNone(shown)
        self.assertEqual(shown.text, "alpha fact")
        other = self.repo.get_memory(self.beta.id, tenant_id="beta")
        self.assertIsNotNone(other)
        self.assertEqual(other.text, "beta fact")
        self.assertIsNone(self.repo.get_memory("mem_missing", tenant_id="alpha"))

    def test_the_tier_is_recomputed_from_the_stored_path(self):
        # The tier the writer recorded is the character's tenant, not the
        # reader's claim; ``default`` is the same fallback ``auth.py`` uses.
        self.assertEqual(
            self._tenant_of(self.alpha),
            self.repo.get_character("chr_alpha")["tenant_id"],
        )
        self.assertEqual(self._tenant_of(self.beta), "beta")

        plain = self._memory("no character path")
        dangling = self._memory("dangling path", "chr_missing")
        self.assertEqual(self._tenant_of(plain), "default")
        self.assertEqual(self._tenant_of(dangling), "default")

        # A default-fallback row answers a default claim, not a foreign one.
        self.assertIsNotNone(self.repo.get_memory(plain.id, tenant_id="default"))
        self.assertIsNone(self.repo.get_memory(plain.id, tenant_id="beta"))


class MemoryTenantServiceTest(unittest.TestCase):
    """The service must hand the repository a tenant, not read unfiltered."""

    def setUp(self) -> None:
        self.app = App(token="dev", auth_secret="secret")
        self.addCleanup(self.app.repo.close)
        self.app.repo.save_character(
            {
                "id": "chr_alpha",
                "name": "alpha",
                "card": {},
                "created_at": 1.0,
                "tenant_id": "alpha",
            }
        )
        self.alpha = new_memory(
            "fact", "alpha fact", created_at=2.0, meta={"character_id": "chr_alpha"}
        )
        self.pathless = new_memory("fact", "pathless default text", created_at=2.0)
        self.app.repo.save_memory(self.alpha)
        self.app.repo.save_memory(self.pathless)

    def _principal(self, tenant_id: str) -> None:
        token = set_principal({"tenant_id": tenant_id})
        self.addCleanup(reset_principal, token)

    def test_cross_tenant_single_item_read_is_not_found(self):
        self._principal("beta")
        # Straight at the repository: the row's stored path decides.
        self.assertIsNone(
            self.app.repo.get_memory(self.alpha.id, tenant_id=current_tenant())
        )
        # A pathless row belongs to ``default``; beta reads it by id in the
        # bulk preview, and must not find it there either.
        preview = self.app.preview_bulk_memories(
            {"operation": "delete", "ids": [self.pathless.id]}
        )
        self.assertEqual(preview["matched"], 0)

    def test_same_tenant_read_works(self):
        self._principal("default")
        shown = self.app.repo.get_memory(
            self.pathless.id, tenant_id=current_tenant()
        )
        self.assertIsNotNone(shown)
        preview = self.app.preview_bulk_memories(
            {"operation": "delete", "ids": [self.pathless.id]}
        )
        self.assertEqual(preview["matched"], 1)

    def test_forget_topic_preview_hides_a_foreign_pathless_row(self):
        self._principal("beta")
        preview = self.app.preview_forget_topic(
            {"topic": "pathless default text", "threshold": 0.1}
        )
        self.assertEqual(preview["matched"], 0)
        self.assertEqual(preview["samples"], [])
        applied = self.app.forget_topic(
            {
                "topic": "pathless default text",
                "threshold": 0.1,
                "confirmation_token": preview["confirmation_token"],
            }
        )
        self.assertEqual(applied["applied"], 0)

    def test_forget_topic_preview_still_sees_the_tenant_own_row(self):
        self._principal("default")
        preview = self.app.preview_forget_topic(
            {"topic": "pathless default text", "threshold": 0.1}
        )
        self.assertEqual(preview["matched"], 1)
        self.assertEqual(preview["samples"][0]["text"], "pathless default text")


if __name__ == "__main__":
    unittest.main()
