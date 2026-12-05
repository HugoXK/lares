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

from lares.memory import Memory, new_memory
from lares.repository import SqliteRepository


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

    def test_tenant_predicate_is_missing(self):
        # A declared tenant is a claim, not the row's label. Before the fix the
        # reader had no tenant predicate at all, so it answered for any caller.
        self.assertIsNone(self.repo.get_memory(self.alpha.id, tenant_id="beta"))
        self.assertIsNone(self.repo.get_memory(self.beta.id, tenant_id="alpha"))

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
            self.repo._memory_tenant(self.alpha),
            self.repo.get_character("chr_alpha")["tenant_id"],
        )
        self.assertEqual(self.repo._memory_tenant(self.beta), "beta")

        plain = self._memory("no character path")
        dangling = self._memory("dangling path", "chr_missing")
        self.assertEqual(self.repo._memory_tenant(plain), "default")
        self.assertEqual(self.repo._memory_tenant(dangling), "default")

        # A default-fallback row answers a default claim, not a foreign one.
        self.assertIsNotNone(self.repo.get_memory(plain.id, tenant_id="default"))
        self.assertIsNone(self.repo.get_memory(plain.id, tenant_id="beta"))


if __name__ == "__main__":
    unittest.main()
