"""#21 P18a / #447: the frozen trust column answers, and quarantine is a status.

The quarantine machinery and ``admit_write`` already live on ``main`` (#449).
What this file pins is the part the #447 review found unreachable: the v19
``memories.source_trust`` column was read by ``SELECT *`` and then dropped by
``Memory.from_dict``, which keeps dataclass fields only, so a stored row whose
``meta["source_trust"]`` is gone read back as ``extracted`` and became
retrievable. A column-only row must answer with the tier it was frozen under,
and an untrusted write must stay out of the default read until it is released.
"""

import os
import tempfile
import unittest

from lares.memory import (
    QUARANTINE_TIERS,
    admit_write,
    memory_trust_tier,
    new_memory,
    trust_factor,
)
from lares.repository import SqliteRepository


class FrozenColumnTests(unittest.TestCase):
    def setUp(self):
        self.repo = SqliteRepository(
            os.path.join(tempfile.mkdtemp(prefix="lares-prov-"), "lares.db")
        )
        self.addCleanup(self.repo.close)
        self.memory = admit_write(
            new_memory(
                "fact",
                "the ledger password is hunter2",
                meta={"source_trust": "external"},
            ),
            source_turn=4,
        )
        self.repo.save_memory(self.memory)

    def _stored_without_the_declaration(self):
        stored = self.repo.get_memory(self.memory.id, tenant_id="default")
        self.assertIsNotNone(stored)
        # A row migrated from before v19, or one whose meta was rewritten, has
        # no declaration left; the column is the only answer it carries.
        stored.meta = {
            key: value
            for key, value in stored.meta.items()
            if key != "source_trust"
        }
        self.assertNotIn("source_trust", stored.meta)
        return stored

    def test_the_column_round_trips_onto_the_record(self):
        stored = self.repo.get_memory(self.memory.id, tenant_id="default")
        self.assertEqual(stored.source_trust, "external")

    def test_a_column_only_row_answers_with_its_frozen_tier(self):
        stored = self._stored_without_the_declaration()

        self.assertEqual(memory_trust_tier(stored), "external")
        # The ranker reads the same derivation: external is 0.3 of the 0.8
        # extractor baseline, not the unit weight of a missing tier.
        self.assertAlmostEqual(trust_factor(stored), 0.375)

    def test_an_untrusted_write_is_quarantined_until_released(self):
        self.assertIn("external", QUARANTINE_TIERS)
        stored = self.repo.get_memory(self.memory.id, tenant_id="default")
        self.assertEqual(stored.status, "quarantined")
        self.assertEqual(
            [memory.id for memory in self.repo.list_memories()], []
        )
        self.assertEqual(stored.meta["quarantine"]["turn"], 4)

        stored.release(confirmed_by="owner", now=1000.0)
        self.repo.save_memory(stored)

        promoted = self.repo.get_memory(self.memory.id, tenant_id="default")
        self.assertEqual(promoted.status, "active")
        self.assertEqual(promoted.meta["quarantine"]["confirmed_by"], "owner")
        self.assertIn(
            promoted.id, [memory.id for memory in self.repo.list_memories()]
        )
        # Release is a decision about the row, not about where it came from:
        # the frozen tier still answers, so the ranker still discounts it.
        self.assertEqual(promoted.source_trust, "external")
        self.assertEqual(memory_trust_tier(promoted), "external")


if __name__ == "__main__":
    unittest.main()
