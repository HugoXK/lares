"""``world_facts_hidden_for`` (#30 P27e): the read side of the knowledge guard.

The output guard needs the facts a character may *not* know, and the set must be
the exact complement of ``world_facts_for`` on the same rows: a guard that
re-scans a fact the prompt already showed is noise, and one that misses a fact
the prompt did not show is a hole. Every case below runs on both adapters.
"""

import unittest

from lares.repository import InMemoryRepository, SqliteRepository

NOW = 1000.0


def _seed(repository):
    repository.save_world({"id": "wld_a", "tenant_id": "t1", "name": "Ashfall"})
    repository.save_world({"id": "wld_b", "tenant_id": "t1", "name": "Second"})
    repository.save_world({"id": "wld_c", "tenant_id": "t2", "name": "Other"})
    for fact in (
        {"id": "f_public", "world_id": "wld_a", "fact": "The river is frozen.",
         "visibility": "public", "valid_from": 0.0, "valid_to": None},
        {"id": "f_faction", "world_id": "wld_a", "fact": "The guild paid the toll.",
         "visibility": "faction", "valid_from": 0.0, "valid_to": None},
        {"id": "f_private", "world_id": "wld_a", "fact": "Aurelia keeps a ledger.",
         "visibility": "private", "valid_from": 0.0, "valid_to": None},
        {"id": "f_secret", "world_id": "wld_a", "fact": "The duke is dead.",
         "visibility": "secret", "valid_from": 0.0, "valid_to": None},
        {"id": "f_future", "world_id": "wld_a", "fact": "The siege begins.",
         "visibility": "public", "valid_from": 2_000.0, "valid_to": None},
        {"id": "f_expired", "world_id": "wld_a", "fact": "The truce holds.",
         "visibility": "public", "valid_from": 0.0, "valid_to": 500.0},
        {"id": "f_other_world", "world_id": "wld_b", "fact": "The gate is barred.",
         "visibility": "public", "valid_from": 0.0, "valid_to": None},
        {"id": "f_other_tenant", "world_id": "wld_c", "fact": "A foreign fact.",
         "visibility": "public", "valid_from": 0.0, "valid_to": None},
    ):
        tenant = "t2" if fact["world_id"] == "wld_c" else "t1"
        repository.save_world_fact(fact, tenant_id=tenant)
    repository.save_character_knowledge({
        "character_id": "chr_a", "fact_id": "f_secret", "knows": True,
        "source": "turn:12",
    })
    return repository


class HiddenFactsTests(unittest.TestCase):
    def repositories(self):
        for repository in (InMemoryRepository(), SqliteRepository(":memory:")):
            self.addCleanup(repository.close)
            yield _seed(repository)

    def hidden(self, repository, as_of=NOW, **kwargs):
        return {
            row["id"] for row in
            repository.world_facts_hidden_for("chr_a", as_of, tenant_id="t1", **kwargs)
        }

    def test_the_hidden_set_is_the_complement_of_the_known_set(self):
        for repository in self.repositories():
            known = {
                row["id"] for row in
                repository.world_facts_for("chr_a", NOW, tenant_id="t1")
            }
            hidden = self.hidden(repository)
            every = {
                row["id"] for row in
                repository.list_world_facts("wld_a", tenant_id="t1")
            } | {
                row["id"] for row in
                repository.list_world_facts("wld_b", tenant_id="t1")
            }
            self.assertEqual(known & hidden, set())
            self.assertEqual(known | hidden, every)

    def test_every_visibility_level_without_an_edge_is_hidden(self):
        for repository in self.repositories():
            hidden = self.hidden(repository)
            self.assertIn("f_faction", hidden)
            self.assertIn("f_private", hidden)
            self.assertNotIn("f_secret", hidden)  # the edge says knows
            self.assertNotIn("f_public", hidden)

    def test_the_timeline_hides_the_future_and_the_past(self):
        for repository in self.repositories():
            hidden = self.hidden(repository)
            self.assertIn("f_future", hidden)
            self.assertIn("f_expired", hidden)
            later = self.hidden(repository, as_of=3000.0)
            self.assertNotIn("f_future", later)
            self.assertIn("f_expired", later)

    def test_a_world_filter_and_a_tenant_filter_apply(self):
        for repository in self.repositories():
            self.assertEqual(self.hidden(repository, world_id="wld_b"), set())
            self.assertEqual(
                repository.world_facts_hidden_for("chr_a", NOW, tenant_id="t2"), []
            )

    def test_the_rows_carry_the_text_a_detector_reads_in_timeline_order(self):
        for repository in self.repositories():
            rows = repository.world_facts_hidden_for("chr_a", NOW, tenant_id="t1")
            self.assertTrue(all(row.get("fact") for row in rows))
            self.assertEqual(rows, sorted(rows, key=lambda row: (
                row["valid_from"] is not None, row["valid_from"] or 0.0, row["id"])))

    def test_a_revoked_edge_puts_the_fact_back_in_the_hidden_set(self):
        for repository in self.repositories():
            repository.save_character_knowledge({
                "character_id": "chr_a", "fact_id": "f_secret", "knows": False,
                "source": "turn:40",
            })
            self.assertIn("f_secret", self.hidden(repository))


if __name__ == "__main__":
    unittest.main()
