import unittest

from lares.memory import new_memory
from lares.runtime import LarState
from lares.store import Store


class StoreTests(unittest.TestCase):
    def test_memories_roundtrip(self):
        store = Store()
        memory = new_memory("fact", "The keeper likes tea.", created_at=1.0)
        store.add_memory(memory)

        loaded = store.memories()

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].text, memory.text)
        self.assertEqual(loaded[0].keywords, memory.keywords)
        self.assertEqual(loaded[0].branch_id, memory.branch_id)
        store.close()

    def test_state_roundtrip(self):
        store = Store()
        state = LarState(lar_id="aurelia", affinity=0.4)
        store.save_state(state)

        loaded = store.get_state("aurelia")

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.lar_id, "aurelia")
        self.assertAlmostEqual(loaded.affinity, 0.4)
        store.close()


if __name__ == "__main__":
    unittest.main()
