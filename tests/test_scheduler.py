import unittest

from lares.repository import InMemoryRepository
from lares.scheduler import ProactiveScheduler
from lares.service import App


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.clock = {"t": 1000.0}
        self.app = App(
            repository=InMemoryRepository(), clock=lambda: self.clock["t"]
        )
        self.character = self.app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        self.conversation = self.app.create_conversation(
            {"character_id": self.character["id"]}
        )
        self.app.post_message(
            self.conversation["id"],
            {"text": "I prefer tea."},
            now=self.clock["t"],
        )
        self.scheduler = ProactiveScheduler(
            self.app, min_idle=3600, quiet=(0, 0)
        )

    def test_not_idle_is_not_selected(self):
        result = self.scheduler.tick(now=self.clock["t"] + 10)
        self.assertEqual(result.scanned, 1)
        self.assertEqual(result.eligible, 0)
        self.assertEqual(result.selected, 0)

    def test_idle_conversation_is_selected_and_recorded(self):
        result = self.scheduler.tick(now=self.clock["t"] + 7200)
        self.assertEqual(result.eligible, 1)
        self.assertEqual(result.selected, 1)
        self.assertEqual(result.recorded, 1)
        self.assertEqual(len(self.app.list_proactive(self.character["id"])), 1)

    def test_quiet_hours_suppress_selection(self):
        scheduler = ProactiveScheduler(
            self.app, min_idle=0, quiet=(0, 23)
        )
        result = scheduler.tick(now=12 * 3600)
        self.assertEqual(result.selected, 0)


if __name__ == "__main__":
    unittest.main()
