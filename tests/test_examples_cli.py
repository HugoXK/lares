import threading
import unittest

from examples.cli_companion.main import Companion
from examples.common.client import LaresClient
from lares.app import App
from lares.server import LaresServer


class ExampleCliTests(unittest.TestCase):
    """Drive the shipped example against a real, in-process Lares server."""

    def setUp(self):
        self.server = LaresServer(App(), port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        port = self.server.server_address[1]
        self.client = LaresClient("http://127.0.0.1:{}".format(port))
        self.character = self.client.create_character(
            name="Aurelia", description="A quiet archivist.", personality="Warm.",
            system_prompt="You are Aurelia.", greeting="You're back.",
        )
        self.companion = Companion(self.client, self.character["id"])

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_streamed_reply_arrives_in_chunks(self):
        self.companion.handle("I prefer tea over coffee.")
        chunks = [
            chunk
            for chunk in self.client.stream_message(
                self.companion.conversation_id, "What do I like to drink?"
            )
            if chunk
        ]
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("tea", "".join(chunks).casefold())

    def test_memory_command_finds_the_seeded_preference(self):
        self.companion.handle("I prefer tea over coffee.")
        output = self.companion.handle("/memory tea")
        self.assertIn("tea", output.casefold())
        self.assertNotEqual(output, "no relics matched")

    def test_branch_and_rollback_change_the_history(self):
        self.companion.handle("I prefer tea over coffee.")
        original = self.companion.conversation_id
        self.assertGreaterEqual(len(self.client.get_messages(original)), 2)
        branched = self.companion.handle("/branch")
        child = self.companion.conversation_id
        self.assertNotEqual(child, original)
        self.assertIn(child, branched)
        self.assertGreaterEqual(len(self.client.get_messages(child)), 2)
        rolled_back = self.companion.handle("/rollback 0")
        self.assertIn("turn 0", rolled_back)
        self.assertEqual(self.client.get_messages(child), [])
