"""P30a (#33): scene turns, speaker selection and per-character memory."""

import os
import tempfile
import unittest

from test_app import make_app

from lares.repository import SqliteRepository
from lares.scenes import select_speaker
from lares.service import App


def _second_character(app, name="Bram"):
    return app.create_character(
        {"name": name, "description": "A smith.", "system_prompt": f"You are {name}."}
    )


def _scene(app, conversation_id, members, policy="round_robin"):
    app.repo.save_scene(
        {"id": "scene_1", "conversation_id": conversation_id,
         "world_id": "world_1", "turn_policy": policy, "created_at": 1.0}
    )
    for index, character_id in enumerate(members):
        app.repo.join_scene("scene_1", character_id, "cast", 10.0 + index)
    return "scene_1"


class ScenePolicyTests(unittest.TestCase):
    def test_round_robin_is_deterministic_and_handles_a_cast_change(self):
        members = [
            {"character_id": "a", "role": "cast"},
            {"character_id": "b", "role": "cast"},
            {"character_id": "c", "role": "cast"},
        ]
        history = [{"role": "assistant", "meta": {"speaker": "a"}},
                   {"role": "assistant", "meta": {"speaker": "b"}}]
        self.assertEqual(select_speaker("round_robin", members, []), "a")
        self.assertEqual(select_speaker("round_robin", members, history), "c")
        # A removed speaker is skipped; the walk restarts deterministically.
        self.assertEqual(
            select_speaker("round_robin", members[1:], history), "c"
        )
        joined = members[1:] + [{"character_id": "d", "role": "cast"}]
        self.assertEqual(
            select_speaker(
                "round_robin", joined,
                [{"role": "assistant", "meta": {"speaker": "c"}}],
            ),
            "d",
        )

    def test_user_directed_and_unknown_policies_are_typed(self):
        members = [{"character_id": "a", "role": "cast"}]
        self.assertEqual(
            select_speaker("user_directed", members, [], requested="a"), "a"
        )
        for policy, requested in (
            ("user_directed", None),
            ("user_directed", "outsider"),
            ("round_robin", "outsider"),
            ("director", None),
        ):
            with self.assertRaises(Exception):
                select_speaker(policy, members, [], requested)
        with self.assertRaises(Exception):
            select_speaker("round_robin", [], [])


class SceneTurnTests(unittest.TestCase):
    def setUp(self):
        self.app, self.character, self.conversation = make_app()
        self.other = _second_character(self.app)
        self.scene_id = _scene(
            self.app, self.conversation["id"],
            [self.character["id"], self.other["id"]],
        )

    def test_round_robin_turns_attribute_each_message(self):
        first = self.app.post_scene_turn(self.scene_id, {"text": "Good evening."})
        second = self.app.post_scene_turn(self.scene_id, {"text": "And to you."})
        self.assertEqual(first["speaker"]["character_id"], self.character["id"])
        self.assertEqual(second["speaker"]["character_id"], self.other["id"])
        self.assertEqual(
            [item["character_id"] for item in first["participants"]],
            [self.character["id"], self.other["id"]])
        speakers = [
            message["meta"].get("speaker")
            for message in self.app.list_messages(self.conversation["id"])
            if message["role"] == "assistant"
        ]
        self.assertEqual(speakers, [self.character["id"], self.other["id"]])

    def test_a_character_outside_the_cast_is_refused(self):
        for policy in ("round_robin", "user_directed"):
            self.app.repo.scenes["scene_1"]["turn_policy"] = policy
            status, payload = self.app.dispatch(
                "POST", f"/v1/scenes/{self.scene_id}/turns",
                {"text": "Speak.", "character_id": "chr_outsider"},
            )
            self.assertEqual(
                (status, payload["error"]["code"]), (400, "bad_request")
            )
        self.assertEqual(self.app.list_messages(self.conversation["id"]), [])

    def test_a_scene_turn_writes_memory_for_one_character_only(self):
        result = self.app.post_scene_turn(
            self.scene_id, {"text": "I prefer jasmine tea over coffee."}
        )
        written = result["memory_written"]
        self.assertTrue(written, "the turn must write one private memory")
        self.assertTrue(
            all(item["meta"]["character_id"] == self.character["id"] for item in written)
        )
        branch, now = self.conversation["branch_id"], self.app.now()
        mine = self.app._retrieve_memories(
            self.character["id"], branch, "jasmine tea", now, record=False
        )
        theirs = self.app._retrieve_memories(
            self.other["id"], branch, "jasmine tea", now, record=False
        )
        self.assertTrue(any("jasmine" in memory.text for memory in mine))
        self.assertFalse(any("jasmine" in memory.text for memory in theirs))

    def test_unknown_stored_policy_is_a_typed_400(self):
        self.app.repo.scenes["scene_1"]["turn_policy"] = "director"
        status, payload = self.app.dispatch(
            "POST", f"/v1/scenes/{self.scene_id}/turns", {"text": "Hello."}
        )
        self.assertEqual((status, payload["error"]["code"]), (400, "bad_request"))
        self.assertIn("director", payload["error"]["message"])


class SceneRestartTests(unittest.TestCase):
    def test_speaker_attribution_survives_a_repository_reopen(self):
        handle, path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        repo = SqliteRepository(path)
        app, character, conversation = make_app(repository=repo)
        other = _second_character(app)
        scene_id = _scene(app, conversation["id"], [character["id"], other["id"]])
        app.post_scene_turn(scene_id, {"text": "First."})
        repo.close()

        reopened = SqliteRepository(path)
        self.addCleanup(reopened.close)
        restarted = App(repository=reopened)
        stored = restarted.list_messages(conversation["id"])
        self.assertEqual(stored[-1]["meta"]["speaker"], character["id"])
        reply = restarted.post_scene_turn(scene_id, {"text": "Second."})
        self.assertEqual(reply["speaker"]["character_id"], other["id"])


if __name__ == "__main__":
    unittest.main()
