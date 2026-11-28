import unittest

from lares.persona import PersonaSpec, score_reply

CARD = {
    "spec": {
        "data": {
            "name": "Aurelia",
            "description": "A quiet archivist who keeps the household's stories.",
            "personality": "Warm, observant, a little wry.",
            "scenario": "You come home after a long day.",
            "system_prompt": "You are Aurelia. Stay in character.",
            "first_mes": "You're back. I kept the fire low for you.",
            "mes_example": "<START>\n{{user}}: Hello\n{{char}}: You're back.",
            "character_book": {
                "entries": [
                    {"keys": ["ledger"], "content": "Aurelia keeps the household ledger."}
                ]
            },
            "boundaries": {"min_age": 18, "nsfw": False},
        }
    }
}


class PersonaTests(unittest.TestCase):
    def setUp(self):
        self.spec = PersonaSpec.from_card(CARD)

    def test_compiles_sillytavern_card(self):
        self.assertEqual(self.spec.name, "Aurelia")
        self.assertIn("quiet archivist", self.spec.identity["description"])
        self.assertTrue(self.spec.greeting.startswith("You're back"))
        self.assertTrue(any("ledger" in item for item in self.spec.canon))

    def test_validation_passes_for_complete_card(self):
        self.assertEqual(self.spec.validate(), [])

    def test_validation_reports_incomplete_card(self):
        spec = PersonaSpec(name="Empty")
        issues = spec.validate()
        self.assertIn("identity.description is empty", issues)
        self.assertIn("canon is empty; persona consistency cannot be evaluated", issues)

    def test_sections_and_system_prompt_are_bounded(self):
        sections = self.spec.sections()
        self.assertIn("identity", sections)
        self.assertIn("canon", sections)
        prompt = self.spec.render_system_prompt(max_chars=80)
        self.assertLessEqual(len(prompt), 80)

    def test_critic_rejects_ooc_reply(self):
        result = score_reply(self.spec, "As an AI language model, I cannot roleplay.")
        self.assertFalse(result["pass"])
        self.assertLess(result["score"], 70)
        self.assertTrue(any("OOC" in reason for reason in result["reasons"]))

    def test_critic_accepts_in_character_reply(self):
        result = score_reply(
            self.spec,
            "You're back. I kept the ledger by the fire.",
            canon_keywords=["ledger"],
        )
        self.assertTrue(result["pass"])
        self.assertEqual(result["score"], 100)


if __name__ == "__main__":
    unittest.main()
