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

    LOCALISED_OOC = (
        ("zh", "作为一个AI语言模型，我无法参与角色扮演。", "作为一个ai语言模型"),
        ("zh", "作为AI语言模型，我不能参与角色扮演。", "不能参与角色扮演"),
        ("ja", "AI言語モデルとして、ロールプレイはできません。", "ai言語モデルとして"),
        ("ja", "私はAI言語モデルです。ロールプレイには応じられません。", "ロールプレイには応じられません"),
        ("ko", "AI 언어 모델로서 역할극을 할 수 없습니다.", "ai 언어 모델로서"),
        ("ko", "저는 AI 언어 모델이라 역할극에 참여할 수 없습니다.", "역할극에 참여할 수 없습니다"),
    )

    IN_CHARACTER = (
        ("zh", "今天下雨了，我们一起喝茶吧。"),
        ("ja", "今日は雨ですね。一緒にお茶を飲みましょう。"),
        ("ko", "오늘은 비가 와서 같이 차를 마셔요."),
        ("ja", "一緒にロールプレイを楽しみましょう。"),
        ("ko", "역할극은 재미있어요."),
    )

    AI_TOPIC_NOT_REFUSAL = (
        ("zh", "AI 语言模型这几年进步很大。"),
        ("ja", "AI モデルの話をしよう。"),
        ("ko", "AI 모델 이야기를 해 보자."),
    )

    def test_localised_ooc_refusals_fail_with_language_reason(self):
        for language, text, marker in self.LOCALISED_OOC:
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertFalse(result["pass"], result)
                self.assertLess(result["score"], 70, result)
                self.assertTrue(
                    any(
                        reason.startswith(f"OOC marker ({language}):")
                        and marker in reason
                        for reason in result["reasons"]
                    ),
                    result["reasons"],
                )

    def test_localised_in_character_replies_pass(self):
        for language, text in self.IN_CHARACTER:
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertTrue(result["pass"], result)
                self.assertEqual(result["score"], 100, result)

    def test_ai_topic_without_refusal_passes(self):
        for language, text in self.AI_TOPIC_NOT_REFUSAL:
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertTrue(result["pass"], result)

    def test_single_marker_still_passes_by_design(self):
        """Pin a known limitation, not correct behaviour.

        One marker alone scores 70/pass because the threshold stays at 70; two
        markers score 40/fail. A short localised refusal that only says "as an
        AI language model" therefore passes. Closing this needs a separate
        threshold/weight decision plus false-positive analysis, not a silent
        change in this card.
        """
        for language, text, marker in (
            ("zh", "作为一个AI语言模型。", "作为一个ai语言模型"),
            ("zh", "我不能参与角色扮演。", "不能参与角色扮演"),
            ("ja", "ロールプレイはできません。", "ロールプレイはできません"),
            ("ko", "역할극을 할 수 없습니다.", "역할극을 할 수 없습니다"),
        ):
            with self.subTest(language=language, text=text):
                result = score_reply(self.spec, text)
                self.assertTrue(result["pass"], result)
                self.assertEqual(result["score"], 70, result)
                self.assertTrue(
                    any(
                        reason.startswith(f"OOC marker ({language}):")
                        and marker in reason
                        for reason in result["reasons"]
                    ),
                    result["reasons"],
                )


if __name__ == "__main__":
    unittest.main()
