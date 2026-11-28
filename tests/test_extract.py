import unittest

from lares.extract import extract_memories


class ExtractTests(unittest.TestCase):
    def test_preference(self):
        items = extract_memories("I prefer tea over coffee.")
        self.assertEqual(items[0]["kind"], "preference")
        self.assertEqual(items[0]["importance"], 0.7)

    def test_promise(self):
        items = extract_memories("I promise to call you tomorrow.")
        self.assertEqual(items[0]["kind"], "promise")

    def test_event(self):
        items = extract_memories("I adopted a cat named Miso.")
        self.assertEqual(items[0]["kind"], "event")

    def test_remember_fact(self):
        items = extract_memories("Remember that I have a gallery opening.")
        self.assertEqual(items[0]["kind"], "fact")
        self.assertEqual(items[0]["importance"], 0.8)

    def test_skips_non_first_person_small_talk(self):
        self.assertEqual(extract_memories("Hello there."), [])

    def test_cjk_event(self):
        items = extract_memories("我养了一只猫，叫味增。")
        self.assertEqual(items[0]["kind"], "event")

    def test_cjk_preference_and_negation(self):
        self.assertEqual(extract_memories("我喜欢喝茶。")[0]["kind"], "preference")
        items = extract_memories("我不再喜欢绿茶了。")
        self.assertEqual(items[0]["kind"], "preference")

    def test_cjk_promise(self):
        self.assertEqual(extract_memories("我明天会去看展览。")[0]["kind"], "promise")

    def test_cjk_requires_first_person(self):
        self.assertEqual(extract_memories("今天天气不错。"), [])

    def test_respects_max_items(self):
        text = "I like tea. I like coffee. I like rain. I like snow."
        self.assertEqual(len(extract_memories(text, max_items=2)), 2)


if __name__ == "__main__":
    unittest.main()
