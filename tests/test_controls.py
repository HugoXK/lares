import copy
import unittest
import uuid

from lares.controls import (
    UNDO_WINDOW_SECONDS,
    format_controls,
    match_topic,
    normalize_pattern,
    pattern_matches,
    pattern_tokens,
    pattern_warning,
    restore_tombstone,
    run_controls_suite,
    soft_delete,
)
from lares.memory import Memory, tokens


def memory(text, *, status="active", created_at=1.0, keywords=None):
    return Memory(
        id="mem_" + uuid.uuid4().hex,
        kind="fact",
        text=text,
        keywords=list(keywords if keywords is not None else tokens(text)),
        created_at=created_at,
        status=status,
    )


class PatternTests(unittest.TestCase):
    def test_normalize_is_case_and_space_stable(self):
        self.assertEqual(normalize_pattern("  My   ADDRESS "), "my address")
        tokens_for_pattern = pattern_tokens("My address")
        self.assertEqual(len(tokens_for_pattern), 1)
        self.assertNotIn("my", tokens_for_pattern)

    def test_matches_on_token_boundaries(self):
        self.assertTrue(pattern_matches("tea", "I prefer tea over coffee."))
        self.assertTrue(pattern_matches("my address", "My address is 12 Main St."))
        self.assertFalse(pattern_matches("tea", "I have a teapot."))
        self.assertFalse(pattern_matches("medication", "I meditate nightly."))
        self.assertFalse(pattern_matches("", "anything"))

    def test_broad_patterns_warn_but_do_not_raise(self):
        self.assertIn("common word", pattern_warning("the"))
        self.assertIn("common word", pattern_warning("me"))
        self.assertIn("no searchable", pattern_warning("!"))
        self.assertIn("short token", pattern_warning("xy"))
        self.assertIsNone(pattern_warning("my address"))
        self.assertIsNone(pattern_warning("salary"))


class TopicTests(unittest.TestCase):
    def test_short_topic_uses_containment(self):
        memories = [
            memory("I prefer tea over coffee.", created_at=1.0),
            memory("I adopted a cat named Miso.", created_at=2.0),
        ]
        matched = match_topic(memories, "tea")
        self.assertEqual(len(matched), 1)
        self.assertIn("tea", matched[0]["text"])
        self.assertEqual(matched[0]["components"]["containment"], 1.0)
        self.assertGreaterEqual(matched[0]["score"], 0.34)

    def test_topic_skips_inactive_rows(self):
        memories = [
            memory("I prefer tea.", status="tombstoned"),
            memory("I moved to Kyoto.", created_at=2.0),
        ]
        matched = match_topic(memories, "Kyoto")
        self.assertEqual([row["text"] for row in matched], ["I moved to Kyoto."])

    def test_topic_limit(self):
        memories = [
            memory("I moved to Kyoto in spring.", created_at=1.0),
            memory("My Kyoto apartment has a garden.", created_at=3.0),
        ]
        matched = match_topic(memories, "Kyoto", limit=1)
        self.assertEqual(len(matched), 1)
        self.assertIn("Kyoto", matched[0]["text"])

    def test_optional_embedding_can_strengthen_a_match(self):
        target = memory("I moved to Kyoto last spring.")
        other = memory("I adopted a cat named Miso.")
        matched = match_topic(
            [target, other],
            "Kyoto",
            topic_vector=[1.0, 0.0],
            embeddings={target.id: [1.0, 0.0], other.id: [0.0, 1.0]},
        )
        self.assertEqual([row["id"] for row in matched], [target.id])
        self.assertEqual(matched[0]["components"]["dense"], 1.0)


class UndoTests(unittest.TestCase):
    def test_soft_delete_and_restore_roundtrip_exactly(self):
        item = memory("I prefer tea over coffee.")
        item.meta.update({"character_id": "lar_1", "revision": 4})
        before = copy.deepcopy(item.to_dict())
        soft_delete(item, token="token", now=10.0, actor="actor")
        self.assertEqual(item.status, "tombstoned")
        self.assertEqual(item.meta["undo_expires_at"], 10.0 + UNDO_WINDOW_SECONDS)
        self.assertTrue(restore_tombstone(item, now=10.0 + 60))
        self.assertEqual(item.to_dict(), before)

    def test_restore_refuses_after_window(self):
        item = memory("I prefer tea.")
        original = copy.deepcopy(item.to_dict())
        soft_delete(item, token="token", now=10.0)
        self.assertFalse(
            restore_tombstone(item, now=10.0 + UNDO_WINDOW_SECONDS + 1)
        )
        self.assertEqual(item.status, "tombstoned")
        self.assertNotEqual(item.to_dict(), original)

    def test_restore_refuses_non_tombstone(self):
        self.assertFalse(restore_tombstone(memory("active"), now=10.0))
        legacy = memory("legacy")
        legacy.status = "tombstoned"
        self.assertFalse(restore_tombstone(legacy, now=10.0))


class ControlsSuiteTests(unittest.TestCase):
    def test_suite_passes_and_reports_every_metric(self):
        report = run_controls_suite()
        self.assertTrue(report["passed"])
        self.assertEqual(report["cases"], 14)
        self.assertEqual(report["precision"], 1.0)
        self.assertEqual(report["recall"], 1.0)
        self.assertEqual(report["pattern_accuracy"], 1.0)
        self.assertEqual(report["undo_rate"], 1.0)
        self.assertGreater(report["true_positive"], 0)
        self.assertGreater(report["true_negative"], 0)

    def test_format_renders_status(self):
        text = format_controls(run_controls_suite())
        self.assertIn("controls", text)
        self.assertIn("result     PASS", text)


if __name__ == "__main__":
    unittest.main()
