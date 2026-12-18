import contextlib
import io
import json
import unittest
from unittest import mock

from lares import cli


class FakeRepository:
    def __init__(self, characters=None, entries=None):
        self.characters = characters or {}
        self.entries = entries or {}
        self.closed = False

    def get_character(self, character_id, tenant_id=None):
        return self.characters.get(character_id)

    def list_lore_entries(self, character_id):
        return list(self.entries.get(character_id, []))

    def close(self):
        self.closed = True


def entry(entry_id, keys, content, priority=0, ordinal=0, enabled=1):
    return {"id": entry_id, "keys": keys, "secondary_keys": [],
            "content": content, "priority": priority, "position": "after",
            "enabled": enabled, "ordinal": ordinal}


def run(repo, *argv):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch("lares.factory.build_repository", return_value=repo), \
            mock.patch("lares.factory.build_app",
                       side_effect=AssertionError("the CLI must not build a model app")), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["lore", "test", *argv])
    return code, out.getvalue(), err.getvalue()


class LoreCliTests(unittest.TestCase):
    def test_an_unknown_character_exits_two(self):
        repo = FakeRepository()
        code, out, err = run(repo, "--character", "chr_missing", "--text", "rain")

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "error: character not found")
        self.assertTrue(repo.closed)

    def test_a_card_without_a_book_exits_three(self):
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}})
        code, out, err = run(repo, "--character", "chr_demo", "--text", "rain")

        self.assertEqual(code, 3)
        self.assertEqual(out, "")
        self.assertEqual(err.strip(), "lore: no character_book")

    def test_the_selected_rows_print_first_with_a_text_hash(self):
        rows = [
            entry("off", ["rain"], "Rain is off.", priority=9, enabled=0),
            entry("hit", ["rain"], "Rain at night.", priority=5),
            entry("miss", ["snow"], "Snow.", priority=1),
        ]
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}}, {"chr_demo": rows})
        code, out, err = run(repo, "--character", "chr_demo", "--text", "rain")

        self.assertEqual(code, 0, err)
        lines = out.strip().splitlines()
        self.assertTrue(lines[0].startswith("selected hit: matched key=rain"))
        self.assertTrue(lines[1].startswith("dropped  off: disabled"))
        self.assertTrue(lines[2].startswith("dropped  miss: no_match"))
        self.assertTrue(lines[-1].startswith("text-hash: "))
        self.assertNotIn("rain", lines[-1])

    def test_json_prints_the_same_rows_as_one_object(self):
        rows = [entry("hit", ["rain"], "Rain at night.", priority=5)]
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}}, {"chr_demo": rows})
        code, out, err = run(
            repo, "--character", "chr_demo", "--text", "rain", "--json"
        )

        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(set(payload), {"text_hash", "trace"})
        self.assertEqual(payload["trace"][0]["entry_id"], "hit")
        self.assertEqual(payload["trace"][0]["reason"], "matched")
        self.assertNotIn("rain at night", out.lower())

    def test_the_command_never_builds_a_model_app(self):
        # ``run`` patches build_app to raise, so a model-bearing implementation
        # fails this test even if its other output looks right.
        repo = FakeRepository({"chr_demo": {"id": "chr_demo"}},
                              {"chr_demo": [entry("hit", ["rain"], "Rain.")]})
        code, _, err = run(repo, "--character", "chr_demo", "--text", "rain")

        self.assertEqual(code, 0, err)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
