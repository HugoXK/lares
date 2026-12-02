"""``lares character lint|diff|import`` (#32): offline, JSON-first."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from lares import cli


def _card(**overrides):
    data = {"name": "Aurelia", "description": "A quiet archivist.",
            "personality": "Warm.", "system_prompt": "You are Aurelia.",
            "first_mes": "You're back.", "canon": ["ledger: keeps promises"],
            "boundaries": {"min_age": 18, "nsfw": False}}
    data.update(overrides)
    return {"spec": {"data": data}}


class CharacterCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.card = self.write("clean.json", _card())

    def write(self, name, card=None, raw=None):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(raw if raw is not None else json.dumps(card))
        return path

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["character", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_clean_card_passes_with_empty_findings(self):
        code, out, err = self.run_cli("lint", self.card, "--json")
        self.assertEqual((code, json.loads(out)["findings"]), (0, []), err)

    def test_two_rules_are_reported_together(self):
        card = self.write("two.json", _card(mes_example=5, boundaries={"min_age": 16}))
        code, out, err = self.run_cli("lint", card, "--json")
        codes = {item["code"] for item in json.loads(out)["findings"]}
        self.assertEqual(code, 1, err)
        self.assertLessEqual({"card.tavern.mes_example", "boundaries.min_age"}, codes)

    def test_oversized_prompt_names_the_section(self):
        card = self.write("big.json", _card(system_prompt="x" * 7000))
        code, out, _ = self.run_cli("lint", card, "--json")
        findings = json.loads(out)["findings"]
        self.assertEqual(code, 1)
        self.assertEqual(findings[0]["code"], "budget.prompt.oversized")
        self.assertIn("voice", findings[0]["message"])

    def test_unsafe_card_is_an_error(self):
        card = self.write("unsafe.json", _card(personality="explicit sexual content"))
        code, out, _ = self.run_cli("lint", card, "--json")
        self.assertEqual(code, 1)
        self.assertIn("safety.blocked",
                      {item["code"] for item in json.loads(out)["findings"]})

    def test_broken_json_names_the_path_and_is_not_a_crash(self):
        code, _, err = self.run_cli("lint", self.write("bad.json", raw="{"))
        self.assertEqual(code, 2)
        self.assertIn("not valid JSON", err)

    def test_diff_is_deterministic_and_flags_canon_as_breaking(self):
        other = self.write("b.json", _card(canon=["ledger: forgets promises"]))
        first = self.run_cli("diff", self.card, other, "--json")[1]
        self.assertEqual(first, self.run_cli("diff", self.card, other, "--json")[1])
        payload = json.loads(first)
        self.assertTrue(payload["breaking"])
        canon = [item for item in payload["changes"] if item["path"] == "canon"]
        self.assertEqual(canon[0]["change"], "changed")

    def test_import_refuses_errors_and_leaves_store_untouched(self):
        card = self.write("bad.json", _card(canon=[]))
        out_dir = os.path.join(self.dir, "store")
        code, _, err = self.run_cli("import", card, "--out", out_dir)
        self.assertEqual(code, 3)
        self.assertIn("untouched", err)
        self.assertFalse(os.path.exists(out_dir))

    def test_import_writes_a_native_card_and_keeps_unknown_fields(self):
        card = self.write("tavern.json", _card(creator="someone"))
        out_dir = os.path.join(self.dir, "store")
        code, out, err = self.run_cli("import", card, "--out", out_dir)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), os.path.join(out_dir, "aurelia.json"))
        with open(out.strip(), encoding="utf-8") as handle:
            written = json.load(handle)["spec"]["data"]
        self.assertEqual(written["creator"], "someone")
        self.assertEqual(written["canon"], ["ledger: keeps promises"])
