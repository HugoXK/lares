import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from lares import cli
from lares.leaderboard import rank_entries
from lares.report import category_scores, content_hash

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "leaderboard_entries.json")


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["bench", *argv])
    return code, out.getvalue(), err.getvalue()


def load_entries():
    with open(FIXTURE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_temp(entries, test):
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    with handle:
        json.dump(entries, handle)
    test.addCleanup(os.unlink, handle.name)
    return handle.name


def make_entry(model_id, results):
    report = {
        "schema": "lares.bench.report/1",
        "model": {"id": model_id},
        "prompt": {"version": "persona-rubric@1"},
        "retrieval": {"k": 4, "max_chars": 800},
        "seed": 20261129,
        "cost": {"model_calls": 0, "usd": 0.0},
        "latency": {"wall_ms": 0.0, "note": "offline; not hashed"},
        "results": results,
    }
    report["content_hash"] = content_hash(report)
    return report


class LeaderboardCommandTests(unittest.TestCase):
    def test_verify_accepts_the_fixture(self):
        code, out, err = run_cli("verify", FIXTURE)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "report ok: 3 entries")

    def test_text_output_names_three_ranked_rows(self):
        code, out, err = run_cli("leaderboard", FIXTURE)
        self.assertEqual(code, 0, err)
        lines = out.rstrip("\n").split("\n")
        self.assertEqual(lines[0], "CompanionBench leaderboard: 3 entries")
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[1].startswith("1. reference-deterministic"))
        self.assertTrue(lines[2].startswith("2. reference-zulu"))
        self.assertTrue(lines[3].startswith("3. reference-broad"))

    def test_json_rows_carry_the_documented_fields(self):
        code, out, err = run_cli("leaderboard", FIXTURE, "--json")
        self.assertEqual(code, 0, err)
        rows = json.loads(out)
        self.assertEqual([row["rank"] for row in rows], [1, 2, 3])
        entries = {item["content_hash"]: item for item in load_entries()}
        for row in rows:
            for key in ("model", "overall", "categories", "content_hash",
                        "cost_usd", "latency_ms"):
                self.assertIn(key, row)
            entry = entries[row["content_hash"]]
            scores = category_scores(entry)
            self.assertAlmostEqual(row["overall"], sum(scores.values()) / len(scores))
            self.assertEqual(row["model"], entry["model"]["id"])
            self.assertEqual(row["cost_usd"], entry["cost"]["usd"])
            self.assertEqual(row["latency_ms"], entry["latency"]["wall_ms"])

    def test_two_runs_are_byte_identical(self):
        self.assertEqual(run_cli("leaderboard", FIXTURE)[1],
                         run_cli("leaderboard", FIXTURE)[1])
        self.assertEqual(run_cli("leaderboard", FIXTURE, "--json")[1],
                         run_cli("leaderboard", FIXTURE, "--json")[1])


class RankingTests(unittest.TestCase):
    def test_equal_overall_is_broken_by_the_worse_smallest_category(self):
        rows = json.loads(run_cli("leaderboard", FIXTURE, "--json")[1])
        self.assertAlmostEqual(rows[1]["overall"], rows[2]["overall"])
        self.assertGreater(rows[1]["worst"], rows[2]["worst"])
        # model.id would order them the other way, so the worst score decided it.
        self.assertLess(rows[2]["model"], rows[1]["model"])

    def test_worst_category_is_the_union_with_missing_scoring_zero(self):
        wide = make_entry("reference-zulu",
                          {"alpha": {"passed": True}, "beta": {"passed": True}})
        narrow = make_entry("reference-alpha", {"alpha": {"passed": True}})
        rows = rank_entries([narrow, wide])
        self.assertEqual([row["model"] for row in rows],
                         ["reference-zulu", "reference-alpha"])
        self.assertEqual([row["worst"] for row in rows], [1.0, 0.0])
        self.assertAlmostEqual(rows[0]["overall"], 1.0)
        self.assertAlmostEqual(rows[1]["overall"], 1.0)

    def test_ranking_calls_category_scores_instead_of_reimplementing_it(self):
        entry = make_entry("reference-deterministic", {"companionbench": {"passed": True}})
        with mock.patch("lares.leaderboard.category_scores",
                        return_value={"hacked": 0.25}) as patched:
            rows = rank_entries([entry])
        patched.assert_called_once_with(entry)
        self.assertAlmostEqual(rows[0]["overall"], 0.25)


class RejectionTests(unittest.TestCase):
    def test_duplicate_content_hash_exits_one_on_stderr(self):
        entries = load_entries()
        entries[2] = entries[0]
        path = write_temp(entries, self)
        code, out, err = run_cli("leaderboard", path)
        self.assertEqual(code, 1)
        self.assertIn("error: duplicate report content_hash", err)
        self.assertIn(entries[0]["content_hash"].split(":", 1)[1][:16], err)
        self.assertNotIn("CompanionBench leaderboard", out)

    def test_unadmitted_entry_reuses_the_verify_message(self):
        entries = load_entries()
        del entries[0]["prompt"]["version"]
        path = write_temp(entries, self)
        verify_code, verify_out, _ = run_cli("verify", path)
        code, out, err = run_cli("leaderboard", path)
        self.assertEqual((verify_code, code), (1, 1))
        self.assertEqual(out, verify_out)
        self.assertIn("missing field 'prompt.version'", out)

    def test_empty_leaderboard_is_accepted(self):
        path = write_temp([], self)
        code, out, err = run_cli("leaderboard", path)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), "CompanionBench leaderboard: 0 entries")

    def test_missing_path_is_a_usage_error(self):
        code, out, err = run_cli("leaderboard")
        self.assertEqual(code, 2)
        self.assertIn("requires", err)

    def test_malformed_json_is_a_clean_error(self):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                             encoding="utf-8")
        with handle:
            handle.write("{not json")
        self.addCleanup(os.unlink, handle.name)
        code, out, err = run_cli("leaderboard", handle.name)
        self.assertEqual(code, 1)
        self.assertIn("error:", err)
