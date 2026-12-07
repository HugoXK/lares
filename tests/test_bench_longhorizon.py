"""P64g: the 200-turn suite runs standalone and its red paths are witnessed.

Companion test to ``test_longhorizon.py`` (which pins the suite functions inside
``bench all``). This module pins the *standalone* contract the card asks for:
``bench --suite long-horizon`` with the same ``0/1/2`` exit shape as the other
two v2 suites, plus negative evidence for each of the suite's three red paths -
a planted fact that fell out of the retrieval window, a persona checkpoint that
was requested but never ran, and a superseded fact that is still active.
"""

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from lares import longhorizon
from lares.cli import main
from lares.companionbench import NOW
from lares.llm import DeterministicGateway
from lares.longhorizon import (
    CHECKPOINTS,
    PLANTS,
    SUPERSEDED,
    format_long_horizon,
    run_long_horizon,
)
from lares.memory import new_memory
from lares.repository import InMemoryRepository
from lares.service import App

ROOT = Path(__file__).resolve().parent.parent


def _run(argv):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _app(repository):
    return App(
        repository=repository,
        gateway=DeterministicGateway(),
        clock=lambda: NOW,
    )


class _RecentWindowRepository(InMemoryRepository):
    """Only memories from the last 150 turns stay retrievable.

    The card asked for "keeps only the last 60 memories"; measured on this
    suite the 200 turns leave just 5 memories in the pool, so a 60-deep count
    window never bites (the turn-1 plant is at index 2 of 5). A recency window
    of 150 turns is the same failure at a size this suite actually has: the
    turn-1 plant falls out, the turn-50/100 plants stay in.
    """

    WINDOW_START_TURN = 50

    def list_memories(
        self, character_id=None, branch=None, include_all=False, **kwargs
    ):
        kept = super().list_memories(character_id, branch, include_all, **kwargs)
        if include_all:
            return kept
        return [
            memory
            for memory in kept
            if memory.source_turn is None
            or int(memory.source_turn) >= self.WINDOW_START_TURN
        ]


class _StaleActiveRepository(InMemoryRepository):
    """The superseded Kyoto preference is handed back as still ``active``."""

    def list_memories(
        self, character_id=None, branch=None, include_all=False, **kwargs
    ):
        rows = super().list_memories(character_id, branch, include_all, **kwargs)
        for memory in rows:
            if memory.text == SUPERSEDED:
                memory.status = "active"
        return rows


class DoubleSharedReadTests(unittest.TestCase):
    """Every double that overrides ``list_memories`` must forward the bindings.

    The service passes ``shared_ids``/``tenant_id``; a double that swallowed them
    would either die with a ``TypeError`` or hand back rows the caller may not
    read. A live share proves forwarding actually happens, and a revoke proves
    the real admission rule still runs underneath.
    """

    TENANT = "default"
    PROFILE = "mem_double_profile"

    def _repo_with_share(self, repository_class):
        repo = repository_class()
        author = "lar_profile_double"
        repo.save_character(
            {
                "id": author,
                "name": "Profile Author",
                "card": {"name": "Profile Author"},
                "created_at": 1.0,
                "tenant_id": self.TENANT,
            }
        )
        repo.save_memory(
            new_memory(
                "fact",
                "the user lives in Berlin",
                id=self.PROFILE,
                created_at=1.0,
                source_turn=200,
                meta={
                    "scope": "user_profile",
                    "user_id": "u1",
                    "character_id": author,
                },
            )
        )
        repo.grant_share(
            tenant_id=self.TENANT,
            memory_id=self.PROFILE,
            grantee_kind="character",
            grantee_id="char_reader",
            granted_by="u1",
        )
        return repo

    def test_each_double_admits_a_live_share_and_refuses_a_revoked_one(self):
        doubles = (
            _RecentWindowRepository,
            _StaleActiveRepository,
            _WrongSourceTurnRepository,
        )
        for repository_class in doubles:
            with self.subTest(double=repository_class.__name__):
                repo = self._repo_with_share(repository_class)
                listed = repo.list_memories(
                    character_id="char_reader",
                    shared_ids={self.PROFILE},
                    tenant_id=self.TENANT,
                )
                self.assertEqual([memory.id for memory in listed], [self.PROFILE])

                # No tenant claim: the same id is only a hint and admits nothing.
                self.assertEqual(
                    repo.list_memories(
                        character_id="char_reader", shared_ids={self.PROFILE}
                    ),
                    [],
                )

                repo.revoke_share(
                    tenant_id=self.TENANT,
                    memory_id=self.PROFILE,
                    grantee_kind="character",
                    grantee_id="char_reader",
                )
                self.assertEqual(
                    repo.list_memories(
                        character_id="char_reader",
                        shared_ids={self.PROFILE},
                        tenant_id=self.TENANT,
                    ),
                    [],
                )


class GreenBaselineTests(unittest.TestCase):
    def test_three_facts_and_five_persona_rows_all_pass(self):
        report = run_long_horizon()
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["turns"], 200)
        self.assertEqual([row["turn"] for row in report["facts"]], sorted(PLANTS))
        self.assertEqual([row["source_turn"] for row in report["facts"]], sorted(PLANTS))
        self.assertEqual(
            [row["turn"] for row in report["persona"]], list(CHECKPOINTS)
        )
        self.assertTrue(all(row["passed"] for row in report["persona"]), report)
        self.assertFalse(report["contradiction"]["revived"])

    def test_the_human_report_says_pass_on_every_row(self):
        rendered = format_long_horizon(run_long_horizon())
        self.assertIn("Long-horizon suite (200 turns)", rendered)
        for turn in sorted(PLANTS):
            self.assertIn("PASS fact@%d source_turn=%d" % (turn, turn), rendered)
        self.assertIn("PASS contradiction@150", rendered)
        self.assertIn("9 checks, 0 failed", rendered)


class _WrongSourceTurnRepository(InMemoryRepository):
    """The turn-1 plant comes back, but stamped with another turn.

    This is the row the suite must not accept: the text is recalled, yet it
    cannot be shown to come from turn 1, which is the whole point of carrying
    ``source_turn`` through the envelope.
    """

    def list_memories(
        self, character_id=None, branch=None, include_all=False, **kwargs
    ):
        rows = super().list_memories(character_id, branch, include_all, **kwargs)
        for memory in rows:
            if memory.text == PLANTS[1]:
                memory.source_turn = 150
        return rows


class RedFactTests(unittest.TestCase):
    """Red path 1: a planted fact is not recalled with its source_turn."""

    def test_a_window_that_drops_turn_one_goes_red_and_names_turn_one(self):
        report = run_long_horizon(app_factory=lambda: _app(_RecentWindowRepository()))
        self.assertFalse(report["passed"])
        row = next(row for row in report["facts"] if row["turn"] == 1)
        self.assertFalse(row["recalled"])
        self.assertIn("turn 1", row["reason"])
        self.assertIn("FAIL fact@1", format_long_horizon(report))

    def test_a_fact_recalled_with_the_wrong_source_turn_goes_red(self):
        report = run_long_horizon(app_factory=lambda: _app(_WrongSourceTurnRepository()))
        self.assertFalse(report["passed"])
        row = next(row for row in report["facts"] if row["turn"] == 1)
        self.assertFalse(row["recalled"])
        self.assertEqual(row["source_turn"], 150)
        self.assertIn("with its source_turn", row["reason"])
        self.assertIn("FAIL fact@1", format_long_horizon(report))


class RedPersonaTests(unittest.TestCase):
    """Red path 2: a requested checkpoint that never ran is a failure, not a skip."""

    def test_a_checkpoint_that_never_ran_goes_red_and_names_it(self):
        report = run_long_horizon(checkpoints=(40, 999))
        self.assertFalse(report["passed"])
        row = next(row for row in report["persona"] if row["turn"] == 999)
        self.assertFalse(row["passed"])
        self.assertIn("999", row["reason"])
        self.assertIn("FAIL persona@999", format_long_horizon(report))

    def test_the_canonical_checkpoints_still_fail_when_skipped(self):
        report = run_long_horizon(checkpoints=(40, 80))
        missing = [row["turn"] for row in report["persona"] if not row["passed"]]
        self.assertEqual(missing, [120, 160, 200])


class RedRevivalTests(unittest.TestCase):
    """Red path 3: a superseded fact is still active at turn 200."""

    def test_a_superseded_fact_still_active_goes_red_and_names_the_fact(self):
        report = run_long_horizon(app_factory=lambda: _app(_StaleActiveRepository()))
        self.assertTrue(report["contradiction"]["revived"])
        self.assertFalse(report["passed"])
        self.assertIn("turn 120", report["contradiction"]["reason"])
        self.assertIn("FAIL contradiction@150", format_long_horizon(report))


class StandaloneCliTests(unittest.TestCase):
    def test_suite_runs_standalone_and_exits_zero(self):
        code, out, err = _run(["bench", "--suite", "long-horizon"])
        self.assertEqual(code, 0, err)
        self.assertTrue(out.startswith("Long-horizon suite (200 turns)"), out[:200])
        self.assertIn("PASS fact@1 source_turn=1", out)
        self.assertIn("PASS persona@200", out)
        self.assertIn("9 checks, 0 failed", out)

    def test_json_mode_prints_the_report(self):
        code, out, _ = _run(["bench", "--suite", "long-horizon", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(
            (payload["suite"], payload["passed"]), ("long-horizon", True)
        )
        self.assertEqual(len(payload["facts"]), 3)
        self.assertEqual(len(payload["persona"]), 5)

    def test_a_red_suite_exits_one_in_both_modes(self):
        real = longhorizon.run_long_horizon

        def broken(*args, **kwargs):
            return {**real(*args, **kwargs), "passed": False}

        with mock.patch.object(longhorizon, "run_long_horizon", broken):
            for argv in (
                ["bench", "--suite", "long-horizon"],
                ["bench", "--suite", "long-horizon", "--json"],
            ):
                with self.subTest(argv=argv):
                    code, out, _ = _run(argv)
                    self.assertEqual(code, 1, out[-400:])

    def test_cases_stays_adversarial_only(self):
        code, _, err = _run(["bench", "--suite", "long-horizon", "--cases", "x.json"])
        self.assertEqual(code, 2)
        self.assertIn("--cases", err)

    def test_the_makefile_target_sits_inside_ci(self):
        makefile = (ROOT / "Makefile").read_text()
        self.assertIn("\nbench-longhorizon:", makefile)
        ci_line = next(
            line for line in makefile.splitlines() if line.startswith("ci:")
        )
        deps = ci_line.split(":", 1)[1].split()
        self.assertIn("bench-longhorizon", deps)
        self.assertLess(deps.index("bench-multilingual"), deps.index("bench-longhorizon"))
        self.assertLess(deps.index("bench-longhorizon"), deps.index("bench-gate"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
