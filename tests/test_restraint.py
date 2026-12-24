"""P35a: restraint caps proactive sends and records every verdict (#79)."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from unittest import mock

from lares.cli import main
from lares.proactive import Candidate
from lares.repository import InMemoryRepository, SqliteRepository
from lares.restraint import (
    UNKNOWN_KIND,
    LedgerEntry,
    Policy,
    allow,
    audit,
    day_bounds,
    entries_from_rows,
    evaluate,
)
from lares.service import App


def candidate(
    kind="check_in", *, gain=0.6, event=0.5, interruption=0.4, cost=0.1
):
    return Candidate(kind, gain, event, interruption, cost, 1000.0)


class RestraintPolicyTests(unittest.TestCase):
    def test_daily_cap_sends_three_and_suppresses_two(self):
        verdicts = evaluate(
            [candidate() for _ in range(5)],
            [],
            Policy(daily_cap=3, quiet=(0, 0)),
            1000.0,
        )
        self.assertEqual(
            [v.outcome for v in verdicts], ["sent"] * 3 + ["suppressed"] * 2
        )
        self.assertEqual({v.reason for v in verdicts[3:]}, {"daily_cap"})

    def test_type_cap_is_separate_from_the_daily_cap(self):
        verdicts = evaluate(
            [candidate("check_in"), candidate("check_in"), candidate("gift")],
            [],
            Policy(daily_cap=10, type_caps={"check_in": 1}, quiet=(0, 0)),
            1000.0,
        )
        self.assertEqual(
            sorted((v.candidate.kind, v.outcome, v.reason or "") for v in verdicts),
            [
                ("check_in", "sent", ""),
                ("check_in", "suppressed", "type_cap"),
                ("gift", "sent", ""),
            ],
        )

    def test_quiet_hours_win_over_high_utility(self):
        first = candidate(gain=10.0, event=10.0, interruption=0.0, cost=0.0)
        self.assertEqual(
            allow(first, [], Policy(quiet=(22, 8)), 22 * 3600).reason,
            "quiet_hours",
        )
        self.assertEqual(
            allow(first, [], Policy(quiet=(22, 8)), 21 * 3600 + 59 * 60).outcome,
            "sent",
        )

    def test_below_floor_is_suppressed_before_the_cap(self):
        verdict = allow(
            candidate(gain=0.0, event=0.0, interruption=1.0, cost=1.0),
            [],
            Policy(daily_cap=0, quiet=(0, 0)),
            1000.0,
        )
        self.assertEqual((verdict.outcome, verdict.reason), (
            "suppressed", "utility_below_floor"
        ))

    def test_same_second_candidates_never_exceed_the_cap(self):
        verdicts = evaluate(
            [candidate("a"), candidate("b")],
            [],
            Policy(daily_cap=1, quiet=(0, 0)),
            1000.0,
        )
        self.assertEqual([v.outcome for v in verdicts], ["sent", "suppressed"])
        self.assertEqual(verdicts[1].reason, "daily_cap")

    def test_ledger_only_counts_sent_rows_inside_the_local_day(self):
        start, until = day_bounds(1000.0)
        entries = [
            LedgerEntry("check_in", start - 1.0),
            LedgerEntry("check_in", start + 1.0),
            LedgerEntry("check_in", until),
        ]
        verdict = evaluate(
            [candidate()], entries, Policy(daily_cap=1, quiet=(0, 0)), 1000.0
        )[0]
        self.assertEqual(verdict.reason, "daily_cap")


    def test_a_pre_restraint_send_counts_against_a_type_cap(self):
        entries = entries_from_rows(
            [
                {
                    "id": "pro_legacy",
                    "created_at": 999.0,
                    "payload": {"reason_code": "sent"},  # no kind was recorded
                }
            ],
            since=0.0,
            until=2000.0,
        )
        self.assertEqual([entry.kind for entry in entries], [UNKNOWN_KIND])
        verdict = allow(candidate("check_in"), entries, Policy(
            daily_cap=10, type_caps={"check_in": 1}, quiet=(0, 0)
        ), 1000.0)
        self.assertEqual(verdict.reason, "type_cap")

    def test_a_recorded_kind_still_only_counts_for_that_kind(self):
        entries = entries_from_rows(
            [
                {
                    "id": "pro_new",
                    "created_at": 999.0,
                    "payload": {"reason_code": "sent", "kind": "nudge"},
                }
            ],
            since=0.0,
            until=2000.0,
        )
        verdict = allow(candidate("check_in"), entries, Policy(
            daily_cap=10, type_caps={"check_in": 1}, quiet=(0, 0)
        ), 1000.0)
        self.assertEqual(verdict.outcome, "sent")

class ServiceRestraintTests(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.app = App(repository=self.repo, clock=lambda: 1000.0)
        self.character = self.app.create_character(
            {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
        )
        self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )

    def _decide(self, candidates, *, cap=3, type_caps=None):
        state = {
            "quiet": [0, 0],
            "max_per_day": cap,
            "sent_today": 0,
            "tz_offset_hours": 0.0,
            "threshold": 0.0,
            "opt_in": True,
        }
        if type_caps is not None:
            state["type_caps"] = type_caps
        return self.app.decide_proactive(
            {
                "candidates": [asdict(item) for item in candidates],
                "state": state,
                "character_id": self.character["id"],
                "user_id": "u1",
            },
            now=1000.0,
        )

    def test_every_candidate_is_recorded_and_capped(self):
        result = self._decide([candidate() for _ in range(5)], cap=3)
        self.assertEqual(len(result["restraint"]), 5)
        self.assertEqual(
            [row["outcome"] for row in result["restraint"]],
            ["sent"] * 3 + ["suppressed"] * 2,
        )
        self.assertEqual(
            [row["reason"] for row in result["restraint"][3:]],
            ["daily_cap", "daily_cap"],
        )

    def test_the_cap_spans_calls_on_the_same_day(self):
        self.assertEqual(len(self._decide([candidate()] * 2, cap=2)["selected"]), 2)
        second = self._decide([candidate()], cap=2)
        self.assertEqual(second["selected"], [])
        self.assertEqual(second["restraint"][0]["reason"], "daily_cap")

    def test_type_caps_reach_the_service(self):
        result = self._decide(
            [candidate("check_in"), candidate("check_in")],
            cap=10,
            type_caps={"check_in": 1},
        )
        self.assertEqual(len(result["selected"]), 1)
        self.assertEqual(result["restraint"][1]["reason"], "type_cap")

    def test_the_ledger_is_not_multiplied_by_conversation_count(self):
        # Two conversations with the same character must not make one stored
        # send count twice, or a cap of three sends once for the whole day.
        self.app.create_conversation(
            {"character_id": self.character["id"], "user_id": "u1"}
        )
        self.assertEqual(len(self._decide([candidate()], cap=3)["selected"]), 1)
        second = self._decide([candidate() for _ in range(3)], cap=3)
        self.assertEqual(len(second["selected"]), 2)
        self.assertEqual(
            [row["reason"] for row in second["restraint"]],
            [None, None, "daily_cap"],
        )

    def test_a_deleted_conversation_does_not_reset_the_daily_cap(self):
        self.assertEqual(len(self._decide([candidate()] * 3, cap=3)["selected"]), 3)
        self.repo.conversations.clear()
        second = self._decide([candidate()] * 3, cap=3)
        self.assertEqual(second["selected"], [])
        self.assertEqual(
            [row["reason"] for row in second["restraint"]],
            ["daily_cap"] * 3,
        )

    def test_a_pre_restraint_row_blocks_a_type_cap(self):
        self.repo.append_proactive(
            {
                "id": "pro_legacy",
                "character_id": self.character["id"],
                "user_id": "u1",
                "kind": "decision",
                "payload": {"candidates": 1, "reason_code": "sent"},
                "decision": {},
                "created_at": 999.0,
            }
        )
        result = self._decide(
            [candidate("check_in")], cap=10, type_caps={"check_in": 1}
        )
        self.assertEqual(result["selected"], [])
        self.assertEqual(result["restraint"][0]["reason"], "type_cap")



class AuditTests(unittest.TestCase):
    def test_audit_counts_only_the_named_user(self):
        rows = [
            {
                "user_id": "u1",
                "created_at": 1000.0,
                "payload": {
                    "restraint_outcomes": [
                        {"kind": "check_in", "outcome": "sent", "reason": None},
                        {"kind": "check_in", "outcome": "suppressed",
                         "reason": "daily_cap"},
                    ]
                },
            },
            {
                "user_id": "u2",
                "created_at": 1000.0,
                "payload": {
                    "restraint_outcomes": [
                        {"kind": "check_in", "outcome": "sent", "reason": None}
                    ]
                },
            },
        ]
        report = audit(rows, user_id="u1")
        self.assertEqual(
            (report["candidates"], report["sent"], report["suppressed"]),
            (2, 1, 1),
        )
        self.assertEqual(report["reasons"], {"daily_cap": 1})


    def test_audit_counts_legacy_sent_rows(self):
        rows = [
            {
                "user_id": "u1",
                "created_at": 900.0,
                "payload": {"candidates": 1, "reason_code": "sent", "kind": "check_in"},
            },
            {
                "user_id": "u1",
                "created_at": 1000.0,
                "payload": {
                    "restraint_outcomes": [
                        {"kind": "check_in", "outcome": "sent", "reason": None},
                        {"kind": "check_in", "outcome": "sent", "reason": None},
                        {"kind": "check_in", "outcome": "suppressed",
                         "reason": "daily_cap"},
                        {"kind": "check_in", "outcome": "suppressed",
                         "reason": "daily_cap"},
                        {"kind": "check_in", "outcome": "suppressed",
                         "reason": "daily_cap"},
                    ]
                },
            },
        ]
        report = audit(rows, user_id="u1")
        self.assertEqual(
            (report["candidates"], report["sent"], report["suppressed"]),
            (6, 3, 3),
        )
        self.assertEqual(report["reasons"], {"daily_cap": 3})
        self.assertEqual(
            [d["created_at"] for d in report["decisions"]],
            [900.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
        )
        self.assertEqual(
            (report["decisions"][0]["kind"], report["decisions"][0]["outcome"]),
            ("check_in", "sent"),
        )


class AuditCliTests(unittest.TestCase):
    def test_cli_audit_prints_counts_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            app = App(repository=SqliteRepository(path), clock=lambda: 1000.0)
            character = app.create_character(
                {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
            )
            app.create_conversation(
                {"character_id": character["id"], "user_id": "u1"}
            )
            try:
                app.decide_proactive(
                    {
                        "candidates": [asdict(candidate()) for _ in range(5)],
                        "state": {
                            "quiet": [0, 0],
                            "max_per_day": 3,
                            "sent_today": 0,
                            "tz_offset_hours": 0.0,
                            "threshold": 0.0,
                            "opt_in": True,
                        },
                        "character_id": character["id"],
                        "user_id": "u1",
                    },
                    now=1000.0,
                )
            finally:
                app.repo.close()

            env = {"LARES_DATABASE_URL": "sqlite:///" + path}
            stdout, stderr = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(
                stdout
            ), contextlib.redirect_stderr(stderr):
                code = main(["proactive", "audit", "--user", "u1", "--json"])
            self.assertEqual(code, 0, stderr.getvalue())
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["candidates"], 5)
            self.assertEqual(report["sent"], 3)
            self.assertEqual(report["suppressed"], 2)
            self.assertEqual(report["reasons"], {"daily_cap": 2})

            stdout = io.StringIO()
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(
                stdout
            ), contextlib.redirect_stderr(io.StringIO()):
                code = main(["proactive", "audit", "--user", "u1"])
            self.assertEqual(code, 0)
            self.assertIn("5 candidates, 3 sent, 2 suppressed", stdout.getvalue())


    def test_cli_audit_legacy_since_boundary_and_user_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            app = App(repository=SqliteRepository(path), clock=lambda: 1000.0)
            character = app.create_character(
                {"name": "Aurelia", "description": "An archivist.", "greeting": "Hi."}
            )
            for user in ("u1", "u2"):
                app.create_conversation(
                    {"character_id": character["id"], "user_id": user}
                )
            state = {
                "quiet": [0, 0],
                "max_per_day": 3,
                "sent_today": 0,
                "tz_offset_hours": 0.0,
                "threshold": 0.0,
                "opt_in": True,
            }
            try:
                app.repo.append_proactive(
                    {
                        "id": "pro_legacy",
                        "character_id": character["id"],
                        "user_id": "u1",
                        "kind": "decision",
                        "payload": {
                            "candidates": 1,
                            "reason_code": "sent",
                            "kind": "check_in",
                        },
                        "decision": {},
                        "created_at": 900.0,
                    }
                )
                for user, count in (("u1", 5), ("u2", 2)):
                    app.decide_proactive(
                        {
                            "candidates": [
                                asdict(candidate()) for _ in range(count)
                            ],
                            "state": dict(state),
                            "character_id": character["id"],
                            "user_id": user,
                        },
                        now=1000.0,
                    )
            finally:
                app.repo.close()

            env = {"LARES_DATABASE_URL": "sqlite:///" + path}

            def run(*argv):
                stdout, stderr = io.StringIO(), io.StringIO()
                with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(
                    stdout
                ), contextlib.redirect_stderr(stderr):
                    code = main(["proactive", "audit", *argv])
                return code, stdout.getvalue(), stderr.getvalue()

            code, out, err = run("--user", "u1", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertEqual(
                (report["candidates"], report["sent"], report["suppressed"]),
                (6, 3, 3),
            )
            self.assertFalse(report["truncated"])
            self.assertTrue(
                any(d["created_at"] == 900.0 and d["outcome"] == "sent"
                    for d in report["decisions"])
            )

            code, out, err = run("--user", "u1", "--since", "1000", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertEqual(
                (report["candidates"], report["sent"], report["suppressed"]),
                (5, 2, 3),
            )

            code, out, err = run("--user", "u2", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertEqual(
                (report["candidates"], report["sent"], report["suppressed"]),
                (2, 2, 0),
            )

            code, out, err = run("--user", "u1", "--since", "nan")
            self.assertEqual(code, 2)
            self.assertIn("error: --since", err)


class ReportCliTests(unittest.TestCase):
    def _seed(self, path, *, second_tenant=False):
        repo = SqliteRepository(path)
        base = dict(
            tenant_id="t1",
            user_id="u1",
            character_id="c1",
            context_json={"idle_hours": 30},
            utility=0.71,
            model_version="rules-v1",
            created_at=1000.0,
        )
        d1 = repo.log_proactive_decision(dict(base, action="nudge"))
        d2 = repo.log_proactive_decision(
            dict(base, action="wait", utility=0.2)
        )
        d3 = repo.log_proactive_decision(
            dict(base, action="nudge", created_at=1060.0)
        )
        repo.record_proactive_outcome(d1["id"], outcome="reply", latency=12.5)
        repo.record_proactive_outcome(d2["id"], outcome="ignore", latency=4.0)
        if second_tenant:
            other = repo.log_proactive_decision(
                dict(
                    base,
                    tenant_id="t2",
                    user_id="u2",
                    action="nudge",
                    created_at=1100.0,
                )
            )
            repo.record_proactive_outcome(
                other["id"], outcome="reply", latency=1.0
            )
        return repo, d1, d2, d3

    def _run(self, env, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(
            stdout
        ), contextlib.redirect_stderr(stderr):
            code = main(["proactive", "report", *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_report_json_matches_repository_and_human_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo, _, _, _ = self._seed(path)
            expected = repo.proactive_ips_report(since=0.0)
            repo.close()
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}

            code, out, err = self._run(env, "--since", "0", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            for key in (
                "decisions",
                "decided",
                "pending",
                "outcome_rate",
                "ips",
                "weights_version",
                "outcomes",
            ):
                self.assertEqual(report[key], expected[key])
            self.assertEqual(report["ips_ci"], list(expected["ips_ci"]))
            self.assertEqual(report["since"], 0.0)
            self.assertIsNone(report["until"])

            code, out, err = self._run(env, "--since", "0")
            self.assertEqual(code, 0, err)
            self.assertIn(
                "proactive report: 3 decisions, 2 decided, 1 pending", out
            )
            self.assertIn("realised outcome rate: 0.500", out)
            self.assertIn("ips estimate: 0.500", out)
            self.assertIn("ips ci: ", out)
            self.assertIn("weights version: 1", out)
            self.assertIn(
                "outcomes: reply=1, ignore=1, mute=0, unsubscribe=0", out
            )

    def test_report_tenant_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo, _, _, _ = self._seed(path, second_tenant=True)
            expected = repo.proactive_ips_report(since=0.0, tenant_id="t1")
            repo.close()
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}

            code, out, err = self._run(
                env, "--since", "0", "--tenant", "t1", "--json"
            )
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertEqual(report["decisions"], 3)
            self.assertEqual(report["decided"], 2)
            self.assertEqual(report["outcomes"]["reply"], 1)
            self.assertEqual(report["decisions"], expected["decisions"])
            self.assertEqual(report["ips"], expected["ips"])

    def test_report_bounds_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lares.db")
            repo, _, _, _ = self._seed(path)
            repo.close()
            env = {"LARES_DATABASE_URL": "sqlite:///" + path}

            code, out, err = self._run(
                env,
                "--since",
                "1970-01-01",
                "--until",
                "2100-01-01",
                "--json",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["decisions"], 3)

            code, out, err = self._run(env, "--until", "999", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertEqual(report["decisions"], 0)
            self.assertEqual(report["decided"], 0)
            self.assertEqual(report["pending"], 0)
            self.assertEqual(report["outcome_rate"], 0.0)
            self.assertEqual(report["ips"], 0.0)
            self.assertEqual(report["ips_ci"], [0.0, 0.0])
            self.assertEqual(sum(report["outcomes"].values()), 0)

            code, out, err = self._run(env, "--since", "nan", "--json")
            self.assertEqual(code, 2)
            self.assertIn("error:", err)
            self.assertNotIn("Traceback", err)

            code, out, err = self._run(env, "--until", "nan", "--json")
            self.assertEqual(code, 2)
            self.assertIn("error:", err)
            self.assertNotIn("Traceback", err)

            code, out, err = self._run(
                env, "--since", "1000", "--until", "1000", "--json"
            )
            self.assertEqual(code, 2)
            self.assertIn(
                "error: --until must be after --since", err
            )
            self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
